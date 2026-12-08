"""
Entry point.

    python train.py --scene aperture_field --envs 6 --steps 3000000
    python train.py --scene narrow_channel --action rpm
    python train.py watch --scene aperture_field            # GUI playback (models/<scene>.pt)

The __main__ guard matters: VecEnv uses multiprocessing, and Windows spawns rather
than forks, so each worker re-imports this file. torch is imported inside the
functions, not here: at module level every worker (8 training + 8 held-out eval)
loaded torch and its CUDA DLLs for nothing, ~1.25 GB of commit each, and with
another job running Windows ran out of paging file (WinError 1455) mid-spawn.
"""
import argparse
import os
import time


def watch(args):
    import pybullet as p
    import torch
    from drone_env import RescueDroneEnv
    from policy import ActorCritic, RunningNorm

    ck_path = args.checkpoint or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "..", "models", f"{args.scene}.pt")
    ck = (torch.load(ck_path, map_location="cpu", weights_only=False)
          if os.path.exists(ck_path) else None)
    sensor = ck.get("sensor", "v1") if ck else args.sensor
    env = RescueDroneEnv(scene=args.scene, action_mode=args.action,
                         difficulty=args.difficulty, pool_size=4, seed=args.seed, gui=True,
                         sensor=sensor)
    net = ActorCritic(env.obs_dim, env.act_dim, map_shape=env.map_shape)
    norm = RunningNorm(env.vec_dim)
    if ck is not None:
        net.load_state_dict(ck["net"])
        norm.load_state_dict(ck["norm"])
        print(f"loaded {ck_path} (trained {ck.get('step', 0):,} steps)")
    else:
        print(f"no checkpoint at {ck_path} -- watching an untrained policy")
    norm.frozen = True
    net.eval()

    for ep in range(args.episodes):
        obs = env.reset()
        p.resetDebugVisualizerCamera(6.0, 50, -35, env.target.tolist(),
                                     physicsClientId=env.client)
        p.addUserDebugLine(env.target - [0, 0, 0.3], env.target + [0, 0, 0.6],
                           [1, 0.1, 0.1], 3, lifeTime=0, physicsClientId=env.client)
        total = 0.0
        while True:
            with torch.no_grad():
                a = net.act_greedy(torch.as_tensor(norm(obs)[None]))[0].numpy()
            obs, r, done, info = env.step(a)
            total += r
            time.sleep(1.0 / env.CTRL_HZ)
            if done:
                print(f"ep {ep}: {info['outcome']:8s} return {total:8.2f} "
                      f"closest {info['closest']:.2f} m  entered={info['entered']}")
                break
    env.close()


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="train", choices=["train", "watch"])
    ap.add_argument("--scene", default="aperture_field",
                    choices=["aperture_field", "scattered_debris", "narrow_channel"])
    ap.add_argument("--action", default="vel", choices=["vel", "rpm"])
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--rollout", type=int, default=256)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--pool", type=int, default=16, help="layouts per worker")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--difficulty", type=float, default=1.0, help="watch mode only")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--episodes", type=int, default=10, help="watch mode only")
    ap.add_argument("--out", default=".")
    ap.add_argument("--sensor", default="v2", choices=["v1", "v2", "v3"],
                    help="v1: 26 rays to 3.5 m (all runs before the map run). "
                         "v2: 106 rays to 8 m + memory map. "
                         "v3: v2 + direction of the shortest path (privileged)")
    ap.add_argument("--aux", type=float, default=0.0,
                    help="aperture and scattered_debris, difficulty >= 0.75: fraction of training episodes "
                         "that start where the policy fails (aperture: under the slab or "
                         "just above a hole; scattered: near the target or low; practice "
                         "starts; excluded from every success statistic)")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="every N steps, evaluate noise-off on held-out layouts (seeds 300+) "
                         "at full difficulty and keep the best as ppo3d_<scene>_best_eval.pt")
    ap.add_argument("--eval-eps", type=int, default=16, help="episodes per eval worker")
    ap.add_argument("--lr", type=float, default=3e-4,
                    help="Adam learning rate; re-applied after the optimiser state is "
                         "restored from a checkpoint")
    ap.add_argument("--lam-prox", type=float, default=None,
                    help="training only: weight of the near-rubble penalty (default 0.25)")
    ap.add_argument("--d-safe", type=float, default=None,
                    help="training only: distance (m) where the near-rubble penalty starts "
                         "(default 0.35)")
    ap.add_argument("--aux-wall", type=float, default=0.0,
                    help="scattered_debris: share of practice starts placed low beside "
                         "a tall block's side")
    ap.add_argument("--shield-k", type=float, default=0.0,
                    help="velocity safety filter gain (1/s), 0 = off. Part of the controller: "
                         "on in training AND the held-out check; evaluate with the same value")
    ap.add_argument("--shield-dmin", type=float, default=0.25)
    ap.add_argument("--no-restore", action="store_true",
                    help="no collapse-restore or demotion; leave checkpoint choice to --eval-every")
    args = ap.parse_args()

    if args.mode == "watch":
        watch(args)
        return

    from ppo import train
    # Finer steps across the slab transition. The spawn crosses from below the
    # slab to above it between 0.35 and 0.70, and in four coarse steps that jump
    # was unbridgeable: 520k steps stuck at 0.70 with 0% success.
    # 0.70 added later: 0.65 -> 0.75 failed twice (success fell to 7% at 0.75 and
    # the policy came back to 0.65 broken). Indices up to 0.65 are unchanged, so
    # older checkpoints' stage numbers still mean the same difficulty.
    curriculum = ((1.0,) if args.no_curriculum else
                  (0.0, 0.2, 0.35, 0.45, 0.55, 0.65, 0.70, 0.75, 0.85, 1.0))
    print(f"scene={args.scene} action={args.action} envs={args.envs} sensor={args.sensor} "
          f"device={args.device} lr={args.lr} rollout={args.rollout} curriculum={curriculum} "
          f"lam_prox={args.lam_prox} d_safe={args.d_safe} aux_wall={args.aux_wall} "
          f"shield_k={args.shield_k} shield_dmin={args.shield_dmin}")
    train(scene=args.scene, action_mode=args.action, n_envs=args.envs,
          rollout=args.rollout, total_steps=args.steps, pool_size=args.pool,
          seed=args.seed, device=args.device, curriculum=curriculum,
          out_dir=args.out, resume=args.resume, sensor=args.sensor, aux_frac=args.aux,
          eval_every=args.eval_every, eval_eps=args.eval_eps, restore=not args.no_restore,
          lr=args.lr,
          env_kw=dict(lam_prox=args.lam_prox, d_safe=args.d_safe, aux_wall=args.aux_wall),
          shield=dict(shield_k=args.shield_k, shield_dmin=args.shield_dmin))


if __name__ == "__main__":
    main()
