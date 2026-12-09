"""
Fly one episode with a final model and narrate it. Headless, takes seconds
(the three-drone episode about a minute).

    python scripts/demo.py                                  # all three courses + three drones
    python scripts/demo.py --scene aperture_field --seed 101
    python scripts/demo.py --scene narrow_channel --gui      # PyBullet window
    python scripts/demo.py --scene multi_drone --seed 500    # three drones, combined field

The layouts come from seed bases outside the training set (default 100). The
scattered_debris model is flown with the velocity safety filter on, as in its
evaluation; the three-drone episode uses exactly the evaluated hybrid controller
(configs/final_models.json, multi_drone). For a GIF use ppo3d/record.py
--controller policy.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ppo3d"))


def fly(name, cfg, seed, gui):
    import numpy as np
    import torch
    from drone_env import RescueDroneEnv
    from policy import ActorCritic, RunningNorm

    c = cfg[name]
    ck = torch.load(os.path.join(ROOT, c["model"]), map_location="cpu", weights_only=False)
    a = c["evaluate_args"]
    shield_k = float(a[a.index("--shield-k") + 1]) if "--shield-k" in a else 0.0
    env = RescueDroneEnv(scene=name, pool_size=16, seed=seed, sensor=ck["sensor"], gui=gui,
                         shield_k=shield_k)
    net = ActorCritic(env.obs_dim, env.act_dim, map_shape=env.map_shape)
    net.load_state_dict(ck["net"])
    net.eval()
    norm = RunningNorm(env.vec_dim)
    norm.load_state_dict(ck["norm"])
    norm.frozen = True

    env.rng = np.random.default_rng([seed, 7])
    obs = env.reset(idx=0)
    pos = env._state()[0]
    print(f"\n{name}: model {c['model']} (sensor {ck['sensor']}"
          f"{', safety filter on' if shield_k else ''}), layout seed {seed}")
    print(f"  start {np.round(pos, 2)}  target {np.round(env.target, 2)}  "
          f"path distance {env._start_d:.2f} m")
    while True:
        with torch.no_grad():
            act = net.act_greedy(torch.as_tensor(norm(obs)[None]))[0].numpy()
        obs, r, done, info = env.step(act)
        if gui:
            time.sleep(1.0 / env.CTRL_HZ)
        if env.steps % 100 == 0 or done:
            pos = env._state()[0]
            print(f"  step {env.steps:4d}  pos {np.round(pos, 2)}  "
                  f"path distance left {env._prev_d:5.2f} m")
        if done:
            break
    print(f"  -> {info['outcome']} after {env.steps} steps ({env.steps / env.CTRL_HZ:.1f} s)")
    env.close()
    return info["outcome"]


def fly_multi(cfg, seed, gui):
    import numpy as np
    import evaluate_multi as em
    from multi_env import MultiDroneEnv, region_of

    c = cfg["multi_drone"]
    argv = [os.path.join(ROOT, v) if v == "models" else v for v in c["evaluate_args"]]
    _, a = em.parse_args(argv)
    env = MultiDroneEnv(pool_size=1, seed=seed, shield=a["shield"], subgoals=a["subgoals"],
                        gui=gui)
    pols = em.load_policies(a)
    env.rng = np.random.default_rng([seed, 7])
    names = ("aperture", "scattered", "channel")
    print(f"\nmulti_drone: three drones, combined field, layout seed {seed}")
    last = {}

    def on_step(step, k, q, mode, goal):
        if gui and k == 0:
            time.sleep(1.0 / 48)
        what = (mode, goal, names[region_of(q[0])])
        if last.get(k) != what or step % 400 == 0:
            last[k] = what
            ctrl = "path follower" if mode == "transit" else (
                "settling" if mode == "settle" else f"{what[2]} policy")
            print(f"  step {step:4d}  drone {k + 1}  in {what[2]:9s}  -> target T{goal + 1}  "
                  f"({ctrl})")

    info, _ = em.run_episode(env, pols, a, 0, on_step=on_step)
    for j, (t, b) in enumerate(zip(env.rescued_at, env.rescued_by)):
        print(f"  T{j + 1} ({names[j]}): " + (f"rescued by drone {b + 1} at step {t}"
                                              if t is not None else "not rescued"))
    print(f"  -> {info['outcome']} after {env.steps} steps ({env.steps / 48:.1f} s), "
          f"{info['rescued']} of 3 targets rescued")
    env.close()
    return info["outcome"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="all")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--gui", action="store_true")
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(ROOT, "configs", "final_models.json")))["models"]
    names = list(cfg) if args.scene == "all" else [args.scene]
    for n in names:
        if n == "multi_drone":
            fly_multi(cfg, args.seed if args.scene == n else 500, args.gui)
        else:
            fly(n, cfg, args.seed, args.gui)


if __name__ == "__main__":
    main()
