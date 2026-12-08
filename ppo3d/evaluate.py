"""
Evaluate checkpoints with exploration noise off, on layouts training never saw.

    python ppo3d/evaluate.py models/aperture_field.pt --scene aperture_field --reps 4 --seed-base 100

Training success rates are measured with the Gaussian noise on, on the training
layouts, and the "best" checkpoint is the best of many noisy 40-episode windows,
so it is biased upward. This is the number to report instead.

Layouts: a worker with seed s builds layouts s*10000 + i. Training used worker
seeds 0..n_envs-1, so the default eval seeds (100+) share no layout with it.
`--split train` evaluates on the training layouts, to measure the gap.

Pairing: the env's random stream is used only in reset() (layout pick, spawn),
and it is reseeded before each checkpoint, so every checkpoint flies exactly the
same (layout, spawn) episodes. Differences between checkpoints are not spawn luck.
"""
import argparse
import csv
import math
import os
from multiprocessing import Pool

import numpy as np

TRAIN_SEEDS = range(0, 8)
EVAL_SEED_BASE = 100


def _run_worker(task):
    import torch
    from drone_env import RescueDroneEnv
    from policy import ActorCritic, RunningNorm
    torch.set_num_threads(1)

    seed, split, a = task
    envs = {}       # one env per sensor version; layouts and spawns are identical
    rows = []
    for ck_path in a["checkpoints"]:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        sensor = ck.get("sensor", "v1")
        if sensor not in envs:
            try:
                envs[sensor] = RescueDroneEnv(scene=a["scene"], difficulty=a["difficulty"],
                                              pool_size=a["pool"], seed=seed, sensor=sensor,
                                              shield_k=a["shield_k"], shield_dmin=a["shield_dmin"])
            except RuntimeError as e:
                # a seed whose layouts all fail the validity check contributes no
                # episodes (happens in narrow_channel above difficulty 1.0)
                print(f"seed {seed}: {e}", flush=True)
                return []
        env = envs[sensor]
        net = ActorCritic(env.obs_dim, env.act_dim, map_shape=env.map_shape)
        net.load_state_dict(ck["net"])
        net.eval()
        norm = RunningNorm(env.vec_dim)
        norm.load_state_dict(ck["norm"])
        norm.frozen = True
        for mode in a["modes"]:
            env.rng = np.random.default_rng([seed, 7])
            torch.manual_seed(seed)
            for li in range(len(env._pool)):
                for rep in range(a["reps"]):
                    obs = env.reset(idx=li)
                    start_d = env._start_d
                    while True:
                        x = torch.as_tensor(norm(obs)[None])
                        with torch.no_grad():
                            act = (net.act_greedy(x) if mode == "greedy"
                                   else net.act(x)[0])[0].numpy()
                        obs, r, done, info = env.step(act)
                        if done:
                            break
                    rows.append(dict(checkpoint=a["labels"][ck_path], mode=mode,
                                     split=split, seed=seed, layout=li, rep=rep,
                                     outcome=info["outcome"], steps=env.steps,
                                     start_d=round(float(start_d), 3),
                                     closest=round(float(info["closest"]), 3),
                                     entered=bool(info["entered"]),
                                     hits=int(info["hits"]),
                                     shield_dv=round(float(info["shield_dv"]), 2)))
    for env in envs.values():
        env.close()
    return rows


def _wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--scene", default="aperture_field")
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--split", default="unseen", choices=["unseen", "train", "both"])
    ap.add_argument("--modes", default="greedy", help="comma list of greedy,stochastic")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pool", type=int, default=16, help="layouts per worker seed")
    ap.add_argument("--reps", type=int, default=2, help="spawns per layout")
    ap.add_argument("--out", default="eval_results.csv")
    ap.add_argument("--seed-base", type=int, default=EVAL_SEED_BASE,
                    help="first unseen worker seed (default 100). Use a different base, "
                         "e.g. 200, to confirm a checkpoint CHOSEN on the default set")
    ap.add_argument("--n-seeds", type=int, default=len(TRAIN_SEEDS),
                    help="worker seeds per seed base (default 8); fewer for a quick check")
    ap.add_argument("--shield-k", type=float, default=0.0,
                    help="velocity safety filter gain (1/s); 0 = off. Part of the controller")
    ap.add_argument("--shield-dmin", type=float, default=0.25,
                    help="safety filter: distance (m, from the centre) where approach speed hits 0")
    args = ap.parse_args()

    cks = [os.path.abspath(c) for c in args.checkpoints]
    # Label by file name, or by parent/file name when two runs share a file name
    # (every run's best is ppo3d_<scene>_best_s9.pt); otherwise their rows merge.
    names = [os.path.basename(c) for c in cks]
    labels = {c: (n if names.count(n) == 1 else
                  os.path.join(os.path.basename(os.path.dirname(c)), n))
              for c, n in zip(cks, names)}
    a = dict(scene=args.scene, difficulty=args.difficulty, pool=args.pool, reps=args.reps,
             checkpoints=cks, labels=labels, modes=args.modes.split(","),
             shield_k=args.shield_k, shield_dmin=args.shield_dmin)
    tasks = []
    if args.split in ("unseen", "both"):
        tasks += [(args.seed_base + i, "unseen", a) for i in range(args.n_seeds)]
    if args.split in ("train", "both"):
        tasks += [(s, "train", a) for s in TRAIN_SEEDS]

    with Pool(args.workers) as pool:
        rows = [r for chunk in pool.map(_run_worker, tasks) for r in chunk]

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{args.scene} at difficulty {args.difficulty}  ->  {args.out}\n")
    print(f"{'checkpoint':52s} {'split':7s} {'mode':10s} {'n':>4s} "
          f"{'success':>8s} {'95% CI':>13s} {'crash':>6s} {'timeout':>8s} {'steps(succ)':>11s}")
    order = list(labels.values())
    keys = sorted({(r["checkpoint"], r["split"], r["mode"]) for r in rows},
                  key=lambda k: (order.index(k[0]), k[1], k[2]))
    for ck, split, mode in keys:
        g = [r for r in rows if (r["checkpoint"], r["split"], r["mode"]) == (ck, split, mode)]
        n = len(g)
        s = sum(r["outcome"] == "success" for r in g)
        c = sum(r["outcome"] == "crash" for r in g)
        t = sum(r["outcome"] == "timeout" for r in g)
        lo, hi = _wilson(s, n)
        ls = [r["steps"] for r in g if r["outcome"] == "success"]
        print(f"{ck:52s} {split:7s} {mode:10s} {n:4d} {s / n:8.1%} "
              f"  [{lo:4.0%}, {hi:4.0%}] {c / n:6.1%} {t / n:8.1%} "
              f"{(np.mean(ls) if ls else float('nan')):11.0f}")


if __name__ == "__main__":
    main()
