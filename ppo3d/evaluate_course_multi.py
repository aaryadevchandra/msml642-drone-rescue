"""
Noise-off evaluation of three drones / three targets in ONE course (course_multi_env.py),
all three drones flown by ONE policy.

    python ppo3d/evaluate_course_multi.py --course scattered_debris --seed-base 500 \
        --ck models/three_drone_scattered_debris.pt --out sc500.csv
    python ppo3d/evaluate_course_multi.py --course scattered_debris --seed-base 500 \
        --ck models/scattered_debris.pt --out sc500_base.csv   # single-course model, no extra training

--ck is a model with "net"/"norm" (models/*.pt) or a train_multi.py --course
checkpoint ("nets"/"norms", one policy). A sensor-v2 model (narrow_channel) is
converted to v3 first, with zero-weight path-direction inputs (identical actions). Seeds
seed_base .. seed_base + seeds - 1, --pool layouts each, --reps drops per layout;
every checkpoint flies the same episodes (rng reseeded per (seed, layout, rep)).
Writes one row per episode; prints all-3 rate with a 95% Wilson CI, mean rescued,
crashes per episode, timeouts. --compare A.csv B.csv: paired sign test on the
episodes where exactly one of the two rescued all three.
"""
import argparse
import csv
import math
import os
import tempfile
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _run(task):
    import torch
    from course_multi_env import CourseMultiEnv
    from policy import ActorCritic, RunningNorm
    from drone_env import MAP_CH, MAP_N
    torch.set_num_threads(1)
    seed, a = task
    try:
        env = CourseMultiEnv(a["course"], pool_size=a["pool"], seed=seed, shield=a["shield"])
    except RuntimeError as e:
        print(f"seed {seed}: {e}", flush=True)
        return []
    ck = torch.load(a["ck"], map_location="cpu", weights_only=False)
    if "nets" in ck:
        ck = {"net": ck["nets"][0], "norm": ck["norms"][0], "sensor": ck.get("sensor", "v3")}
    assert ck.get("sensor") == "v3", "needs a sensor-v3 policy"
    net = ActorCritic(128 + MAP_CH * MAP_N * MAP_N, 3, map_shape=(MAP_CH, MAP_N, MAP_N))
    net.load_state_dict(ck["net"])
    net.eval()
    norm = RunningNorm(128)
    norm.load_state_dict(ck["norm"])
    norm.frozen = True
    rows = []
    for li in range(len(env._pool)):
        for rep in range(a["reps"]):
            env.rng = np.random.default_rng([seed, 7, li, rep])
            obs = env.reset(idx=li)
            while True:
                acts = np.zeros((3, 3))
                for k in range(3):
                    if env.active[k]:
                        x = torch.as_tensor(norm(obs[k])[None])
                        with torch.no_grad():
                            acts[k] = net.act_greedy(x)[0].numpy()
                obs, _, done, info = env.step(acts)
                if done:
                    break
            rows.append(dict(
                seed=seed, layout=li, rep=rep, outcome=info["outcome"], rescued=info["rescued"],
                steps=env.steps, crashes=sum(o == "crash" for o in env.outcome),
                drone_hits=sum(env.drone_hits),
                crash_by_drone=sum(bool(c and c["by_drone"]) for c in env.crash_info),
                landed=sum(o == "done" for o in env.outcome),
                rescued_at=";".join("" if t is None else str(t) for t in env.rescued_at),
                rescued_by=";".join("" if b is None else str(b) for b in env.rescued_by),
                rescues_per_drone=";".join(str(ag.rescues) for ag in env.agents)))
    env.close()
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def summary(rows, label=""):
    n = len(rows)
    k = sum(r["outcome"] == "success" for r in rows)
    lo, hi = wilson(k, n)
    mres = np.mean([float(r["rescued"]) for r in rows])
    mcr = np.mean([float(r["crashes"]) for r in rows])
    tout = np.mean([r["outcome"] == "timeout" for r in rows])
    allc = np.mean([r["outcome"] == "all_crashed" for r in rows])
    ok = [float(r["steps"]) for r in rows if r["outcome"] == "success"]
    print(f"{label}all 3 rescued {k / n:.1%} [{lo:.0%}, {hi:.0%}]  mean rescued {mres:.2f}  "
          f"crashes/ep {mcr:.2f}  timeout {tout:.1%}  all crashed {allc:.1%}  "
          f"median steps (success) {np.median(ok) if ok else float('nan'):.0f}  n {n}")


def compare(fa, fb):
    from scipy.stats import binomtest
    A = {(r["seed"], r["layout"], r["rep"]): r["outcome"] == "success" for r in csv.DictReader(open(fa))}
    B = {(r["seed"], r["layout"], r["rep"]): r["outcome"] == "success" for r in csv.DictReader(open(fb))}
    keys = A.keys() & B.keys()
    w = sum(A[k] and not B[k] for k in keys)
    l = sum(B[k] and not A[k] for k in keys)
    p = binomtest(w, w + l).pvalue if w + l else 1.0
    print(f"{os.path.basename(fa)} vs {os.path.basename(fb)}: {w} wins / {l} losses "
          f"on {len(keys)} shared episodes, p {p:.2g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", choices=["scattered_debris", "aperture_field", "narrow_channel"])
    ap.add_argument("--ck")
    ap.add_argument("--seed-base", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--pool", type=int, default=8)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--shield", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
        return
    import torch
    ck = torch.load(a.ck, map_location="cpu", weights_only=False)
    if ck.get("sensor") == "v2":
        # the channel policy: convert to v3 with zero-weight path-direction inputs
        # (identical actions), as train_multi.py does for its warm start
        from warm_start_v3 import convert
        conv = os.path.join(tempfile.mkdtemp(prefix="v3_"),
                            os.path.splitext(os.path.basename(a.ck))[0] + "_as_v3.pt")
        convert(a.ck, conv)
        a.ck = conv
    cfg = dict(course=a.course, ck=a.ck, pool=a.pool, reps=a.reps, shield=a.shield)
    tasks = [(a.seed_base + i, cfg) for i in range(a.seeds)]
    with Pool(min(a.workers, len(tasks))) as pool:
        rows = [r for rs in pool.map(_run, tasks) for r in rs]
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    summary(rows, f"{a.course} {os.path.basename(a.ck)} seeds {a.seed_base}+: ")


if __name__ == "__main__":
    main()
