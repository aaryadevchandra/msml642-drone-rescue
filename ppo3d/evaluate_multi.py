"""
Evaluate a controller in the combined field (multi_env.py): three drones, three
targets. Each drone is flown by the single-course policy of the region it is in,
or, with --route / --transit, by a transit controller on legs toward another
region's target.

    python ppo3d/evaluate_multi.py --shield 6,6,6 --seed-base 500 --pool 8 --reps 4 \
        --subgoals carrot --route goal --transit scripted \
        --handoff 2 --settle 24 --reset-map --out runs/multi_final_s500.csv

(the final hybrid controller on the fresh test set; drop the last two lines of
options for the three course policies alone).

No training happens here. By default the three policies are the final
single-course models in models/ (aperture v3, scattered v3, channel v2), noise
off; --ippo swaps in the policies of a train_multi.py checkpoint.

Layouts: worker seed s builds combined fields s*10000 + i (multi_env.build_field),
so seeds 100+ share nothing with any later training on seeds 0-7.
"""
import argparse
import csv
import math
import os
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), "models")
FINAL = {0: "aperture_field.pt", 1: "scattered_debris.pt", 2: "narrow_channel.pt"}


def load_policies(a):
    """{region: (sensor, net, norm)} for regions 0-2, and 3 = the transit policy."""
    import torch
    from policy import ActorCritic, RunningNorm
    from drone_env import MAP_CH, MAP_N
    pols = {}
    ip = (torch.load(a["ippo"], map_location="cpu", weights_only=False)
          if a["ippo"] else None)
    for r, fn in FINAL.items():
        if r in a["region_ck"]:     # --region-ck r=path: a single-course checkpoint for region r
            ck = torch.load(a["region_ck"][r], map_location="cpu", weights_only=False)
        elif ip is not None:        # a train_multi.py checkpoint: three v3 region policies
            ck = {"net": ip["nets"][r], "norm": ip["norms"][r], "sensor": "v3"}
        else:
            ck = torch.load(os.path.join(a["models"], fn), map_location="cpu", weights_only=False)
        sensor = ck.get("sensor", "v1")
        vec = 128 if sensor == "v3" else 125
        net = ActorCritic(vec + MAP_CH * MAP_N * MAP_N, 3, map_shape=(MAP_CH, MAP_N, MAP_N))
        net.load_state_dict(ck["net"])
        net.eval()
        norm = RunningNorm(vec)
        norm.load_state_dict(ck["norm"])
        norm.frozen = True
        pols[r] = (sensor, net, norm)
    # transit policy for legs toward another region's target (--route goal): from an
    # IPPO checkpoint with four policies, else the scattered policy (the open-field flier)
    if a["transit"] == "scripted":
        pass
    elif a["transit"]:              # a single-course checkpoint flies the transit legs
        ck = torch.load(a["transit"], map_location="cpu", weights_only=False)
        assert ck.get("sensor") == "v3"
        net = ActorCritic(128 + MAP_CH * MAP_N * MAP_N, 3, map_shape=(MAP_CH, MAP_N, MAP_N))
        net.load_state_dict(ck["net"])
        net.eval()
        norm = RunningNorm(128)
        norm.load_state_dict(ck["norm"])
        norm.frozen = True
        pols[3] = ("v3", net, norm)
    elif ip is not None and len(ip["nets"]) > 3:
        net = ActorCritic(128 + MAP_CH * MAP_N * MAP_N, 3, map_shape=(MAP_CH, MAP_N, MAP_N))
        net.load_state_dict(ip["nets"][3])
        net.eval()
        norm = RunningNorm(128)
        norm.load_state_dict(ip["norms"][3])
        norm.frozen = True
        pols[3] = ("v3", net, norm)
    else:
        pols[3] = pols[1]
    return pols


def run_episode(env, pols, a, idx, on_step=None):
    """One episode on pool layout idx. Returns (final step info, regions each drone
    flew in). on_step(step, drone, position, controller, goal) is called for every
    flying drone before each step."""
    import torch
    from multi_env import region_of, OFFSETS
    env.reset(idx=idx)
    regions_seen = [set() for _ in range(3)]
    # hand-off state: a drone ENTERING a region in --handoff-regions keeps the
    # transit controller until it reaches that course's start box (where its
    # policy was trained to begin), then optionally settles and gets a fresh map
    last_goal = [None] * 3
    handed = [True] * 3
    settle = [0] * 3
    boxes = []
    for rr in range(3):
        lay = env.lays[rr]
        lo = np.array(lay.spawn_lo) + [OFFSETS[rr], 0, 0]
        hi = np.array(lay.spawn_hi) + [OFFSETS[rr], 0, 0]
        boxes.append((lo, hi))
    while True:
        acts = np.zeros((3, 3))
        mode = ["policy"] * 3
        for k in range(3):
            if not env.active[k]:
                continue
            r = env.region(k) if a["switch"] else a["fixed"]
            regions_seen[k].add(r)
            pi = r
            tr = region_of(env.agents[k].target[0])
            pos = env.agents[k]._state()[0]
            if env.agents[k].goal != last_goal[k]:
                last_goal[k] = env.agents[k].goal
                handed[k] = tr not in a["handoff"] or r == tr
            if not handed[k] and r == tr:
                lo, hi = boxes[tr]
                m = a["handoff_margin"]
                if np.all(pos >= lo - m) and np.all(pos <= hi + m):
                    handed[k] = True
                    settle[k] = a["settle"]
                    if a["reset_map"]:
                        env.agents[k].maps[tr] = env._new_map()
            if settle[k] > 0:
                settle[k] -= 1
                mode[k] = "settle"
                continue            # zero velocity command: settle before the policy
            if not handed[k] and r == tr:
                if a["transit"] == "scripted":
                    gp = env._exit_point(env.agents[k].gf, pos, ahead=env.CARROT)
                    gp = env.agents[k].target if gp is None else gp
                    w = gp - pos
                    acts[k] = np.clip(w / max(np.linalg.norm(w), 1e-6) * a["script_speed"], -1, 1)
                    mode[k] = "transit"
                    continue
            if tr != r and (a["route"] == "goal" or
                            (a["route"] == "escape" and r in a["exit_regions"])):
                pi = 3              # a leg toward another region's target: transit policy
            if pi == 3 and a["transit"] == "scripted":
                # path follower: fly at a fixed speed toward the shown path point
                pos = env.agents[k]._state()[0]
                tgt, _ = env._goal_point(k, pos)
                w = tgt - pos
                acts[k] = np.clip(w / max(np.linalg.norm(w), 1e-6) * a["script_speed"], -1, 1)
                mode[k] = "transit"
                continue
            if pi == 3:
                mode[k] = "transit"
            sensor, net, norm = pols[pi]
            x = torch.as_tensor(norm(env.observe(k, sensor, region=r))[None])
            with torch.no_grad():
                acts[k] = net.act_greedy(x)[0].numpy()
        if on_step is not None:
            for k in range(3):
                if env.active[k]:
                    on_step(env.steps, k, env.agents[k]._state()[0], mode[k], env.agents[k].goal)
        _, _, done, info = env.step(acts)
        if done:
            break
    return info, regions_seen


def _run_worker(task):
    import torch
    from multi_env import MultiDroneEnv
    torch.set_num_threads(1)

    seed, a = task
    try:
        env = MultiDroneEnv(pool_size=a["pool"], seed=seed, shield=a["shield"],
                            subgoals=a["subgoals"])
    except RuntimeError as e:
        print(f"seed {seed}: {e}", flush=True)
        return [], []
    pols = load_policies(a)

    env.rng = np.random.default_rng([seed, 7])
    rows, drones, trace = [], [], []
    for li in range(len(env._pool)):
        for rep in range(a["reps"]):
            def on_step(st, k, q, md, g, li=li, rep=rep):
                trace.append((seed, li, rep, st, k, round(float(q[0]), 3), round(float(q[1]), 3),
                              round(float(q[2]), 3), md, g))
            info, regions_seen = run_episode(env, pols, a, li,
                                             on_step=on_step if a["trace"] else None)
            rows.append(dict(
                seed=seed, layout=li, rep=rep, outcome=info["outcome"], rescued=info["rescued"],
                steps=env.steps, spawn_regions="".join(map(str, env.spawn_regions)),
                rescued_at=";".join("" if t is None else str(t) for t in env.rescued_at),
                rescued_by=";".join("" if b is None else str(b) for b in env.rescued_by),
                crashes=sum(o == "crash" for o in env.outcome),
                drone_hits=sum(env.drone_hits),
                regions_flown=";".join("".join(map(str, sorted(s))) for s in regions_seen)))
            for k in range(3):
                c = env.crash_info[k] or {}
                if env.active[k]:            # still flying at the end: where, and how far to go
                    ag = env.agents[k]
                    q = ag._state()[0]
                    fin = dict(end_x=round(float(q[0]), 2), end_y=round(float(q[1]), 2),
                               end_z=round(float(q[2]), 2), end_region=int(env.region(k)),
                               end_goal=int(ag.goal) if sum(env.remaining) else "",
                               end_geo=round(float(ag.gf.distance(q)), 2) if sum(env.remaining) else "")
                else:
                    fin = dict(end_x="", end_y="", end_z="", end_region="", end_goal="", end_geo="")
                drones.append(dict(seed=seed, layout=li, rep=rep, drone=k,
                                   spawn_region=env.spawn_regions[k],
                                   rescues=env.agents[k].rescues,
                                   status=env.outcome[k] or "alive",
                                   **{f"crash_{x}": c.get(x, "") for x in
                                      ("step", "x", "y", "z", "region", "goal", "cause",
                                       "by_drone", "vz")}, **fin))
    if a["trace"]:
        rows[0]["_trace"] = trace
    env.close()
    return rows, drones


def _wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def parse_args(argv=None):
    """(argparse namespace, controller settings dict) from command-line style args."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=MODELS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=100)
    ap.add_argument("--pool", type=int, default=8, help="combined layouts per worker seed")
    ap.add_argument("--reps", type=int, default=4, help="drops per layout")
    ap.add_argument("--shield", default="0,6,0", help="safety-filter gain per region")
    ap.add_argument("--subgoals", default="", choices=["", "exit", "carrot"],
                    help="for a drone heading to another region, show instead of the far target: "
                         "exit = where its path leaves the region; carrot = the path point "
                         "1.5 m ahead (or the exit, if sooner)")
    ap.add_argument("--route", default="region", choices=["region", "goal", "escape"],
                    help="region: the policy of the region the drone is in. goal: that, "
                         "except legs toward another region's target use the transit policy. "
                         "escape: only legs LEAVING the aperture region use the transit policy")
    ap.add_argument("--region-ck", default="",
                    help="override region policies with single-course checkpoints, e.g. 2=models/narrow_channel.pt")
    ap.add_argument("--handoff", default="",
                    help="regions whose course policy takes over only at the course's start box")
    ap.add_argument("--handoff-margin", type=float, default=0.3)
    ap.add_argument("--settle", type=int, default=0, help="zero-velocity steps at hand-off")
    ap.add_argument("--reset-map", action="store_true", help="fresh memory map at hand-off")
    ap.add_argument("--exit-regions", default="0",
                    help="--route escape: regions whose OUTGOING legs use the transit policy")
    ap.add_argument("--script-speed", type=float, default=0.7,
                    help="--transit scripted: speed as a fraction of the 1.8 m/s cap")
    ap.add_argument("--transit", default=None,
                    help="single-course v3 checkpoint for the transit policy (default: the "
                         "IPPO checkpoint's 4th policy, else the scattered policy)")
    ap.add_argument("--fixed", type=int, default=None,
                    help="fly every drone with ONE region's policy everywhere (0/1/2), "
                         "instead of switching by region")
    ap.add_argument("--ippo", default=None,
                    help="a train_multi.py checkpoint (three region policies) instead of "
                         "the archived single-course models")
    ap.add_argument("--trace", action="store_true",
                    help="also write <out>_trace.csv: every drone's position and controller per step")
    ap.add_argument("--out", default="runs/multi_eval.csv")
    args = ap.parse_args(argv)

    a = dict(ippo=args.ippo, models=args.models, pool=args.pool, reps=args.reps,
             shield=tuple(float(x) for x in args.shield.split(",")),
             switch=args.fixed is None, fixed=args.fixed, route=args.route,
             subgoals=args.subgoals or False, transit=args.transit,
             exit_regions={int(x) for x in args.exit_regions.split(",") if x != ""},
             script_speed=args.script_speed,
             handoff={int(x) for x in args.handoff.split(",") if x != ""},
             handoff_margin=args.handoff_margin, settle=args.settle, reset_map=args.reset_map,
             region_ck={int(kv.split("=")[0]): kv.split("=", 1)[1]
                        for kv in args.region_ck.split(",") if kv},
             trace=args.trace)
    return args, a


def main():
    args, a = parse_args()
    tasks = [(args.seed_base + i, a) for i in range(args.seeds)]
    with Pool(args.workers) as pool:
        out = pool.map(_run_worker, tasks)
    rows = [r for o in out for r in o[0]]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.trace:
        tr = [t for r in rows for t in r.pop("_trace", [])]
        with open(args.out.replace(".csv", "_trace.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "layout", "rep", "step", "drone", "x", "y", "z", "controller", "goal"])
            w.writerows(tr)
    drones = [d for o in out for d in o[1]]
    with open(args.out.replace(".csv", "_drones.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(drones[0]))
        w.writeheader()
        w.writerows(drones)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    s = sum(r["outcome"] == "success" for r in rows)
    lo, hi = _wilson(s, n)
    resc = np.array([r["rescued"] for r in rows])
    print(f"\n{n} episodes -> {args.out}")
    print(f"all 3 rescued: {s / n:.1%} [{lo:.0%}, {hi:.0%}]")
    print("targets rescued per episode: " +
          "  ".join(f"{k}: {np.mean(resc == k):.1%}" for k in range(4)) +
          f"   mean {resc.mean():.2f} / 3")
    for j, name in enumerate(("aperture", "scattered", "channel")):
        got = [r["rescued_at"].split(";")[j] != "" for r in rows]
        print(f"  {name:9s} target rescued {np.mean(got):.1%}")
    print(f"drone crashes per episode {np.mean([r['crashes'] for r in rows]):.2f}, "
          f"episodes with a drone-drone contact {np.mean([r['drone_hits'] > 0 for r in rows]):.1%}")
    oc = {}
    for r in rows:
        oc[r["outcome"]] = oc.get(r["outcome"], 0) + 1
    print("outcomes:", {k: f"{v / n:.1%}" for k, v in oc.items()})
    ok = [r["steps"] for r in rows if r["outcome"] == "success"]
    if ok:
        print(f"steps to rescue all three (successes): median {np.median(ok):.0f}")


if __name__ == "__main__":
    main()
