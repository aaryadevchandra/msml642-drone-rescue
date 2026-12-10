"""
IPPO in the combined field (multi_env.py): three drones, three targets.

    python ppo3d/train_multi.py --out runs/multi_ippo --steps 20000000

Independent learners, no communication, no centralised critic. There are three
actor-critics, one per region (aperture, scattered, channel), warm-started from
the archived single-course policies; a drone is flown by the policy of the region
it is in, and each policy is trained on the steps taken in its region by any of
the three drones (parameter sharing within a region). Each drone keeps its own
reward: progress along the geodesic to ITS current target, +50 for a rescue it
makes, -25 if it crashes, plus the single-course near-rubble, time and
exploration terms (multi_env.MultiDroneEnv.step).

--route goal adds a 4th policy, "transit" (warm-started from the scattered
policy), that flies every leg toward a target in ANOTHER region (out from under
the slab, back out of the tunnel, across to the next region); the course policies
then fly only legs toward their own course's target, which is what they trained
on. --freeze 0,1,2 keeps those three fixed (no updates, normalisers frozen).
Added after run 1 (--route region): the aperture policy got ~70%
of all samples, most of them escaping from under the slab, and forgot how to get
through the holes; held-out 14.8 -> 23.4% (2M) -> 6.3% (5M), drones hovering.

GAE runs along each drone's own trajectory. When a drone crosses into another
region, the next value comes from that region's critic: together the three
critics estimate the value of the region-switched joint policy.

"steps" counts drone-steps (samples), comparable with single-course runs; one
env step gives up to three. The held-out check (seeds 300+, 8 layouts x 2 drops
per worker, noise off) picks best_eval by the share of episodes with all three
targets rescued (ties: mean rescued). Report only evaluate_multi.py numbers.

Torch is imported inside main() only: Windows spawns the workers by re-importing
this file, and torch in every worker costs ~1 GB of memory each.
"""
import argparse
import csv
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), "models")
FINAL = ["aperture_field.pt", "scattered_debris.pt", "narrow_channel.pt"]
NAMES = ["aperture", "scattered", "channel"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/multi_ippo")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--rollout", type=int, default=256, help="env steps per worker per update")
    ap.add_argument("--steps", type=int, default=20_000_000, help="drone-steps")
    ap.add_argument("--pool", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--shield", default="6,6,6")
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--eval-eps", type=int, default=16, help="episodes per eval worker")
    ap.add_argument("--resume", default=None, help="a train_multi checkpoint")
    ap.add_argument("--device", default=None)
    ap.add_argument("--route", default="region", choices=["region", "goal"],
                    help="goal: a 4th policy (transit, warm-started from scattered) flies every "
                         "leg toward a target in another region")
    ap.add_argument("--course", default="", choices=["", "scattered_debris", "aperture_field", "narrow_channel"],
                    help="three drones and three targets in ONE course (course_multi_env.py), "
                         "flown by one shared policy warm-started from that course's model in models/")
    ap.add_argument("--freeze", default="",
                    help="comma list of policy indices never updated (0 ap, 1 sc, 2 ch, 3 transit)")
    args = ap.parse_args()
    NP = 1 if args.course else (4 if args.route == "goal" else 3)
    frozen = {int(x) for x in args.freeze.split(",") if x != ""}
    names = [args.course] if args.course else (NAMES + ["transit"])[:NP]
    finals = [args.course + ".pt"] if args.course else FINAL

    import torch
    from ppo import PPO, _save
    from policy import RunningNorm
    from multi_vecenv import MultiVecEnv, OBS_DIM
    from drone_env import MAP_CH, MAP_N

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    shield = tuple(float(x) for x in args.shield.split(","))
    map_shape = (MAP_CH, MAP_N, MAP_N)
    vec = OBS_DIM - MAP_CH * MAP_N * MAP_N

    agents = [PPO(OBS_DIM, 3, device=dev, map_shape=map_shape, lr=args.lr) for _ in range(NP)]
    norms = [RunningNorm(vec) for _ in range(NP)]
    step0 = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        for r in range(NP):
            agents[r].net.load_state_dict(ck["nets"][r])
            norms[r].load_state_dict(ck["norms"][r])
            if "opts" in ck:
                agents[r].opt.load_state_dict(ck["opts"][r])
                for g in agents[r].opt.param_groups:
                    g["lr"] = args.lr
        step0 = ck.get("step", 0)
        print(f"resumed {args.resume} at {step0:,} drone-steps")
    else:
        # Copies of the final single-course policies. models/ is never
        # written; the channel policy (sensor v2) is converted to v3 with
        # zero-weight path-direction inputs (exact same actions), as warm_start_v3.py.
        from warm_start_v3 import convert
        for r, fn in enumerate(finals):
            src = os.path.join(MODELS, fn)
            dst = os.path.join(args.out, f"start_{names[r]}.pt")
            ck = torch.load(src, map_location="cpu", weights_only=False)
            if ck.get("sensor") == "v2":
                convert(src, dst)
            else:
                torch.save({k: v for k, v in ck.items() if k != "opt"}, dst)
            ck = torch.load(dst, map_location=dev, weights_only=False)
            assert ck["sensor"] == "v3"
            agents[r].net.load_state_dict(ck["net"])
            norms[r].load_state_dict(ck["norm"])
        if NP == 4:     # transit starts as a copy of the scattered (open-field) policy
            agents[3].net.load_state_dict(agents[1].net.state_dict())
            norms[3].load_state_dict({k: np.copy(v) if isinstance(v, np.ndarray) else v
                                      for k, v in norms[1].state_dict().items()})

    def _snapshot(step, extra=None):
        d = {"nets": [a.net.state_dict() for a in agents],
             "opts": [a.opt.state_dict() for a in agents],
             "norms": [n.state_dict() for n in norms], "step": step, "sensor": "v3",
             "regions": names, "shield": shield, "route": args.route, "frozen": sorted(frozen),
             "course": args.course}
        d.update(extra or {})
        return d

    specs = [dict(pool_size=args.pool, seed=args.seed * 1000 + i, shield=shield, route=args.route,
                  course=args.course)
             for i in range(args.envs)]
    venv = MultiVecEnv(specs)
    eval_venv = None
    if args.eval_every > 0:
        eval_venv = MultiVecEnv([dict(pool_size=args.eval_eps // 2, seed=300 + i, shield=shield,
                                      route=args.route, course=args.course)
                                 for i in range(args.envs)])

    mode = "a" if args.resume else "w"
    plog = open(os.path.join(args.out, "progress.csv"), mode, newline="", buffering=1)
    pw = csv.writer(plog)
    elog = open(os.path.join(args.out, "eval_progress.csv"), mode, newline="", buffering=1)
    ew = csv.writer(elog)
    if mode == "w":
        pw.writerow(["step", "iter", "episodes", "all3", "mean_rescued", "crashes_per_ep",
                     "timeout", *[f"samples_{n}" for n in names],
                     *[f"ent_{n}" for n in names], *[f"kl_{n}" for n in names], "sps"])
        ew.writerow(["step", "all3", "mean_rescued", "crashes_per_ep", "n"])

    def _policy_act(obs, reg, act, greedy=False):
        """obs (B,3,D) raw; returns actions (B,3,3), logp, value, normalised obs."""
        B = obs.shape[0]
        a_out = np.zeros((B, 3, 3), np.float32)
        lp_out = np.zeros((B, 3), np.float32)
        v_out = np.zeros((B, 3), np.float32)
        on = np.zeros_like(obs)
        for r in range(NP):
            sel = act & (reg == r)
            if not sel.any():
                continue
            x = norms[r](obs[sel])
            on[sel] = x
            xt = torch.as_tensor(x, device=dev)
            with torch.no_grad():
                if greedy:
                    a_out[sel] = agents[r].net.act_greedy(xt).cpu().numpy()
                else:
                    a, lp, v = agents[r].net.act(xt)
                    a_out[sel], lp_out[sel], v_out[sel] = (a.cpu().numpy(), lp.cpu().numpy(),
                                                           v.cpu().numpy())
        return a_out, lp_out, v_out, on

    def _value(obs, reg, act):
        v = np.zeros(obs.shape[:2], np.float32)
        for r in range(NP):
            sel = act & (reg == r)
            if sel.any():
                with torch.no_grad():
                    v[sel] = agents[r].net.critic(torch.as_tensor(norms[r](obs[sel]), device=dev)
                                                  ).squeeze(-1).cpu().numpy()
        return v

    best = (-1.0, -1.0)
    bpath = os.path.join(args.out, "ippo_best_eval.pt")
    if os.path.exists(bpath):
        best = tuple(torch.load(bpath, map_location="cpu", weights_only=False).get("eval_score", best))
    next_eval = step0

    def _maybe_eval(step, force=False):
        nonlocal best, next_eval
        if eval_venv is None or (step < next_eval and not force):
            return
        next_eval = step + args.eval_every
        te = time.time()
        obs, reg, act = eval_venv.eval_reset(args.eval_eps)
        running = np.ones(eval_venv.n, bool)
        res = []
        while running.any():
            idx = np.flatnonzero(running)
            a, _, _, _ = _policy_act(obs[idx], reg[idx], act[idx], greedy=True)
            for i, (o, g, m, r_, fin) in zip(idx, eval_venv.eval_step(idx, a)):
                obs[i], reg[i], act[i] = o, g, m
                if r_ is not None:
                    res.append(r_)
                if fin:
                    running[i] = False
        n = len(res)
        all3 = sum(r_["outcome"] == "success" for r_ in res) / n
        mres = float(np.mean([r_["rescued"] for r_ in res]))
        mcr = float(np.mean([r_["crashes"] for r_ in res]))
        ew.writerow([step, f"{all3:.4f}", f"{mres:.3f}", f"{mcr:.3f}", n])
        tag = ""
        if (all3, mres) > best:
            best = (all3, mres)
            _save(_snapshot(step, {"eval_score": best}), bpath)
            tag = "  * best"
        print(f"  held-out @ {step / 1e6:.2f}M: all 3 rescued {all3:.1%}, mean {mres:.2f}/3, "
              f"crashes {mcr:.2f}/ep  (n {n}, {time.time() - te:.0f}s){tag}", flush=True)

    obs, reg, act = venv.reset()
    for r in range(NP):
        sel = act & (reg == r)
        if sel.any() and r not in frozen:
            norms[r].update(obs[sel])
    step, it = step0, 0
    _maybe_eval(step, force=True)              # the warm start is a candidate too
    T, N = args.rollout, args.envs
    ep_hist = []
    print(f"IPPO: policies {names} (frozen {sorted(frozen)}), route {args.route}, {N} envs x {T} "
          f"steps, lr {args.lr}, shield {shield}, device {dev}", flush=True)
    while step < args.steps:
        it += 1
        b_obs = np.zeros((T, N, 3, OBS_DIM), np.float32)
        b_act = np.zeros((T, N, 3, 3), np.float32)
        b_reg = np.zeros((T, N, 3), np.int64)
        b_on = np.zeros((T, N, 3), bool)
        b_lp, b_val, b_rew, b_done, b_boot = (np.zeros((T, N, 3), np.float32) for _ in range(5))
        t0 = time.time()
        for t in range(T):
            a, lp, v, on = _policy_act(obs, reg, act)
            nobs, nreg, nact, outs = venv.step(a)
            b_obs[t], b_act[t], b_reg[t], b_on[t] = on, a, reg, act
            b_lp[t], b_val[t] = lp, v
            for i, o in enumerate(outs):
                b_rew[t, i] = np.where(act[i], o["rew"], 0.0)
                # a stream "ends" at a terminal event, at the time limit, or while
                # the drone is not flying (masked out; done=1 stops GAE leaking)
                b_done[t, i] = (o["term"] | o["trunc"] | ~act[i]).astype(np.float32)
                if o["trunc"].any():
                    fv = _value(o["final_obs"][None], o["final_reg"][None], o["trunc"][None])[0]
                    b_boot[t, i] = np.where(o["trunc"], fv, 0.0)
                if o["done"]:
                    ep_hist.append((o["outcome"], o["rescued"], o["crashes"]))
            step += int(act.sum())
            obs, reg, act = nobs, nreg, nact
            for r in range(NP):
                sel = act & (reg == r)
                if sel.any() and r not in frozen:
                    norms[r].update(obs[sel])
        last = _value(obs, reg, act)
        collect = time.time() - t0

        adv, ret = agents[0].gae(b_rew.reshape(T, N * 3), b_val.reshape(T, N * 3),
                                 b_done.reshape(T, N * 3), b_boot.reshape(T, N * 3),
                                 last.reshape(N * 3))
        adv, ret = adv.reshape(T, N, 3), ret.reshape(T, N, 3)
        stats, counts = [], []
        for r in range(NP):
            sel = b_on & (b_reg == r)
            counts.append(int(sel.sum()))
            if sel.sum() < 64 or r in frozen:
                stats.append({"ent": float("nan"), "kl": float("nan")})
                continue
            stats.append(agents[r].update(b_obs[sel], b_act[sel], b_lp[sel], adv[sel], ret[sel]))

        recent = ep_hist[-200:]
        if recent:
            all3 = np.mean([e[0] == "success" for e in recent])
            mres = np.mean([e[1] for e in recent])
            mcr = np.mean([e[2] for e in recent])
            tout = np.mean([e[0] == "timeout" for e in recent])
        else:
            all3 = mres = mcr = tout = float("nan")
        sps = sum(counts) / max(collect, 1e-6)
        pw.writerow([step, it, len(ep_hist), f"{all3:.3f}", f"{mres:.3f}", f"{mcr:.3f}",
                     f"{tout:.3f}", *counts, *[f"{s['ent']:.3f}" for s in stats],
                     *[f"{s['kl']:.4f}" for s in stats], f"{sps:.0f}"])
        if it % 5 == 0 or it == 1:
            print(f"it {it:4d} | {step / 1e6:6.2f}M | eps {len(ep_hist):5d} | all3 {all3:.2f} "
                  f"rescued {mres:.2f} crashes {mcr:.2f} | samples {counts} | {sps:.0f} sps",
                  flush=True)
        if it % 20 == 0:
            _save(_snapshot(step), os.path.join(args.out, "ippo_last.pt"))
        _maybe_eval(step)

    _save(_snapshot(step), os.path.join(args.out, "ippo_last.pt"))
    _maybe_eval(step, force=True)
    venv.close()
    if eval_venv is not None:
        eval_venv.close()


if __name__ == "__main__":
    main()
