"""
Parallel MultiDroneEnv workers, one process each, for IPPO (train_multi.py).

Torch-free on purpose: Windows spawns each worker by re-importing the parent
module, and importing torch there costs ~1 GB of memory per worker. Every observation is sensor v3, built relative to the region the drone
is in at that moment, together with that region (which policy acts on it) and
whether the drone is still flying.
"""
from multiprocessing import Pipe, Process

import numpy as np

OBS_DIM = 128 + 6 * 16 * 16          # sensor v3: vector 128 + map 6x16x16


def _observe_all(env, route="region"):
    """Returns obs, the index of the policy that flies each drone, and who is flying.
    route "region": policy = the region the drone is in (0-2). route "goal": the
    same, except a drone heading for a target in ANOTHER region is flown by the
    transit policy (index 3). The observation is relative to the region it is in."""
    from multi_env import region_of
    n = env.N_DRONES
    obs = np.zeros((n, OBS_DIM), np.float32)
    pol = np.zeros(n, np.int64)
    act = np.array(env.active, bool)
    for k in range(n):
        if act[k] and getattr(env, "single", False):     # one course, one shared policy
            obs[k] = env.observe(k, "v3")
        elif act[k]:
            r = env.region(k)
            obs[k] = env.observe(k, "v3", region=r)
            pol[k] = 3 if (route == "goal" and region_of(env.agents[k].target[0]) != r) else r
    return obs, pol, act


def _worker(remote, parent, spec):
    parent.close()
    from multi_env import MultiDroneEnv
    spec = dict(spec)
    route = spec.pop("route", "region")
    if spec.get("course"):       # three drones in ONE course (course_multi_env.py)
        from course_multi_env import CourseMultiEnv
        env = CourseMultiEnv(**spec)
    else:
        spec.pop("course", None)
        env = MultiDroneEnv(**spec)
    ev = {"k": 0, "n": 0}
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                env.reset()
                remote.send(_observe_all(env, route))
            elif cmd == "step":
                was = np.array(env.active, bool)
                _, rew, done, info = env.step(data)
                obs, reg, act = _observe_all(env, route)
                # per drone: its stream ends here by a terminal event (crash, or the
                # episode ending with all rescued / all crashed) or by the time limit
                crashed = was & ~act
                term = crashed | (was & done & (info["outcome"] != "timeout"))
                trunc = was & act & done & (info["outcome"] == "timeout")
                out = dict(rew=rew.astype(np.float32), term=term, trunc=trunc, done=done)
                if done:
                    out.update(final_obs=obs, final_reg=reg, outcome=info["outcome"],
                               rescued=info["rescued"], crashes=int(sum(o == "crash" for o in env.outcome)),
                               steps=env.steps, drone_hits=int(sum(env.drone_hits)))
                    env.reset()
                    obs, reg, act = _observe_all(env, route)
                remote.send((obs, reg, act, out))
            elif cmd == "eval_reset":
                # fixed episode list: same reseed every time, so successive held-out
                # checks fly identical (layout, drop) episodes
                env.rng = np.random.default_rng([spec.get("seed", 0), 7])
                ev["k"], ev["n"] = 0, data
                env.reset(idx=0)
                remote.send(_observe_all(env, route))
            elif cmd == "eval_step":
                _, _, done, info = env.step(data)
                res = None
                if done:
                    res = dict(outcome=info["outcome"], rescued=info["rescued"],
                               crashes=int(sum(o == "crash" for o in env.outcome)))
                    ev["k"] += 1
                    if ev["k"] < ev["n"]:
                        env.reset(idx=ev["k"] // 2)       # 2 drops per layout
                obs, reg, act = _observe_all(env, route)
                remote.send((obs, reg, act, res, ev["k"] >= ev["n"]))
            elif cmd == "close":
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        env.close()
        remote.close()


class MultiVecEnv:
    def __init__(self, specs):
        self.n = len(specs)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in specs])
        self.ps = []
        for wr, r, s in zip(self.work_remotes, self.remotes, specs):
            p = Process(target=_worker, args=(wr, r, s), daemon=True)
            p.start()
            wr.close()
            self.ps.append(p)

    @staticmethod
    def _stack(outs):
        obs, reg, act = zip(*[o[:3] for o in outs])
        return np.stack(obs), np.stack(reg), np.stack(act)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return self._stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        outs = [r.recv() for r in self.remotes]
        obs, reg, act = self._stack(outs)
        return obs, reg, act, [o[3] for o in outs]

    def eval_reset(self, n_eps):
        for r in self.remotes:
            r.send(("eval_reset", n_eps))
        return self._stack([r.recv() for r in self.remotes])

    def eval_step(self, idx, actions):
        for i, a in zip(idx, actions):
            self.remotes[i].send(("eval_step", a))
        return [self.remotes[i].recv() for i in idx]

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=5)
