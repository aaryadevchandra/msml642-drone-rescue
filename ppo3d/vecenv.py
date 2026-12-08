"""
Parallel environments, one process each.

Kept free of torch on purpose: rollout collection is the bottleneck for this
workload (PyBullet stepping is CPU-bound and serial), so this is the part worth
parallelising, and keeping it torch-free makes it testable on its own.
"""
from multiprocessing import Pipe, Process

import numpy as np


def _worker(remote, parent, spec):
    parent.close()
    from drone_env import RescueDroneEnv
    env = RescueDroneEnv(**spec)
    ev = {"k": 0, "n": 0}
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "eval_reset":
                # A fixed episode list: the rng is reseeded the same way every time
                # (as in evaluate.py), so successive evaluations fly identical
                # (layout, spawn) episodes and differ only by the policy.
                env.rng = np.random.default_rng([spec.get("seed", 0), 7])
                ev["k"], ev["n"] = 0, data
                remote.send(env.reset(idx=0))
            elif cmd == "eval_step":
                obs, r, done, info = env.step(data)
                outcome = None
                if done:
                    outcome = info["outcome"]
                    ev["k"] += 1
                    if ev["k"] < ev["n"]:
                        obs = env.reset(idx=ev["k"])
                remote.send((obs, outcome, ev["k"] >= ev["n"]))
            elif cmd == "step":
                obs, r, done, info = env.step(data)
                if done:
                    info["final_obs"] = obs
                    obs = env.reset()
                remote.send((obs, r, done, info))
            elif cmd == "reset":
                remote.send(env.reset())
            elif cmd == "difficulty":
                env.set_difficulty(data, seed=spec.get("seed", 0))
                remote.send(True)
            elif cmd == "dims":
                remote.send((env.obs_dim, env.act_dim, env.vec_dim, env.map_shape))
            elif cmd == "close":
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        env.close()
        remote.close()


class VecEnv:
    """One process per environment. Rollout collection is the bottleneck, not the update."""

    def __init__(self, specs):
        self.n = len(specs)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in specs])
        self.ps = []
        for wr, r, s in zip(self.work_remotes, self.remotes, specs):
            p = Process(target=_worker, args=(wr, r, s), daemon=True)
            p.start()
            wr.close()
            self.ps.append(p)
        self.remotes[0].send(("dims", None))
        self.obs_dim, self.act_dim, self.vec_dim, self.map_shape = self.remotes[0].recv()

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        out = [r.recv() for r in self.remotes]
        obs, rew, done, info = zip(*out)
        return np.stack(obs), np.array(rew, np.float32), np.array(done), list(info)

    def eval_reset(self, n_eps):
        for r in self.remotes:
            r.send(("eval_reset", n_eps))
        return np.stack([r.recv() for r in self.remotes])

    def eval_step(self, idx, actions):
        """Step only the workers in `idx`; returns [(obs, outcome or None, finished)]."""
        for i, a in zip(idx, actions):
            self.remotes[i].send(("eval_step", a))
        return [self.remotes[i].recv() for i in idx]

    def set_difficulty(self, d):
        for r in self.remotes:
            r.send(("difficulty", d))
        for r in self.remotes:
            r.recv()

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=5)


