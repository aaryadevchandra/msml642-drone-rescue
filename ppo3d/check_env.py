"""
Feasibility check. Needs numpy + pybullet only -- no torch.

Extracts the discrete collision-free path straight out of the geodesic field and
flies it with a waypoint controller. If this cannot reach the target the task is
impossible and no amount of training will fix it; if it can, any failure the
learner has is the policy's, not the environment's.

    python check_env.py
"""
import numpy as np
import pybullet as p

from drone_env import RescueDroneEnv

NB = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
      if (i, j, k) != (0, 0, 0)]


def cell_path(gf, start):
    """Greedy descent over grid cells -- every cell is free, so the path is safe."""
    c, out = gf.index(start), []
    out.append(c)
    for _ in range(4000):
        best, bv = None, gf.field[c]
        for d in NB:
            n = tuple(c[i] + d[i] for i in range(3))
            if all(0 <= n[i] < gf.shape[i] for i in range(3)) and not gf.occ[n] \
               and gf.field[n] < bv:
                best, bv = n, gf.field[n]
        if best is None:
            break
        c = best
        out.append(c)
        if bv <= 1e-9:
            break
    return [np.array(gf.lo) + (np.array(c) + 0.5) * gf.cell for c in out]


def follow(env, pts, speed=0.55, reach=0.13):
    i = 0
    while True:
        pos = np.array(p.getBasePositionAndOrientation(
            env._drone, physicsClientId=env.client)[0])
        while i < len(pts) - 1 and np.linalg.norm(pts[i] - pos) < reach:
            i += 1
        v = pts[i] - pos
        n = np.linalg.norm(v)
        a = (v / n) * min(1.0, n / 0.5) * speed if n > 1e-6 else np.zeros(3)
        _, _, done, info = env.step(a)
        if done:
            return info


def main(episodes=10):
    for scene in ("scattered_debris", "aperture_field", "narrow_channel"):
        for diff in (0.0, 1.0):
            env = RescueDroneEnv(scene=scene, action_mode="vel", difficulty=diff,
                                 pool_size=max(episodes, 4), seed=4)
            res, plen, detour = {}, [], []
            for lay, tgt, gf in env._pool:
                above = np.array([tgt[0], tgt[1], min(3.2, tgt[2] + 2.4)])
                if not gf.occ[gf.index(above)]:
                    detour.append(gf.distance(above) / max(np.linalg.norm(above - tgt), 1e-6))
            for ep in range(episodes):
                env.reset(idx=ep)
                pos = np.array(p.getBasePositionAndOrientation(
                    env._drone, physicsClientId=env.client)[0])
                pts = cell_path(env.gf, pos)
                plen.append(len(pts))
                info = follow(env, pts)
                res[info["outcome"]] = res.get(info["outcome"], 0) + 1
            print(f"{scene:18s} diff {diff:.1f}: {str(res):38s} "
                  f"path {np.mean(plen):4.0f} cells  geodesic detour x{np.mean(detour):.2f}  "
                  f"success {res.get('success', 0) / episodes:.0%}")
            env.close()


if __name__ == "__main__":
    main()
