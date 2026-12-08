"""
Record an episode to an animated GIF, headlessly.

No GUI window and no screen capture: frames come from PyBullet's offscreen
renderer, so this runs the same whether or not anyone is watching.

    python record.py --scene aperture_field --controller path
    python record.py --scene aperture_field --controller policy   # models/<scene>.pt

--controller path    the geodesic path follower from check_env.py (a reference
                     controller, not learned -- label it as such in a report)
--controller policy  a trained checkpoint

Only successful episodes are written, so it retries until one lands.
"""
import argparse
import math
import os

import numpy as np
import pybullet as p
from PIL import Image

from drone_env import RescueDroneEnv, RAY_MAX
import scenes

NB = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
      if (i, j, k) != (0, 0, 0)]


# ------------------------------------------------------------------ controllers
def cell_path(gf, start):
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


class PathController:
    name = "geodesic path follower (reference, not learned)"

    def reset(self, env):
        pos = np.array(p.getBasePositionAndOrientation(
            env._drone, physicsClientId=env.client)[0])
        self.pts, self.i = cell_path(env.gf, pos), 0

    def __call__(self, env, obs):
        pos = np.array(p.getBasePositionAndOrientation(
            env._drone, physicsClientId=env.client)[0])
        while self.i < len(self.pts) - 1 and np.linalg.norm(self.pts[self.i] - pos) < 0.13:
            self.i += 1
        v = self.pts[self.i] - pos
        n = np.linalg.norm(v)
        return (v / n) * min(1.0, n / 0.5) * 0.55 if n > 1e-6 else np.zeros(3)


class PolicyController:
    name = "learned policy"

    def __init__(self, ck, env):
        import torch
        from policy import ActorCritic, RunningNorm
        self.torch = torch
        self.net = ActorCritic(env.obs_dim, env.act_dim, map_shape=env.map_shape)
        self.norm = RunningNorm(env.vec_dim)
        self.net.load_state_dict(ck["net"])
        self.norm.load_state_dict(ck["norm"])
        self.norm.frozen = True
        self.net.eval()
        self.steps = ck.get("step", 0)
        self.name = f"learned policy ({self.steps:,} steps)"

    def reset(self, env):
        pass

    def __call__(self, env, obs):
        with self.torch.no_grad():
            return self.net.act_greedy(
                self.torch.as_tensor(self.norm(obs)[None]))[0].numpy()


# ------------------------------------------------------------------ rendering
_marker = {}


def draw_markers(env):
    """Target beacon plus a faint trace of the geodesic route.

    Debug lines only show in the GUI: the offscreen renderer used for the GIFs
    never draws them. So the target is ALSO a red sphere with a visual shape and
    NO collision shape -- the drone cannot touch it and the ray sensors cannot
    see it, so it changes nothing about the episode.
    """
    t = env.target
    old = _marker.pop(env.client, None)
    if old is not None:
        try:
            p.removeBody(old, physicsClientId=env.client)
        except p.error:
            pass
    vs = p.createVisualShape(p.GEOM_SPHERE, radius=0.16, rgbaColor=[0.9, 0.1, 0.1, 1.0],
                             physicsClientId=env.client)
    _marker[env.client] = p.createMultiBody(0, -1, vs, basePosition=t.tolist(),
                                            physicsClientId=env.client)
    p.addUserDebugLine((t - [0, 0, 0.5]).tolist(), (t + [0, 0, 0.9]).tolist(),
                       [0.9, 0.12, 0.1], 4, 0, physicsClientId=env.client)
    for r in (0.18, 0.3):
        prev = None
        for k in range(25):
            a = 2 * math.pi * k / 24
            q = [t[0] + r * math.cos(a), t[1] + r * math.sin(a), t[2]]
            if prev:
                p.addUserDebugLine(prev, q, [0.9, 0.12, 0.1], 2, 0,
                                   physicsClientId=env.client)
            prev = q


def _eye_inside(look, dist, pitch, yaw):
    """Camera position for an orbit shot that never leaves the arena.

    A fixed slow orbit put the camera outside the walls whenever the drone flew
    near the edge, and the wall then filled the frame. So the camera sits on the
    arena-centre side of what it looks at (falling back to the orbit angle near
    the centre, blended so it never jumps), and is clamped inside the walls.
    """
    c = -np.asarray(look[:2], dtype=float)
    cn = np.linalg.norm(c)
    orbit = np.array([math.cos(math.radians(yaw - 90)), math.sin(math.radians(yaw - 90))])
    w = min(cn / 2.0, 1.0)
    d = w * (c / cn if cn > 1e-6 else orbit) + (1 - w) * orbit
    d /= max(np.linalg.norm(d), 1e-6)
    horiz = dist * math.cos(math.radians(-pitch))
    eye = np.array([look[0] + d[0] * horiz, look[1] + d[1] * horiz,
                    look[2] + dist * math.sin(math.radians(-pitch))])
    lim = scenes.ARENA_XY - 0.4
    eye[:2] = np.clip(eye[:2], -lim, lim)
    return eye


def frame(env, w, h_px, yaw, trail=None):
    pos = np.array(p.getBasePositionAndOrientation(
        env._drone, physicsClientId=env.client)[0])
    if trail is not None and len(trail) > 1:
        p.addUserDebugLine(trail[-2].tolist(), trail[-1].tolist(),
                           [1.0, 0.55, 0.1], 2.5, 0, physicsClientId=env.client)
    # Camera framing is per-scene; one rule does not fit all three.
    if env.scene_name == "aperture_field" and pos[2] < 1.90:
        # Under the slab a high camera just films the slab. Drop down and
        # flatten out so the lower chamber is visible.
        look, dist, pitch = 0.5 * (pos + env.target), 2.8, -10
    elif env.scene_name == "narrow_channel":
        # Above difficulty 0.5 the passage is roofed, so it is a tunnel and no
        # overhead camera can see into it. Chase the drone from just behind and
        # above instead, looking along its direction of travel.
        _, vel, _, _ = env._state()
        h = np.array([vel[0], vel[1], 0.0])
        n = np.linalg.norm(h)
        if n <= 0.15:
            # Stationary (e.g. the first frame): face down the corridor, i.e.
            # along the free-space path. Facing the target in a straight line put
            # the camera outside the arena wall at the entrance. Rendering only;
            # the policy never sees this.
            e = 0.2
            h = -np.array([env.gf.distance(pos + [e, 0, 0]) - env.gf.distance(pos - [e, 0, 0]),
                           env.gf.distance(pos + [0, e, 0]) - env.gf.distance(pos - [0, e, 0]),
                           0.0])
            n = np.linalg.norm(h)
            if not np.isfinite(n) or n < 1e-6:
                h, n = env.target - pos, None
                h[2] = 0.0
            h = h / max(np.linalg.norm(h), 1e-6)
        else:
            h = h / n
        eye = pos - h * 1.7 + np.array([0.0, 0.0, 0.55])
        # Keep the camera on the drone's side of any wall: pull it in to just
        # short of the first thing between the drone and the eye.
        hit = p.rayTest((pos + (eye - pos) * 0.08).tolist(), eye.tolist(),
                        physicsClientId=env.client)[0]
        if hit[0] >= 0 and hit[0] != env._drone:
            eye = pos + (eye - pos) * max(0.08 + 0.92 * hit[2] - 0.06, 0.12)
        view = p.computeViewMatrix(eye.tolist(), (pos + h * 1.6).tolist(),
                                   [0, 0, 1], physicsClientId=env.client)
        proj = p.computeProjectionMatrixFOV(fov=75, aspect=w / h_px, nearVal=0.05,
                                            farVal=60, physicsClientId=env.client)
        img = p.getCameraImage(w, h_px, view, proj, shadow=1,
                               lightDirection=[0.7, 0.5, 1.1],
                               renderer=p.ER_TINY_RENDERER,
                               physicsClientId=env.client)
        return np.reshape(np.array(img[2], dtype=np.uint8), (h_px, w, 4))[:, :, :3]
    else:
        look, dist, pitch = 0.75 * pos + 0.25 * env.target, 3.8, -32
    view = p.computeViewMatrix(_eye_inside(look, dist, pitch, yaw).tolist(),
                               look.tolist(), [0, 0, 1], physicsClientId=env.client)
    proj = p.computeProjectionMatrixFOV(fov=60, aspect=w / h_px, nearVal=0.1,
                                        farVal=60, physicsClientId=env.client)
    img = p.getCameraImage(w, h_px, view, proj, shadow=1,
                           lightDirection=[0.7, 0.5, 1.1],
                           renderer=p.ER_TINY_RENDERER, physicsClientId=env.client)
    return np.reshape(np.array(img[2], dtype=np.uint8), (h_px, w, 4))[:, :, :3]


def record(scene, controller, difficulty, out, width, height, every, tries, seed,
           checkpoint=None, want="success"):
    """Record the first episode whose outcome matches `want`.

    `want` is "success", "failure" (crash or timeout) or "any". Keeping only
    successes cherry-picks: the aperture policy succeeds ~53% at difficulty 1.0,
    so pair a success with a failure when showing it.
    """
    ck, sensor = None, "v1"
    if controller == "policy":
        import torch
        ck = torch.load(checkpoint or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "..", "models", f"{scene}.pt"), map_location="cpu",
                        weights_only=False)
        sensor = ck.get("sensor", "v1")
    env = RescueDroneEnv(scene=scene, action_mode="vel", difficulty=difficulty,
                         pool_size=max(6, tries), seed=seed, sensor=sensor)
    ctrl = PathController() if controller == "path" else PolicyController(ck, env)

    for attempt in range(tries):
        obs = env.reset(idx=attempt)
        ctrl.reset(env)
        draw_markers(env)
        frames, n, trail = [], 0, []
        while True:
            obs, r, done, info = env.step(ctrl(env, obs))
            n += 1
            trail.append(np.array(p.getBasePositionAndOrientation(
                env._drone, physicsClientId=env.client)[0]))
            if n % every == 0:
                frames.append(Image.fromarray(
                    frame(env, width, height, 35 + n * 0.06, trail)))
            if done:
                break
        tag = info["outcome"]
        print(f"  attempt {attempt}: {tag:8s} {n:4d} steps  entered={info['entered']}")
        if want == "any" or (tag == "success") == (want == "success"):
            for _ in range(10):
                frames.append(frames[-1])          # hold on the final frame
            frames[0].save(out, save_all=True, append_images=frames[1:],
                           duration=int(1000 * every / env.CTRL_HZ), loop=0)
            mb = os.path.getsize(out) / 1e6
            print(f"  -> {out}  ({len(frames)} frames, {mb:.1f} MB)  [{ctrl.name}]")
            env.close()
            return True
    env.close()
    print(f"  no {want} in {tries} attempts for {scene}")
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="all")
    ap.add_argument("--controller", default="path", choices=["path", "policy"])
    ap.add_argument("--difficulty", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=420)
    ap.add_argument("--every", type=int, default=3, help="record 1 frame in N")
    ap.add_argument("--tries", type=int, default=12)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--outdir", default="videos")
    ap.add_argument("--checkpoint", default=None, help="policy controller only")
    ap.add_argument("--want", default="success", choices=["success", "failure", "any"])
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    todo = (["scattered_debris", "aperture_field", "narrow_channel"]
            if a.scene == "all" else [a.scene])
    suffix = "" if a.want == "success" else f"_{a.want}"
    for s in todo:
        print(f"{s} (difficulty {a.difficulty}):")
        record(s, a.controller, a.difficulty,
               os.path.join(a.outdir, f"{s}_{a.controller}{suffix}.gif"),
               a.width, a.height, a.every, a.tries, a.seed, a.checkpoint, a.want)
