"""
Record one three-drone episode in ONE course (course_multi_env.py) to a GIF + MP4.

    python ppo3d/record_course_multi.py --course scattered_debris \
        --ck models/three_drone_scattered_debris.pt --seed 500 --layout 0 --rep 1 \
        --out videos/scattered_s500_l0_r1

The episode is the one evaluate_course_multi.py flies for (seed, layout, rep): same
pool, same rng reseeding, noise off, safety filter k 6. So the clip's outcome is the
outcome in the evaluation CSV.

Frames come from PyBullet's offscreen renderer (one fixed oblique camera over the
whole 8 m x 8 m course). Drones are 0.15 m across, so each drone is also drawn as a
coloured ring with its number and a trail of its path, and each target as a letter
(red while waiting, green once rescued). The rings and trails are drawn on the image
after rendering, so they stay visible under the aperture slab. Nothing drawn changes
the episode: the target spheres have no collision shape, and the drone colours are
visual only.

narrow_channel is roofed, so no camera above it sees in. Its frames come from a
second, render-only PyBullet client: the same wall boxes WITHOUT the roof, and the
drones copied into it at their simulated pose every frame. The simulation itself
keeps the roof (it still collides and the drones' rays still see it).

The MP4 needs ffmpeg on the PATH (skipped without it). Also writes <out>_trace.npz (per-step positions, active flags, assigned targets) for
plot_course_multi.py.
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont

COLS = [(31, 119, 180), (240, 120, 0), (148, 80, 200)]      # drone 1, 2, 3
TNAME = "ABC"
WAIT, DONE = (200, 30, 30), (20, 150, 60)


def _font(sz, bold=False):
    for f in (("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


class Cam:
    def __init__(self, course, w, h, client):
        self.w, self.h, self.client = w, h, client
        if course == "aperture_field":
            eye, look = [2.6, -5.6, 8.6], [0.0, 0.5, 0.6]
        elif course == "narrow_channel":
            eye, look = [0.0, -2.2, 8.2], [0.0, 0.1, 0.4]
        else:
            eye, look = [2.6, -5.6, 9.2], [0.0, 0.5, 0.4]
        self.view = p.computeViewMatrix(eye, look, [0, 0, 1], physicsClientId=client)
        self.proj = p.computeProjectionMatrixFOV(fov=52, aspect=w / h, nearVal=0.1,
                                                 farVal=60, physicsClientId=client)
        V = np.array(self.view).reshape(4, 4).T
        P = np.array(self.proj).reshape(4, 4).T
        self.M = P @ V

    def render(self):
        img = p.getCameraImage(self.w, self.h, self.view, self.proj, shadow=1,
                               lightDirection=[0.6, -0.4, 1.2],
                               renderer=p.ER_TINY_RENDERER, physicsClientId=self.client)
        return np.reshape(np.array(img[2], dtype=np.uint8), (self.h, self.w, 4))[:, :, :3]

    def px(self, x):
        c = self.M @ np.array([x[0], x[1], x[2], 1.0])
        return ((c[0] / c[3] + 1) * 0.5 * self.w, (1 - c[1] / c[3]) * 0.5 * self.h)


def load_policy(path):
    import torch
    from policy import ActorCritic, RunningNorm
    from drone_env import MAP_CH, MAP_N
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "nets" in ck:
        ck = {"net": ck["nets"][0], "norm": ck["norms"][0], "sensor": ck.get("sensor", "v3")}
    net = ActorCritic(128 + MAP_CH * MAP_N * MAP_N, 3, map_shape=(MAP_CH, MAP_N, MAP_N))
    net.load_state_dict(ck["net"])
    net.eval()
    norm = RunningNorm(128)
    norm.load_state_dict(ck["norm"])
    norm.frozen = True

    def act(o):
        with torch.no_grad():
            return net.act_greedy(torch.as_tensor(norm(o)[None]))[0].numpy()
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True, choices=["scattered_debris", "aperture_field", "narrow_channel"])
    ap.add_argument("--ck", required=True)
    ap.add_argument("--seed", type=int, default=500)
    ap.add_argument("--layout", type=int, default=0)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--pool", type=int, default=8)
    ap.add_argument("--shield", type=float, default=6.0)
    ap.add_argument("--every", type=int, default=3, help="one frame per N control steps")
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True, help="path without extension")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(2)
    from course_multi_env import CourseMultiEnv
    env = CourseMultiEnv(a.course, pool_size=a.pool, seed=a.seed, shield=a.shield)
    ck = torch.load(a.ck, map_location="cpu", weights_only=False)
    if ck.get("sensor") == "v2":                    # narrow_channel: convert to v3 (same actions)
        from warm_start_v3 import convert
        conv = os.path.join(tempfile.mkdtemp(prefix="v3_"), "as_v3.pt")
        convert(a.ck, conv)
        a.ck = conv
    act = load_policy(a.ck)
    env.rng = np.random.default_rng([a.seed, 7, a.layout, a.rep])
    obs = env.reset(idx=a.layout)
    cl = env.client
    mirror = None
    if a.course == "narrow_channel":                # render-only copy without the roof
        import pybullet_data
        vis = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=vis)
        p.loadURDF("plane.urdf", physicsClientId=vis)
        for centre, half, quat in env._pool[a.layout]["boxes"]:
            if max(half) > 2.0 or centre[2] > 1.6:  # arena shell, roof
                continue
            g = 0.40 + 0.22 * ((hash((round(centre[0], 2), round(centre[1], 2),
                                      round(centre[2], 2))) % 100) / 100.0)
            vs = p.createVisualShape(p.GEOM_BOX, halfExtents=list(half),
                                     rgbaColor=[g, g * 0.96, g * 0.90, 1.0], physicsClientId=vis)
            p.createMultiBody(0, -1, vs, basePosition=list(centre), baseOrientation=list(quat),
                              physicsClientId=vis)
        mirror = []
        for k in range(3):
            vs = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.11, 0.11, 0.045],
                                     rgbaColor=[c / 255 for c in COLS[k]] + [1.0],
                                     physicsClientId=vis)
            mirror.append(p.createMultiBody(0, -1, vs, basePosition=[0, 0, -5],
                                            physicsClientId=vis))
    else:
        vis = cl
        for k, ag in enumerate(env.agents):
            p.changeVisualShape(ag._drone, -1, rgbaColor=[c / 255 for c in COLS[k]] + [1.0],
                                physicsClientId=cl)

    def sync():
        if mirror is None:
            return
        for k, ag in enumerate(env.agents):
            if ag._drone is not None:
                pos, q = p.getBasePositionAndOrientation(ag._drone, physicsClientId=cl)
            else:
                pos, q = [0, 0, -5], [0, 0, 0, 1]
            p.resetBasePositionAndOrientation(mirror[k], pos, q, physicsClientId=vis)

    spheres = []
    for t in env.targets:
        vs = p.createVisualShape(p.GEOM_SPHERE, radius=0.14, rgbaColor=[0.85, 0.1, 0.1, 1],
                                 physicsClientId=vis)
        spheres.append(p.createMultiBody(0, -1, vs, basePosition=t.tolist(), physicsClientId=vis))

    cam = Cam(a.course, a.width, a.height, vis)
    f_big, f_small, f_lab = _font(17, True), _font(14), _font(15, True)
    name = {"scattered_debris": "Scattered debris", "aperture_field": "Aperture field",
            "narrow_channel": "Narrow channel"}[a.course]
    title = a.title or f"{name}: 3 drones, 3 targets, one shared IPPO policy"
    hz = env.agents[0].CTRL_HZ

    pos_log, act_log, goal_log = [], [], []
    trails = [[] for _ in range(3)]
    last = [None] * 3
    frames = []

    def snapshot(info_rescued):
        sync()
        img = Image.fromarray(cam.render())
        d = ImageDraw.Draw(img, "RGBA")
        for j, t in enumerate(env.targets):
            x, y = cam.px(t)
            col = WAIT if env.remaining[j] else DONE
            d.ellipse([x - 11, y - 11, x + 11, y + 11], outline=col + (255,), width=3)
            d.text((x + 12, y - 22), TNAME[j], font=f_lab, fill=col + (255,))
        for k in range(3):
            pts = [cam.px(q) for q in trails[k]]
            if len(pts) > 1:
                d.line(pts, fill=COLS[k] + (210,), width=2)
            if last[k] is not None:
                x, y = cam.px(last[k])
                if env.active[k]:
                    d.ellipse([x - 8, y - 8, x + 8, y + 8], outline=COLS[k] + (255,), width=3)
                elif env.outcome[k] == "done":          # landed and removed: not drawn
                    continue
                else:
                    d.line([x - 7, y - 7, x + 7, y + 7], fill=COLS[k] + (255,), width=3)
                    d.line([x - 7, y + 7, x + 7, y - 7], fill=COLS[k] + (255,), width=3)
                d.text((x + 9, y + 2), str(k + 1), font=f_lab, fill=COLS[k] + (255,))
        # heads-up text
        d.rectangle([0, 0, a.width, 50], fill=(255, 255, 255, 215))
        d.text((10, 6), title, font=f_big, fill=(25, 25, 25, 255))
        d.text((10, 28), f"t = {env.steps / hz:4.1f} s   rescued {info_rescued}/3",
               font=f_small, fill=(70, 70, 70, 255))
        x0 = a.width - 430
        for k in range(3):
            ag = env.agents[k]
            if not env.active[k]:
                s = "crashed" if env.outcome[k] == "crash" else (
                    f"rescued {TNAME[env.rescued_by.index(k)]}" if k in env.rescued_by else "done")
            elif ag.goal is None:
                s = "no target left"
            else:
                s = f"-> {TNAME[ag.goal]}"
            d.text((x0 + 143 * k, 28), f"drone {k + 1} {s}", font=f_small,
                   fill=COLS[k] + (255,))
        return img

    rescued = 0
    for k, ag in enumerate(env.agents):
        last[k] = ag._state()[0].copy()
        trails[k].append(last[k])
    frames.append(snapshot(0))
    while True:
        acts = np.zeros((3, 3))
        for k in range(3):
            if env.active[k]:
                acts[k] = act(obs[k])
        goal_log.append([-1 if ag.goal is None else ag.goal for ag in env.agents])
        obs, _, done, info = env.step(acts)
        rescued = info["rescued"]
        for j in range(3):
            if not env.remaining[j]:
                p.changeVisualShape(spheres[j], -1, rgbaColor=[0.1, 0.6, 0.25, 1],
                                    physicsClientId=vis)
        row = np.full((3, 3), np.nan)
        for k, ag in enumerate(env.agents):
            if ag._drone is not None:
                last[k] = ag._state()[0].copy()
                row[k] = last[k]
                if env.steps % 2 == 0:
                    trails[k].append(last[k])
        pos_log.append(row)
        act_log.append(list(env.active))
        if env.steps % a.every == 0 or done:
            frames.append(snapshot(rescued))
        if done:
            break
    outcome = info["outcome"]
    print(f"{a.course} seed {a.seed} layout {a.layout} rep {a.rep}: {outcome}, "
          f"rescued {rescued}, {env.steps} steps, crashes "
          f"{sum(o == 'crash' for o in env.outcome)}, rescued_by {env.rescued_by}")

    frames += [frames[-1]] * 24
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fps = hz / a.every
    frames[0].save(a.out + ".gif", save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    if has_ffmpeg:
        tmp = a.out + "_frames"
        os.makedirs(tmp, exist_ok=True)
        for i, f in enumerate(frames):
            f.save(os.path.join(tmp, f"{i:05d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}",
                        "-i", os.path.join(tmp, "%05d.png"), "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", "-crf", "20", a.out + ".mp4"], check=True)
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)
    np.savez(a.out + "_trace.npz", pos=np.array(pos_log), active=np.array(act_log),
             goal=np.array(goal_log), targets=env.targets, rescued_by=np.array(
                 [-1 if b is None else b for b in env.rescued_by]),
             rescued_at=np.array([-1 if t is None else t for t in env.rescued_at]),
             outcome=outcome, course=a.course, seed=a.seed, layout=a.layout, rep=a.rep)
    for f in (".gif", ".mp4") if has_ffmpeg else (".gif",):
        print(f"  -> {a.out + f}  ({os.path.getsize(a.out + f) / 1e6:.1f} MB)")
    env.close()


if __name__ == "__main__":
    main()
