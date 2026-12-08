"""
The three rescue layouts, as box specifications.

Each builder returns a Layout: the boxes that make up the rubble, plus where the
drone may spawn and where the target sits. Boxes are returned as data rather than
spawned directly so the same list can feed both PyBullet and the geodesic field.

Coordinate convention: x, y horizontal, z up. Arena is ARENA_XY square, ARENA_Z tall.

`difficulty` runs 0 -> 1 and is the curriculum knob:
    scattered_debris : chunk count and size
    aperture_field   : hole radius shrinks
    narrow_channel   : corridor narrows
At difficulty 0 every scene is easy enough that a poor policy still succeeds
sometimes, which is what shaping needs in order to get started.
"""
from dataclasses import dataclass, field
import math
import numpy as np

ARENA_XY = 4.0          # half-width: x, y in [-4, 4]
ARENA_Z = 4.0
WALL_T = 0.2

Box = tuple  # (centre_xyz, half_extents_xyz, quaternion_xyzw)

IDENT = (0.0, 0.0, 0.0, 1.0)


def _yaw(a: float):
    return (0.0, 0.0, math.sin(a / 2), math.cos(a / 2))


def _lerp(a, b, t):
    return a + (b - a) * t


@dataclass
class Layout:
    name: str
    boxes: list = field(default_factory=list)
    spawn_lo: tuple = (-3.5, -3.5, 0.6)
    spawn_hi: tuple = (3.5, 3.5, 3.4)
    target_lo: tuple = (-3.5, -3.5, 0.75)
    target_hi: tuple = (3.5, 3.5, 0.75)
    min_separation: float = 3.0      # spawn must be at least this far from the target

    def sample_target(self, rng):
        return np.array([rng.uniform(self.target_lo[d], self.target_hi[d]) for d in range(3)])

    def sample_spawn(self, rng, target):
        for _ in range(500):
            p = np.array([rng.uniform(self.spawn_lo[d], self.spawn_hi[d]) for d in range(3)])
            if np.linalg.norm(p - target) >= self.min_separation:
                return p
        return p


# --------------------------------------------------------------------------- walls
def _arena_shell(ceiling=False):
    """Four walls and a floor plate, so the drone cannot simply fly around."""
    b, h, t = ARENA_XY, ARENA_Z, WALL_T
    boxes = [
        # The ground. plane.urdf exists in PyBullet but is NOT in this list, so
        # without an explicit floor the occupancy grid thinks z<0 is free and the
        # geodesic path happily routes through the ground.
        ((0, 0, -t), (b + 2 * t, b + 2 * t, t), IDENT),
        ((+b + t, 0, h / 2), (t, b + 2 * t, h / 2), IDENT),
        ((-b - t, 0, h / 2), (t, b + 2 * t, h / 2), IDENT),
        ((0, +b + t, h / 2), (b + 2 * t, t, h / 2), IDENT),
        ((0, -b - t, h / 2), (b + 2 * t, t, h / 2), IDENT),
    ]
    if ceiling:
        boxes.append(((0, 0, h + t), (b + 2 * t, b + 2 * t, t), IDENT))
    return boxes


# --------------------------------------------------------------------------- 1
def scattered_debris(rng, difficulty=1.0):
    """
    Chunks spread widely with many routes between them.
    Low coordination demand - this is the sanity-check scene.
    """
    boxes = _arena_shell()
    n = int(_lerp(14, 40, difficulty))
    spacing = _lerp(2.1, 1.35, difficulty)
    placed, tries = [], 0
    while len(placed) < n and tries < 4000:
        tries += 1
        x, y = rng.uniform(-3.4, 3.4), rng.uniform(-3.4, 3.4)
        if any(math.hypot(x - px, y - py) < spacing for px, py in placed):
            continue
        placed.append((x, y))
        sx = rng.uniform(0.22, _lerp(0.45, 0.75, difficulty))
        sy = rng.uniform(0.22, _lerp(0.45, 0.75, difficulty))
        sz = rng.uniform(0.3, _lerp(0.9, 1.5, difficulty))
        boxes.append(((x, y, sz), (sx, sy, sz), _yaw(rng.uniform(0, math.pi))))

    return Layout(
        name="scattered_debris",
        boxes=boxes,
        spawn_lo=(-3.4, -3.4, 0.5), spawn_hi=(3.4, 3.4, 2.6),
        target_lo=(-3.2, -3.2, 0.80), target_hi=(3.2, 3.2, 0.80),
        min_separation=4.0,
    )


# --------------------------------------------------------------------------- 2
def aperture_field(rng, difficulty=1.0, n_holes=3):
    """
    A collapsed slab with a few entry holes. The target sits on the floor
    UNDERNEATH it, so the only way in is down through one of the openings --
    and the straight line to the target points through solid rubble.
    """
    boxes = _arena_shell()
    z0 = 2.0                                    # underside of the slab
    thick = 0.16
    r = _lerp(1.30, 0.78, difficulty)           # hole radius: the curriculum knob
    # free radius after the drone-radius inflation is r - 0.20, so 0.78 still
    # leaves 0.58 m of clearance for the geodesic path to run through.
    step = 0.46

    holes = []
    for _ in range(n_holes):
        for _try in range(300):
            h = (rng.uniform(-2.9, 2.9), rng.uniform(-2.9, 2.9))
            if all(math.hypot(h[0] - q[0], h[1] - q[1]) > 2.6 for q in holes):
                holes.append(h)
                break

    for x in np.arange(-3.9, 3.91, step):
        for y in np.arange(-3.9, 3.91, step):
            if any(math.hypot(x - hx, y - hy) < r for hx, hy in holes):
                continue
            boxes.append((
                (x + rng.uniform(-.04, .04), y + rng.uniform(-.04, .04),
                 z0 + thick / 2 + rng.uniform(-.05, .05)),
                (step * 0.55, step * 0.55, thick / 2),
                _yaw(rng.uniform(-0.25, 0.25))))

    # a few columns below, so the underside is not an empty box
    for _ in range(int(_lerp(3, 9, difficulty))):
        x, y = rng.uniform(-3.2, 3.2), rng.uniform(-3.2, 3.2)
        if any(math.hypot(x - hx, y - hy) < 1.6 for hx, hy in holes):
            continue
        boxes.append(((x, y, z0 / 2), (rng.uniform(.25, .45), rng.uniform(.25, .45), z0 / 2),
                      _yaw(rng.uniform(0, math.pi))))

    lay = Layout(
        name="aperture_field",
        boxes=boxes,
        # REVERSE SHAPING. At difficulty 0 the drone starts in the lower chamber,
        # already past the slab: the terminal reward is reachable immediately and
        # shaping has something to reinforce. The spawn then climbs out through the
        # slab as difficulty rises, so by the time it starts above the rubble it
        # already knows what to do near an opening. Forward curriculum alone does
        # not work here -- widening the holes does not help a policy that has never
        # once been rewarded for descending through one.
        spawn_lo=(-3.3, -3.3, _lerp(0.9, 2.8, difficulty)),
        spawn_hi=(3.3, 3.3, _lerp(1.7, 3.6, difficulty)),
        target_lo=(-3.0, -3.0, 0.75), target_hi=(3.0, 3.0, 0.75), # always below it
        min_separation=_lerp(1.5, 2.0, difficulty),
    )
    lay.holes = holes
    return lay


# --------------------------------------------------------------------------- 3
def narrow_channel(rng, difficulty=1.0):
    """
    A winding passage barely wider than the drone. One route, no way around.
    """
    boxes = _arena_shell()
    # Difficulty above 1.0 is an evaluation-only stress test (training stops at
    # 1.0): same width, same spawn, but the bends get tighter (freq scales by
    # `difficulty`). The walls cannot close in further: at 1.0 the inflated
    # planner already rejects most layouts, and at 1.1 almost all of them.
    # Wall boxes are placed closer together above 1.0 so the steeper bends do
    # not open gaps between them. Layouts at <= 1.0 are unchanged.
    d_pos = min(difficulty, 1.0)
    half_w = _lerp(1.15, 0.78, d_pos)
    amp = rng.uniform(1.4, 2.0)
    freq = rng.uniform(0.45, 0.65) * max(1.0, difficulty)
    phase = rng.uniform(0, math.pi)
    hgt = 1.6
    step = 0.34 if difficulty <= 1.0 else 0.26

    for t in np.arange(-3.8, 3.81, step):
        cy = amp * math.sin(freq * t + phase)
        dy = amp * freq * math.cos(freq * t + phase)
        nrm = math.hypot(1.0, dy)
        px, py = -dy / nrm, 1.0 / nrm
        tang = math.atan2(dy, 1.0)
        for side in (1, -1):
            wx, wy = t + px * side * half_w, cy + py * side * half_w
            for k in range(3):
                boxes.append((
                    (wx + rng.uniform(-.03, .03), wy + rng.uniform(-.03, .03), 0.28 + k * 0.56),
                    (0.26, 0.21, 0.28),
                    _yaw(tang + rng.uniform(-.08, .08))))

    # roof over the passage so it is a tunnel, not a slot seen from above
    if difficulty > 0.5:
        for t in np.arange(-3.8, 3.81, step):
            cy = amp * math.sin(freq * t + phase)
            boxes.append(((t, cy, hgt + 0.15), (0.3, half_w + 0.3, 0.15),
                          _yaw(math.atan2(amp * freq * math.cos(freq * t + phase), 1.0))))

    # Reverse shaping again: at difficulty 0 the drone starts most of the way down
    # the corridor and only has to finish; the start walks back toward the entrance
    # as difficulty rises.
    sx = _lerp(2.2, -3.6, d_pos)
    y_start = amp * math.sin(freq * sx + phase)
    y_end = amp * math.sin(freq * 3.6 + phase)
    lay = Layout(
        name="narrow_channel",
        boxes=boxes,
        spawn_lo=(sx - 0.1, y_start - 0.1, 0.6), spawn_hi=(sx + 0.1, y_start + 0.1, 1.0),
        target_lo=(3.5, y_end, 0.80), target_hi=(3.7, y_end, 0.80),
        min_separation=_lerp(0.8, 5.0, d_pos),
    )
    return lay


BUILDERS = {
    "scattered_debris": scattered_debris,
    "aperture_field": aperture_field,
    "narrow_channel": narrow_channel,
}


class _RNG:
    """Thin shim so the builders can use .uniform like random.Random."""

    def __init__(self, seed):
        self._r = np.random.default_rng(seed)

    def uniform(self, a, b):
        return float(self._r.uniform(a, b))

    def random(self):
        return float(self._r.random())

    def choice(self, seq):
        return seq[int(self._r.integers(len(seq)))]


def build(name, seed, difficulty=1.0):
    """Deterministic given (name, seed, difficulty)."""
    return BUILDERS[name](_RNG(seed), difficulty)
