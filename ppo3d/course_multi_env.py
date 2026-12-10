"""
Three drones, three targets, ONE course (scattered_debris or aperture_field; the
narrow_channel variant has its own rules, below).

    env = CourseMultiEnv("scattered_debris", pool_size=8, seed=0)

The course is the single-drone layout from scenes.build at difficulty 1.0, arena
shell included, unchanged. In it:
  - three targets, each sampled from the course's target box with the single-course
    rule (free cell with room to hover), at least TARGET_SEP apart, every one
    reachable from the spawn box;
  - three drones, each dropped in the course's spawn box, at least MIN_SEP apart
    and at least DROP_SEP (2 m) from every target;
  - ANY drone may rescue ANY remaining target by getting within GOAL_RADIUS of it;
  - target allocation is a fixed rule, not learned: the assignment of drones to
    remaining targets that covers as many distinct targets as possible, then has
    the least total path (geodesic) length. Re-solved at reset, after every rescue
    and after every crash. (Nearest-target alone would send all three drones,
    dropped in the same box, to the same target.)
  - the episode ends when all three are rescued, every drone has crashed, or at
    MAX_STEPS. A crashed drone is removed; the others go on.

Each drone's observation is exactly the single-course sensor v3 observation: its own
rays (which hit the other drones), its own memory map, and the privileged geodesic
distance and path direction to ITS assigned target. No communication. The reward
is the single-course reward per drone (progress to its target, +50 per rescue it
makes, -25 crash, contact, near-rubble, time, exploration and, in aperture, the
one-time +10 for getting below the slab).

Built on multi_env.MultiDroneEnv: the course sits where that env's middle region
is (x offset 0), so its map, observation and step code apply unchanged.

narrow_channel is different: one roofed lane ~1.1 m wide, a 0.2 m start box at the
entrance and the target always at the dead end, so the rules above do not fit:
  - targets: one in the usual end box; two more on the corridor centre line (the
    middle of the free band across the corridor at z 0.8), at least CH_TARGET_GAP
    of path apart and from the end target, with the usual hover room, and at least
    CH_LEAD_GAP of path ahead of the lead drone;
  - drones in single file: the rear one in the usual start box, the others on the
    centre line further in, each the first path point CH_DROP_GAP (straight line)
    past the one behind, +-0.1 m of path, z 0.6-1.0;
  - one survivor per drone: any drone may rescue any target, but a drone stays
    with the first survivor it reaches. It LANDS: it is removed from the simulation
    with outcome "done", so it never blocks the lane;
  - allocation keeps the file in order: the drone nearest the far end (the lead)
    takes the target nearest the entrance, the next drone the next target, and so
    on. Re-solved after every rescue and every crash, from where the drones are.
    (Taking turns this way, each drone's own target is the first one on its way.)
  - an episode where every drone has crashed or landed with targets left is
    "stranded" if any landed, else "all_crashed".
"""
import itertools

import numpy as np

import scenes
from drone_env import RescueDroneEnv
from geodesic import GeodesicField
from multi_env import MultiDroneEnv, MultiField, _Agent

import pybullet as p
import pybullet_data
from drone_env import GRAVITY


class CourseField(MultiField):
    """MultiField (scipy Dijkstra, one field per target) over a single course's grid,
    with the single-course env's bounds."""

    def __init__(self, boxes, cell, radius):
        lo = (-scenes.ARENA_XY - 0.3, -scenes.ARENA_XY - 0.3, 0.0)
        hi = (scenes.ARENA_XY + 0.3, scenes.ARENA_XY + 0.3, scenes.ARENA_Z)
        self.base = GeodesicField(lo, hi, cell, boxes, drone_radius=radius)
        self.occ = self.base.occ
        self.shape = self.base.shape
        self._graph = None


class CourseMultiEnv(MultiDroneEnv):
    N_DRONES = 3
    N_TARGETS = 3
    MAX_STEPS = 1600            # one course alone allows 800 for one drone and one target
    MIN_SEP = 1.0               # between drones at the drop
    TARGET_SEP = 2.0            # between targets
    DROP_SEP = 2.0              # drop to every target, straight line (one target alone: 4 m in
                                # scattered, but 4 m from all three leaves almost no room)
    SLAB_Z = 1.85               # aperture: below this is "through the slab" (as drone_env)
    single = True               # tells multi_vecenv: one course, one policy
    _half_x = scenes.ARENA_XY   # out-of-bounds line in x (MultiDroneEnv.step)
    CH_DROP_GAP = 1.3           # channel: drones this far apart (straight line), along the path
    CH_LEAD_GAP = 1.5           # channel: lead drone to the nearest target, path length
    CH_TARGET_GAP = 2.0         # channel: between targets, path length

    def __init__(self, course="scattered_debris", pool_size=8, seed=0, cell=0.18,
                 shield=6.0, shield_dmin=0.25, gui=False):
        assert course in ("scattered_debris", "aperture_field", "narrow_channel"), course
        self.course = course
        self.cell = cell
        self.subgoals = False
        self.rng = np.random.default_rng(seed)
        k = float(shield[0] if isinstance(shield, (tuple, list)) else shield)
        self.shield = (k, k, k)
        self.shield_dmin = shield_dmin
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -GRAVITY, physicsClientId=self.client)
        p.setTimeStep(1.0 / RescueDroneEnv.PHYS_HZ, physicsClientId=self.client)
        p.setPhysicsEngineParameter(numSubSteps=1, physicsClientId=self.client)
        p.loadURDF("plane.urdf", physicsClientId=self.client)       # once: reloading leaks bodies
        self.agents = [_Agent(self.client, 0.0, shield_dmin) for _ in range(self.N_DRONES)]
        self.act_dim = 3
        self._body_ids = []
        self._pool = self._build_pool(pool_size, seed)

    # ----------------------------------------------------------------- layouts
    def _build_pool(self, n, seed):
        """n (layout, 3 targets, 3 geodesic fields). Layout seeds seed*10000 + i, as in
        the single-course env; a layout without three valid, separated, reachable
        targets is skipped (up to 10n tries)."""
        if self.course == "narrow_channel":
            return self._build_pool_channel(n, seed)
        pool = []
        R = RescueDroneEnv.RADIUS
        i = 0
        while len(pool) < n and i < 10 * n:
            lay_seed = seed * 10_000 + i
            i += 1
            lay = scenes.build(self.course, lay_seed, 1.0)
            cf = CourseField(lay.boxes, self.cell, R)
            rng = np.random.default_rng([lay_seed, 0xC0FFEE])
            targets = []
            for _ in range(400):
                if len(targets) == self.N_TARGETS:
                    break
                tg = np.array([rng.uniform(lay.target_lo[d], lay.target_hi[d]) for d in range(3)])
                ti = cf.base.index(tg)
                if cf.occ[ti]:
                    continue
                sl = tuple(slice(max(0, ti[d] - 1), ti[d] + 2) for d in range(3))
                if cf.occ[sl].any():                     # room to hover at the target
                    continue
                if any(np.linalg.norm(tg - t) < self.TARGET_SEP for t in targets):
                    continue
                targets.append(tg)
            if len(targets) < self.N_TARGETS:
                continue
            gfs = cf.fields(targets)
            probes = [np.array([rng.uniform(lay.spawn_lo[d], lay.spawn_hi[d]) for d in range(3)])
                      for _ in range(40)]
            free = [q for q in probes if not cf.occ[cf.base.index(q)]]
            good = sum(all(np.isfinite(g.field[g.index(q)]) for g in gfs) for q in free)
            if len(free) < 3 or good < 0.8 * len(free):
                continue
            # enough of the spawn box must be a legal drop (free, reachable, far
            # enough from every target) to place three drones 1 m apart
            drops = [np.array([rng.uniform(lay.spawn_lo[d], lay.spawn_hi[d]) for d in range(3)])
                     for _ in range(300)]
            legal = [q for q in drops
                     if all(np.linalg.norm(q - t) >= self.DROP_SEP for t in targets)
                     and not cf.occ[cf.base.index(q)]
                     and all(np.isfinite(g.field[g.index(q)]) for g in gfs)]
            if len(legal) < 15:
                continue
            pool.append(dict(boxes=lay.boxes, lay=lay, targets=np.array(targets), gfs=gfs,
                             lay_seed=lay_seed))
        if not pool:
            raise RuntimeError("no valid layouts")
        return pool

    # ----------------------------------------------------------------- reset
    def reset(self, idx=None):
        i = self.rng.integers(len(self._pool)) if idx is None else idx % len(self._pool)
        e = self._pool[i]
        self.layout_idx = int(i)
        self.targets, self.gfs, self.lay = e["targets"], e["gfs"], e["lay"]
        self._spawn_bodies(e["boxes"])
        self.remaining = [True] * self.N_TARGETS
        self.rescued_by = [None] * self.N_TARGETS
        self.rescued_at = [None] * self.N_TARGETS

        lay, g0 = self.lay, self.gfs[0]
        spawns = self._drops_channel(e) if self.course == "narrow_channel" else []
        for _ in range(0 if spawns else 5000):
            if len(spawns) == self.N_DRONES:
                break
            q = np.array([self.rng.uniform(lay.spawn_lo[d], lay.spawn_hi[d]) for d in range(3)])
            if any(np.linalg.norm(q - t) < self.DROP_SEP for t in self.targets):
                continue
            gi = g0.index(q)
            if g0.occ[gi] or not all(np.isfinite(g.field[gi]) for g in self.gfs):
                continue
            if any(np.linalg.norm(q - s) < self.MIN_SEP for s in spawns):
                continue
            spawns.append(q)
        if len(spawns) < self.N_DRONES:
            raise RuntimeError("could not place the drones")
        self.spawn_regions = [1] * self.N_DRONES

        for a in self.agents:
            if a._drone is not None:
                p.removeBody(a._drone, physicsClientId=self.client)
                a._drone = None
        self.active = [True] * self.N_DRONES
        self.outcome = [None] * self.N_DRONES
        self.hits = [0] * self.N_DRONES
        self.drone_hits = [0] * self.N_DRONES
        self.steps = 0
        self.crash_info = [None] * self.N_DRONES
        for a, q in zip(self.agents, spawns):
            a._spawn_drone(q)
            a._shield_dv = 0.0
            a.maps = [self._new_map() for _ in range(3)]
            a.rescues = 0
            a.goal, a.gf, a.target = None, None, None
            a._entry = self.course != "aperture_field" or q[2] < self.SLAB_Z
        self._ids = [a._drone for a in self.agents]
        self._assign()
        for a in self.agents:
            pos, _, _, R = a._state()
            a._rays_now = a._rays(pos, R)
            self._update_maps(a, pos)
        return [self.observe(k) for k in range(self.N_DRONES)]

    # ----------------------------------------------------------------- targets
    def _assign(self):
        """Drones -> remaining targets: cover the most distinct targets, then the least
        total geodesic length (brute force: at most 3^3 = 27 assignments)."""
        if self.course == "narrow_channel":
            return self._assign_channel()
        left = [j for j in range(self.N_TARGETS) if self.remaining[j]]
        flying = [k for k in range(self.N_DRONES) if self.active[k]]
        if not left or not flying:
            return
        pos = {k: self.agents[k]._state()[0] for k in flying}
        dist = {(k, j): self.gfs[j].distance(pos[k]) for k in flying for j in left}
        best, best_key = None, None
        for combo in itertools.product(left, repeat=len(flying)):
            key = (-len(set(combo)), sum(dist[k, j] for k, j in zip(flying, combo)))
            if best_key is None or key < best_key:
                best, best_key = combo, key
        for k, j in zip(flying, best):
            a = self.agents[k]
            if a.goal != j:
                a.goal = j
                a.gf, a.target = self.gfs[j], self.targets[j]
                a._prev_d = a.gf.distance(pos[k])
                a._sub_key = None

    # ----------------------------------------------------------------- step
    def step(self, actions):
        was = list(self.active)
        obs, rew, done, info = super().step(actions)
        # aperture: one-time +10 for getting below the slab (as drone_env)
        if self.course == "aperture_field":
            for k, a in enumerate(self.agents):
                if was[k] and self.active[k] and not a._entry and a._state()[0][2] < self.SLAB_Z:
                    a._entry = True
                    rew[k] += RescueDroneEnv.LAM_MILESTONE
        # a crash orphans that drone's target: re-allocate
        if not done and any(w and not s for w, s in zip(was, self.active)):
            self._assign()
            obs = [self.observe(k) for k in range(self.N_DRONES)]
        if self.course == "narrow_channel":
            done, info, obs = self._land_idle(done, info, obs)
        return obs, rew, done, info

    # ----------------------------------------------------------------- narrow channel
    @staticmethod
    def _path(gf, start):
        """Shortest path (cell centres) from start to gf's target, with arc length."""
        from record import cell_path
        pts = np.array(cell_path(gf, start))
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        return pts, arc

    @staticmethod
    def _at(pts, arc, s):
        s = float(np.clip(s, 0.0, arc[-1]))
        i = int(np.searchsorted(arc, s, side="right")) - 1
        i = min(max(i, 0), len(pts) - 2)
        w = (s - arc[i]) / max(arc[i + 1] - arc[i], 1e-9)
        return pts[i] + w * (pts[i + 1] - pts[i])

    @staticmethod
    def _centre(cf, q, z):
        """(x, y, z) with y moved to the middle of the free band across the corridor
        at this x and height (inflated grid), or None if there is none."""
        b = cf.base
        i, j, k = b.index([q[0], q[1], z])
        col = cf.occ[i, :, k]
        if col[j]:
            near = [jj for jj in range(max(0, j - 3), min(len(col), j + 4)) if not col[jj]]
            if not near:
                return None
            j = min(near, key=lambda jj: abs(jj - j))
        lo = j
        while lo > 0 and not col[lo - 1]:
            lo -= 1
        hi = j
        while hi < len(col) - 1 and not col[hi + 1]:
            hi += 1
        yc = b.lo[1] + ((lo + hi) / 2 + 0.5) * b.cell
        return np.array([q[0], yc, z])

    @staticmethod
    def _hover_ok(cf, t):
        ti = cf.base.index(t)
        sl = tuple(slice(max(0, ti[d] - 1), ti[d] + 2) for d in range(3))
        return not cf.occ[sl].any()

    def _build_pool_channel(self, n, seed):
        pool = []
        R = RescueDroneEnv.RADIUS
        i = 0
        while len(pool) < n and i < 200 * n:
            lay_seed = seed * 10_000 + i
            i += 1
            lay = scenes.build(self.course, lay_seed, 1.0)
            cf = CourseField(lay.boxes, self.cell, R)
            rng = np.random.default_rng([lay_seed, 0xC0FFEE])
            # the end target, single-course rule
            far = None
            for _ in range(60):
                tg = np.array([rng.uniform(lay.target_lo[d], lay.target_hi[d]) for d in range(3)])
                if not cf.occ[cf.base.index(tg)] and self._hover_ok(cf, tg):
                    far = tg
                    break
            if far is None:
                continue
            start = (np.array(lay.spawn_lo) + np.array(lay.spawn_hi)) / 2
            if cf.occ[cf.base.index(start)]:
                continue
            g_far = cf.fields([far])[0]
            if not np.isfinite(g_far.field[g_far.index(start)]):
                continue
            pts, arc = self._path(g_far, start)
            L = arc[-1]
            # drop points: walk along the path until CH_DROP_GAP (straight line) past
            # the previous drone
            drop_s, prev = [], start
            for s in np.arange(0.5, L, 0.05):
                c = self._centre(cf, self._at(pts, arc, s), 0.8)
                if c is not None and np.linalg.norm(c[:2] - prev[:2]) >= self.CH_DROP_GAP:
                    drop_s.append(float(s))
                    prev = c
                    if len(drop_s) == 2:
                        break
            if len(drop_s) < 2:
                continue
            # two more targets on the centre line, ahead of the lead drone
            s_lo = drop_s[1] + 0.1 + self.CH_LEAD_GAP
            s_hi = L - self.CH_TARGET_GAP
            cands = []
            for s in np.arange(s_lo, s_hi + 1e-6, 0.1):
                c = self._centre(cf, self._at(pts, arc, s), 0.8)
                if c is not None and not cf.occ[cf.base.index(c)] and self._hover_ok(cf, c):
                    cands.append((s, c))
            pair = None
            for _ in range(200):
                if len(cands) < 2:
                    break
                a, b = sorted(rng.choice(len(cands), 2, replace=False))
                (sa, ca), (sb, cb) = cands[a], cands[b]
                if sb - sa >= self.CH_TARGET_GAP and np.linalg.norm(ca - cb) >= 1.2 \
                        and np.linalg.norm(cb - far) >= 1.2:
                    pair = (ca, cb)
                    break
            if pair is None:
                continue
            targets = [far, pair[1], pair[0]]          # far, middle, near
            gfs = cf.fields(targets)
            if not all(np.isfinite(g.field[g.index(start)]) for g in gfs):
                continue
            e = dict(boxes=lay.boxes, lay=lay, targets=np.array(targets), gfs=gfs,
                     lay_seed=lay_seed, path=pts, arc=arc, cf=cf, drop_s=drop_s)
            if self._drops_channel(e, gfs[0], np.random.default_rng(lay_seed), 100) is None:
                continue                            # three drones do not fit at the entrance
            pool.append(e)
        if not pool:
            raise RuntimeError("no valid layouts")
        return pool

    def _drops_channel(self, e, g0=None, rng=None, tries=500):
        lay, cf = e["lay"], e["cf"]
        g0 = self.gfs[0] if g0 is None else g0
        rng = self.rng if rng is None else rng
        for _ in range(tries):
            rear = np.array([rng.uniform(lay.spawn_lo[d], lay.spawn_hi[d]) for d in range(3)])
            out = [rear]
            for s in e["drop_s"]:
                c = self._centre(cf, self._at(e["path"], e["arc"], s + rng.uniform(-0.1, 0.1)),
                                 rng.uniform(0.6, 1.0))
                if c is None:
                    break
                out.append(c)
            if len(out) < 3:
                continue
            if any(g0.occ[g0.index(q)] for q in out):
                continue
            if any(np.linalg.norm(out[a] - out[b]) < self.MIN_SEP
                   for a in range(3) for b in range(a + 1, 3)):
                continue
            return out[::-1]                         # drone 0 = lead, 1 = middle, 2 = rear
        if tries < 500:
            return None
        raise RuntimeError("could not place the drones")

    def _set_goal(self, k, j, pos):
        a = self.agents[k]
        a.goal = j
        if j is not None:
            a.gf, a.target = self.gfs[j], self.targets[j]
            a._prev_d = a.gf.distance(pos)
            a._sub_key = None

    def _assign_channel(self):
        """One survivor per drone, file kept in order (see the module docstring)."""
        flying = [k for k in range(self.N_DRONES) if self.active[k]]
        for k in flying:
            if self.agents[k].rescues >= 1:
                self.agents[k].goal = None          # stays with its survivor: lands
        free = [k for k in flying if self.agents[k].rescues == 0]
        left = [j for j in range(self.N_TARGETS) if self.remaining[j]]
        g_far = self.gfs[0]
        pos = {k: self.agents[k]._state()[0] for k in free}
        order = sorted(free, key=lambda k: g_far.distance(pos[k]))                 # lead first
        tgs = sorted(left, key=lambda j: -g_far.distance(self.targets[j]))         # nearest first
        for i, k in enumerate(order):
            j = tgs[i] if i < len(tgs) else None
            if self.agents[k].goal != j:
                self._set_goal(k, j, pos[k])

    def _land_idle(self, done, info, obs):
        landed = False
        for k, a in enumerate(self.agents):
            if self.active[k] and a.goal is None:
                self.active[k] = False
                self.outcome[k] = "done"
                p.removeBody(a._drone, physicsClientId=self.client)
                a._drone = None
                landed = True
        if landed:
            self._ids = [ag._drone for ag in self.agents if ag._drone is not None]
            n_left = sum(self.remaining)
            done = n_left == 0 or not any(self.active) or self.steps >= self.MAX_STEPS
            out = info["outcome"]
            if done and n_left and not any(self.active) and self.steps < self.MAX_STEPS:
                out = "stranded" if any(o == "done" for o in self.outcome) else "all_crashed"
            info = dict(info, active=list(self.active), outcome=out if done else None)
            obs = [self.observe(k) for k in range(self.N_DRONES)]
        return done, info, obs
