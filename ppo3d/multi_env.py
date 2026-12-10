"""
Three drones, three targets, one field: all three courses side by side.

    region 0: aperture_field     x in [-12.4, -4.4]   (centre -8.4)
    region 1: scattered_debris   x in [ -4.0,  4.0]   (centre  0.0)
    region 2: narrow_channel     x in [  4.4, 12.4]   (centre +8.4)
    y in [-4, 4] everywhere, walls 4 m high, no ceiling.

Each region is the single-drone course from scenes.build (difficulty 1.0) with its
own arena shell taken out and shifted along x by 8.4 m (one course width plus one
wall), so inside a region the geometry is exactly what that course's policy
trained on. The walls between regions:

  aperture | scattered : solid from the floor to z 2.4 (just above the slab), open
      above. Without it the chamber under the slab would be open from the side and
      the slab would no longer have to be passed through a hole.
  scattered | channel  : full height, with one doorway at the tunnel mouth (the
      original spawn end), floor to 1.6 m (the roof). The far end stays sealed.

The task:
  - one target per region, sampled as in that course;
  - 3 drones, each dropped in a random region at that course's spawn box, at least
    1 m apart;
  - ANY drone may rescue ANY remaining target by getting within GOAL_RADIUS of it;
  - every drone heads for the remaining target nearest to it by path distance
    (geodesic), re-chosen at reset and whenever a target is rescued;
  - the episode ends when all three are rescued, every drone has crashed, or at
    MAX_STEPS. A crashed drone is removed from the field; the others go on.

Sensing is each drone's own, as in the single-drone env: its rays hit the other
drones (they are physical bodies), and nothing else about them is observed. No
communication. Privileged inputs are the same as before: the geodesic distance
to the drone's own current target and (sensor v3) the path direction.

Observations are built per drone for a given sensor version and region
(`observe`), so a region's specialist sees what it trained on: position relative
to that region's centre, and a memory map of that region (one map per drone per
region, built only from that drone's rays). A target outside the region lands on
the map's edge cell in its direction.

This is a new module: drone_env.RescueDroneEnv is unchanged. It reuses that
class's airframe constants, controller, rays and safety filter through a thin
per-drone subclass (_Agent) that never opens its own PyBullet client.
"""
import math

import numpy as np
import pybullet as p
import pybullet_data
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

import scenes
from drone_env import (RescueDroneEnv, GRAVITY, MAP_N, MAP_CELL, MAP_CH, RAY_DIRS_V2,
                       RAY_MAX_V2, _fib_sphere)
from geodesic import GeodesicField

COURSES = ("aperture_field", "scattered_debris", "narrow_channel")
PITCH = 2 * scenes.ARENA_XY + 2 * scenes.WALL_T          # 8.4 m between region centres
OFFSETS = np.array([-PITCH, 0.0, PITCH])
HALF_X = PITCH + scenes.ARENA_XY                          # 12.4: inner face of the end walls
APERTURE_WALL_TOP = 2.4
DOOR_TOP = 1.6
DOOR_HALF = 0.75
IDENT = scenes.IDENT


def region_of(x):
    return 0 if x < -PITCH / 2 else (2 if x > PITCH / 2 else 1)


# --------------------------------------------------------------------------- geometry
def _shift(boxes, dx):
    return [((c[0] + dx, c[1], c[2]), h, q) for c, h, q in boxes]


def _channel_mouth_y(lay):
    """Centre line of the tunnel where it meets the region's -x wall. The first two
    wall pairs (t = -3.8 and -3.46) give the centre and slope; extrapolate to -4.2."""
    shell = len(scenes._arena_shell())
    w = lay.boxes[shell:shell + 12]          # t=-3.8: side +1 (k 0..2), side -1 (k 0..2); then t=-3.46
    c0 = 0.5 * (w[0][0][1] + w[3][0][1])
    c1 = 0.5 * (w[6][0][1] + w[9][0][1])
    x0 = 0.5 * (w[0][0][0] + w[3][0][0])
    x1 = 0.5 * (w[6][0][0] + w[9][0][0])
    return c0 + (c1 - c0) / (x1 - x0) * (-scenes.ARENA_XY - scenes.WALL_T - x0)


def build_field(course_seeds):
    """Boxes of the combined field plus each region's Layout (in local coordinates),
    from one scenes.build seed per course. Deterministic."""
    t, b, h = scenes.WALL_T, scenes.ARENA_XY, scenes.ARENA_Z
    shell = scenes._arena_shell() + scenes._arena_shell(ceiling=True)
    lays, boxes = [], []
    for r, name in enumerate(COURSES):
        lay = scenes.build(name, int(course_seeds[r]), 1.0)
        lays.append(lay)
        boxes += _shift([bx for bx in lay.boxes if bx not in shell], OFFSETS[r])

    big_x, big_y = HALF_X + 2 * t, b + 2 * t
    boxes += [
        ((0, 0, -t), (big_x, big_y, t), IDENT),                          # floor
        ((+HALF_X + t, 0, h / 2), (t, big_y, h / 2), IDENT),
        ((-HALF_X - t, 0, h / 2), (t, big_y, h / 2), IDENT),
        ((0, +b + t, h / 2), (big_x, t, h / 2), IDENT),
        ((0, -b - t, h / 2), (big_x, t, h / 2), IDENT),
        # aperture | scattered: solid below APERTURE_WALL_TOP
        ((-PITCH / 2, 0, APERTURE_WALL_TOP / 2), (t, big_y, APERTURE_WALL_TOP / 2), IDENT),
    ]
    # scattered | channel: full height, doorway at the tunnel mouth
    xw = PITCH / 2
    y0 = _channel_mouth_y(lays[2]) - DOOR_HALF
    y1 = y0 + 2 * DOOR_HALF
    lo_y, hi_y = -big_y, big_y
    boxes += [
        ((xw, 0.5 * (lo_y + y0), h / 2), (t, 0.5 * (y0 - lo_y), h / 2), IDENT),
        ((xw, 0.5 * (y1 + hi_y), h / 2), (t, 0.5 * (hi_y - y1), h / 2), IDENT),
        ((xw, 0.5 * (y0 + y1), 0.5 * (DOOR_TOP + h)), (t, DOOR_HALF, 0.5 * (h - DOOR_TOP)), IDENT),
    ]
    return boxes, lays


class MultiField:
    """Occupancy of the combined field and one geodesic field per target.

    Same grid rules as GeodesicField (26-neighbour, inflated by the drone radius,
    trilinear lookup), but the fills come from scipy's Dijkstra: the field is
    ~3x the size of one course and pure-Python Dijkstra per target was too slow."""

    def __init__(self, boxes, cell, radius):
        lo = (-HALF_X - 0.5, -scenes.ARENA_XY - 0.5, 0.0)
        hi = (HALF_X + 0.5, scenes.ARENA_XY + 0.5, scenes.ARENA_Z)
        self.base = GeodesicField(lo, hi, cell, boxes, drone_radius=radius)
        self.occ = self.base.occ
        self.shape = self.base.shape
        self._graph = None

    def _build_graph(self):
        occ, shape, cell = self.occ, self.shape, self.base.cell
        idx = np.arange(occ.size).reshape(shape)
        rows, cols, w = [], [], []
        offs = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                if (i, j, k) > (0, 0, 0)]
        for o in offs:
            src = tuple(slice(max(0, -d), s - max(0, d)) for d, s in zip(o, shape))
            dst = tuple(slice(max(0, d), s - max(0, -d)) for d, s in zip(o, shape))
            ok = ~occ[src] & ~occ[dst]
            rows.append(idx[src][ok])
            cols.append(idx[dst][ok])
            w.append(np.full(int(ok.sum()), cell * math.sqrt(sum(x * x for x in o))))
        rows, cols, w = map(np.concatenate, (rows, cols, w))
        self._graph = coo_matrix((w, (rows, cols)), shape=(occ.size, occ.size)).tocsr()

    def fields(self, targets):
        """One GeodesicField-like object per target (shares occupancy)."""
        if self._graph is None:
            self._build_graph()
        srcs = [np.ravel_multi_index(self.base._nearest_free(self.base.index(t)), self.shape)
                for t in targets]
        D = dijkstra(self._graph, directed=False, indices=srcs)
        out = []
        for d in D:
            gf = GeodesicField.__new__(GeodesicField)
            gf.lo, gf.cell, gf.shape, gf.occ = self.base.lo, self.base.cell, self.shape, self.occ
            # float32: 3 fields per layout, 16 layouts per worker, 16 workers
            gf.field = d.reshape(self.shape).astype(np.float32)
            finite = d[np.isfinite(d)]
            gf._lookup = np.where(np.isinf(gf.field), finite.max() * 1.5 if finite.size else 1e3,
                                  gf.field).astype(np.float32)
            out.append(gf)
        return out


# --------------------------------------------------------------------------- one drone
class _Agent(RescueDroneEnv):
    """One drone inside MultiDroneEnv's simulation: borrows RescueDroneEnv's
    airframe constants, controller (_apply_vel), rays, safety filter and path
    direction, but has no client, pool or episode of its own."""

    def __init__(self, client, shield_k, shield_dmin):
        self.client = client
        self.sensor = "v3"
        self._v2 = True
        self.ray_dirs, self.ray_max = RAY_DIRS_V2, RAY_MAX_V2
        self.action_mode = "vel"
        self.hover = self.MASS * GRAVITY / 4.0
        self.max_total_thrust = 4 * self.hover * 2.2
        self.shield_k, self.shield_dmin = float(shield_k), float(shield_dmin)
        self._shield_dirs = _fib_sphere(64)
        self._shield_dv = 0.0
        self._drone = None
        self.gf = None
        self.target = None


# --------------------------------------------------------------------------- the env
class MultiDroneEnv:
    N_DRONES = 3
    MAX_STEPS = 2400            # 50 s; one course alone allows 800 (1200 in the channel)
    MIN_SEP = 1.0               # spawn spacing between drones
    _half_x = HALF_X            # out-of-bounds line in x (a single course overrides it)

    def __init__(self, pool_size=8, seed=0, cell=0.18, shield=(0.0, 6.0, 0.0),
                 shield_dmin=0.25, gui=False, subgoals=False):
        """shield: safety-filter gain per region (0 = off). The default matches the
        final single-course controllers: filter on in scattered debris only.

        subgoals: a drone whose target is in ANOTHER region is shown, instead of
        that target, the point where its shortest path leaves the region it is in
        (the tunnel door, the crossing over the wall, the top of a hole). The
        policy then sees a target inside its own region, as in its course.
        Reward and termination still use the real target."""
        self.cell = cell
        self.subgoals = subgoals
        self.rng = np.random.default_rng(seed)
        self.shield = tuple(float(k) for k in shield)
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
        """n combined fields. Each course is redrawn (its own seed counter) until its
        target passes the single-course rule: free cell with room to hover. The
        channel target sits at the tunnel's dead end and passes ~1 draw in 10 (as in
        the single-course env, where 2-6 of 16 channel layouts are valid). Then every
        target must be reachable from every region's spawn box, else all three are
        redrawn."""
        pool = []
        R = RescueDroneEnv.RADIUS
        for i in range(n):
            lay_seed = seed * 10_000 + i
            att = [0, 0, 0]
            for _ in range(120):
                cs = [(lay_seed * 3 + r) * 1000 + att[r] for r in range(3)]
                boxes, lays = build_field(cs)
                mf = MultiField(boxes, self.cell, R)
                targets = []
                for r, lay in enumerate(lays):
                    rng = np.random.default_rng([cs[r], 0xC0FFEE])
                    for _ in range(80):
                        tl = np.array([rng.uniform(lay.target_lo[d], lay.target_hi[d])
                                       for d in range(3)])
                        tg = tl + [OFFSETS[r], 0, 0]
                        ti = mf.base.index(tg)
                        if mf.occ[ti]:
                            continue
                        sl = tuple(slice(max(0, ti[d] - 1), ti[d] + 2) for d in range(3))
                        if mf.occ[sl].any():
                            continue
                        targets.append(tg)
                        break
                    else:
                        att[r] += 1
                if len(targets) < 3:
                    continue
                gfs = mf.fields(targets)
                rng = np.random.default_rng([lay_seed, 0xC0FFEE])
                ok = True
                for r, lay in enumerate(lays):
                    probes = [np.array([rng.uniform(lay.spawn_lo[d], lay.spawn_hi[d])
                                        for d in range(3)]) + [OFFSETS[r], 0, 0]
                              for _ in range(40)]
                    free = [q for q in probes if not mf.occ[mf.base.index(q)]]
                    good = sum(all(np.isfinite(g.field[g.index(q)]) for g in gfs) for q in free)
                    if len(free) < 3 or good < 0.8 * len(free):
                        ok = False
                        break
                if ok:
                    pool.append(dict(boxes=boxes, lays=lays, targets=np.array(targets),
                                     gfs=gfs, course_seeds=cs))
                    break
                att = [x + 1 for x in att]
        if not pool:
            raise RuntimeError("no valid combined layouts")
        return pool

    def _spawn_bodies(self, boxes):
        class _L:
            pass
        lay = _L()
        lay.boxes = boxes
        RescueDroneEnv._spawn_layout(self, lay)

    # ----------------------------------------------------------------- reset
    def reset(self, idx=None):
        i = self.rng.integers(len(self._pool)) if idx is None else idx % len(self._pool)
        e = self._pool[i]
        self.layout_idx = int(i)
        self.targets, self.gfs, self.lays = e["targets"], e["gfs"], e["lays"]
        self._spawn_bodies(e["boxes"])
        self.remaining = [True] * 3
        self.rescued_by = [None] * 3
        self.rescued_at = [None] * 3

        spawns, regions = [], []
        for _ in range(1000):
            if len(spawns) == self.N_DRONES:
                break
            r = int(self.rng.integers(3))
            lay = self.lays[r]
            tl = self.targets[r] - [OFFSETS[r], 0, 0]
            q = lay.sample_spawn(self.rng, tl) + [OFFSETS[r], 0, 0]
            gi = self.gfs[0].index(q)
            if self.gfs[0].occ[gi] or not all(np.isfinite(g.field[gi]) for g in self.gfs):
                continue
            if any(np.linalg.norm(q - s) < self.MIN_SEP for s in spawns):
                continue
            spawns.append(q)
            regions.append(r)
        if len(spawns) < self.N_DRONES:
            raise RuntimeError("could not place the drones")
        self.spawn_regions = regions

        for a in self.agents:
            if a._drone is not None:
                p.removeBody(a._drone, physicsClientId=self.client)
                a._drone = None
        self.active = [True] * self.N_DRONES
        self.outcome = [None] * self.N_DRONES          # None | "crash"
        self.hits = [0] * self.N_DRONES
        self.drone_hits = [0] * self.N_DRONES
        self.steps = 0
        self.crash_info = [None] * self.N_DRONES
        for k, (a, q) in enumerate(zip(self.agents, spawns)):
            a._spawn_drone(q)
            a._shield_dv = 0.0
            a.maps = [self._new_map() for _ in range(3)]
            a.rescues = 0
        self._ids = [a._drone for a in self.agents]
        self._assign()
        for k, a in enumerate(self.agents):
            pos, _, _, R = a._state()
            a._rays_now = a._rays(pos, R)
            self._update_maps(a, pos)
        return [self.observe(k) for k in range(self.N_DRONES)]

    # ----------------------------------------------------------------- targets
    def _assign(self):
        """Each active drone takes the remaining target nearest to it by path length."""
        left = [j for j in range(3) if self.remaining[j]]
        for k, a in enumerate(self.agents):
            if not self.active[k] or not left:
                continue
            pos = a._state()[0]
            j = min(left, key=lambda j: self.gfs[j].distance(pos))
            a.goal = j
            a.gf, a.target = self.gfs[j], self.targets[j]
            a._prev_d = a.gf.distance(pos)

    # ----------------------------------------------------------------- maps
    @staticmethod
    def _new_map():
        return dict(seen=np.zeros((MAP_N, MAP_N), bool), low=np.full((MAP_N, MAP_N), np.inf),
                    high=np.full((MAP_N, MAP_N), -np.inf), visit=np.zeros((MAP_N, MAP_N), bool))

    @staticmethod
    def _cell(xy):
        return np.clip(((np.asarray(xy) + scenes.ARENA_XY) / MAP_CELL).astype(int), 0, MAP_N - 1)

    def _update_maps(self, a, pos):
        """Fold the drone's latest rays into its map of every region they reach.
        Returns the number of newly seen cells (all regions)."""
        new = 0
        for r in range(3):
            m = a.maps[r]
            before = int(m["seen"].sum())
            off = np.array([OFFSETS[r], 0.0, 0.0])
            fp = a._free_pts - off
            fp = fp[(np.abs(fp[:, 0]) < scenes.ARENA_XY) & (np.abs(fp[:, 1]) < scenes.ARENA_XY)]
            if len(fp):
                c = self._cell(fp[:, :2])
                m["seen"][c[:, 0], c[:, 1]] = True
                np.minimum.at(m["low"], (c[:, 0], c[:, 1]), fp[:, 2])
            hp = a._hit_pts - off
            hp = hp[(np.abs(hp[:, 0]) < scenes.ARENA_XY) & (np.abs(hp[:, 1]) < scenes.ARENA_XY)]
            if len(hp):
                c = self._cell(hp[:, :2])
                m["seen"][c[:, 0], c[:, 1]] = True
                np.maximum.at(m["high"], (c[:, 0], c[:, 1]), hp[:, 2])
            new += int(m["seen"].sum()) - before
        r = region_of(pos[0])
        dc = self._cell(pos[:2] - [OFFSETS[r], 0])
        a.maps[r]["visit"][dc[0], dc[1]] = True
        return new

    def _map_obs(self, a, pos, r, goal_pt=None):
        m, z = a.maps[r], scenes.ARENA_Z
        drone = np.zeros((MAP_N, MAP_N), np.float32)
        dc = self._cell(pos[:2] - [OFFSETS[r], 0])
        drone[dc[0], dc[1]] = 1.0
        tgt = np.zeros((MAP_N, MAP_N), np.float32)
        tc = self._cell((a.target if goal_pt is None else goal_pt)[:2] - [OFFSETS[r], 0])
        tgt[tc[0], tc[1]] = 1.0
        return np.stack([
            m["seen"].astype(np.float32),
            np.where(np.isfinite(m["low"]), m["low"] / z, 1.0),
            np.where(np.isfinite(m["high"]), m["high"] / z, 0.0),
            m["visit"].astype(np.float32),
            drone, tgt]).astype(np.float32).ravel()

    # ----------------------------------------------------------------- subgoals
    _NB = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
           if (i, j, k) != (0, 0, 0)]
    SUB_EVERY = 6               # re-plan the shown point every 0.125 s

    CARROT = 1.5                # m of path ahead shown in "carrot" mode

    def _exit_point(self, gf, pos, ahead=None):
        """Follow steepest descent of the target's geodesic field over grid cells
        from pos; return the centre of the first cell outside pos's region, or
        (ahead=L) the path point L metres on, whichever comes first."""
        r0 = region_of(pos[0])
        c = gf.index(pos)
        f0 = gf.distance(pos)
        f, occ, shp = gf.field, gf.occ, gf.shape
        for _ in range(800):
            best, bv = None, f[c]
            for d in self._NB:
                n = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
                if 0 <= n[0] < shp[0] and 0 <= n[1] < shp[1] and 0 <= n[2] < shp[2] \
                        and not occ[n] and f[n] < bv:
                    best, bv = n, f[n]
            if best is None:
                return None
            c = best
            q = gf.lo + (np.array(c) + 0.5) * gf.cell
            if region_of(q[0]) != r0:
                return q
            if ahead is not None and f0 - bv >= ahead:
                return q
        return None

    def _goal_point(self, k, pos):
        """(point shown as the target, geodesic distance to it) for drone k."""
        a = self.agents[k]
        if not self.subgoals or region_of(a.target[0]) == region_of(pos[0]):
            return a.target, a._prev_d
        key = (a.goal, region_of(pos[0]), self.steps // self.SUB_EVERY)
        if getattr(a, "_sub_key", None) != key:
            a._sub_key = key
            a._sub = self._exit_point(a.gf, pos,
                                      ahead=self.CARROT if self.subgoals == "carrot" else None)
        if a._sub is None:
            return a.target, a._prev_d
        # the exit point lies on the shortest path, so the distance to it is the
        # distance to the target minus what remains after it
        return a._sub, max(a._prev_d - a.gf.distance(a._sub), 0.0)

    # ----------------------------------------------------------------- observation
    def region(self, k):
        return region_of(self.agents[k]._state()[0][0])

    def observe(self, k, sensor="v3", region=None):
        """Drone k's observation in the layout a single-course policy expects, with
        position and map relative to `region` (default: the region it is in)."""
        a = self.agents[k]
        dim = 128 + MAP_CH * MAP_N * MAP_N if sensor == "v3" else 125 + MAP_CH * MAP_N * MAP_N
        if not self.active[k] or a.target is None:
            return np.zeros(dim, np.float32)
        pos, vel, omg, R = a._state()
        r = region_of(pos[0]) if region is None else region
        tgt, dgeo = self._goal_point(k, pos)
        to_goal = tgt - pos
        dist = np.linalg.norm(to_goal)
        yaw = math.atan2(R[1, 0], R[0, 0])
        local = pos - [OFFSETS[r], 0, 0]
        parts = [a._rays_now, (R.T @ to_goal) / max(dist, 1e-6), [min(dist / 8.0, 1.5)],
                 (R.T @ vel) / a.MAX_SPEED, R[2, :], np.asarray(omg) / 8.0, [dgeo / 16.0],
                 [math.cos(yaw), math.sin(yaw)],
                 local / np.array([scenes.ARENA_XY, scenes.ARENA_XY, scenes.ARENA_Z])]
        if sensor == "v3":
            parts.append(a._path_dir(pos, R))
        parts.append(self._map_obs(a, pos, r, tgt))
        return np.concatenate(parts).astype(np.float32)

    # ----------------------------------------------------------------- step
    def step(self, actions):
        """actions: (N_DRONES, 3) velocity commands in [-1, 1]; rows of crashed
        drones are ignored. Returns (obs list, reward array, done, info)."""
        acts = {}
        for k, a in enumerate(self.agents):
            if not self.active[k]:
                continue
            u = np.asarray(actions[k], dtype=np.float64).reshape(-1)
            pos, _, _, R = a._state()
            ks = self.shield[region_of(pos[0])]
            if ks > 0:
                a.shield_k = ks
                u = a._shield(u, pos, R)
            acts[k] = u
        spin = np.array([1.0, -1.0, 1.0, -1.0])
        rotors = self.agents[0]._rotors
        for _ in range(RescueDroneEnv.SUBSTEPS):
            for k, u in acts.items():
                a = self.agents[k]
                pos, vel, omg, R = a._state()
                t = a._apply_vel(u, pos, vel, omg, R)
                for j in range(4):
                    p.applyExternalForce(a._drone, -1, forceObj=[0.0, 0.0, float(t[j])],
                                         posObj=rotors[j].tolist(), flags=p.LINK_FRAME,
                                         physicsClientId=self.client)
                yaw_t = float(a.YAW_DRAG * (spin @ t))
                p.applyExternalTorque(a._drone, -1,
                                      torqueObj=(R @ np.array([0.0, 0.0, yaw_t])).tolist(),
                                      flags=p.WORLD_FRAME, physicsClientId=self.client)
            p.stepSimulation(physicsClientId=self.client)
        self.steps += 1

        rew = np.zeros(self.N_DRONES)
        rescued_now = []
        for k in list(acts):
            a = self.agents[k]
            pos, vel, omg, R = a._state()
            contacts = p.getContactPoints(bodyA=a._drone, physicsClientId=self.client)
            touching = len(contacts) > 0
            self.hits[k] += int(touching)
            self.drone_hits[k] += int(any(c[2] in self._ids for c in contacts))
            tilted = R[2, 2] < math.cos(a.MAX_TILT)
            oob = (abs(pos[0]) > self._half_x + 0.5 or abs(pos[1]) > scenes.ARENA_XY + 0.5
                   or pos[2] < 0.05 or pos[2] > scenes.ARENA_Z + 0.5)
            crashed = self.hits[k] >= a.HIT_BUDGET or tilted or oob

            d = a.gf.distance(pos)
            a._rays_now = a._rays(pos, R)
            near = float(a._rays_now.min()) * a.ray_max
            r = (a.LAM_PROGRESS * (a._prev_d - d) - a.LAM_TIME
                 - a.LAM_PROX * max(0.0, 1.0 - near / a.D_SAFE))
            r += a.LAM_EXPLORE * self._update_maps(a, pos)
            if touching:
                r -= a.LAM_COLLIDE / a.HIT_BUDGET
            a._prev_d = d

            for j in range(3):
                if self.remaining[j] and j not in rescued_now and \
                        np.linalg.norm(self.targets[j] - pos) < a.GOAL_RADIUS:
                    rescued_now.append(j)
                    self.rescued_by[j], self.rescued_at[j] = k, self.steps
                    a.rescues += 1
                    r += a.LAM_GOAL
            if crashed:
                r -= a.LAM_COLLIDE
                self.active[k] = False
                self.outcome[k] = "crash"
                self.crash_info[k] = dict(
                    step=self.steps, x=round(float(pos[0]), 2), y=round(float(pos[1]), 2),
                    z=round(float(pos[2]), 2), region=region_of(pos[0]), goal=a.goal,
                    cause="tilt" if tilted else "oob" if oob else "contact",
                    by_drone=any(c[2] in self._ids for c in contacts),
                    vz=round(float(vel[2]), 2))
                p.removeBody(a._drone, physicsClientId=self.client)
                a._drone = None
                self._ids = [ag._drone for ag in self.agents if ag._drone is not None]
            rew[k] = r

        for j in rescued_now:
            self.remaining[j] = False
        if rescued_now:
            self._assign()

        n_left = sum(self.remaining)
        done = n_left == 0 or not any(self.active) or self.steps >= self.MAX_STEPS
        info = dict(rescued=3 - n_left, rescued_now=rescued_now, active=list(self.active),
                    outcome=("success" if n_left == 0 else
                             "all_crashed" if not any(self.active) else
                             "timeout" if self.steps >= self.MAX_STEPS else None))
        return [self.observe(k) for k in range(self.N_DRONES)], rew, done, info

    def close(self):
        try:
            p.disconnect(physicsClientId=self.client)
        except Exception:
            pass
