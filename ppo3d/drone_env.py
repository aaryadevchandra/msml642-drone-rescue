"""
3D rescue-drone environment in PyBullet.

The quadrotor is a direct 3D generalisation of the project's earlier 2D REINFORCE drone:
same mass and arm length, same "thrust relative to hover" action convention, same
tilt-based crash test. What changes is that there are now four rotors instead of two,
three rotational degrees of freedom instead of one, and PyBullet handles the rigid-body
integration so collisions with the rubble come for free.

Progress reward uses GEODESIC distance (distance through free space), not straight-line.
With straight-line shaping the drone is paid to press itself against the rubble directly
above the target and every escape move scores as going backwards.

Action spaces
    "vel"  3 numbers -> desired velocity, a cascaded controller turns it into rotor thrusts
    "rpm"  4 numbers -> thrust_i = hover * (1 + gain * a_i), no controller underneath

"vel" is the default: the research question is navigation, and "rpm" spends most of the
training budget learning to fly. "rpm" is kept because it is the honest 3D version of
the 2D policy and makes a good ablation.
"""
import math
import numpy as np
import pybullet as p
import pybullet_data

from geodesic import GeodesicField
import scenes

GRAVITY = 9.81


# --------------------------------------------------------------------------- rays
def _ray_dirs(n_az=8, elevations=(-40.0, 0.0, 40.0)):
    d = []
    for el in elevations:
        e = math.radians(el)
        for k in range(n_az):
            a = 2 * math.pi * k / n_az
            d.append([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    d += [[0, 0, 1], [0, 0, -1]]
    return np.array(d, dtype=np.float64)


RAY_DIRS = _ray_dirs()
N_RAYS = len(RAY_DIRS)          # 26
RAY_MAX = 3.5


def _ray_dirs_v2():
    """Sensor set "v2": a downward-looking scanner plus the old horizon/up rays.

    The v1 rays could not see an opening more than ~2 m away. Their only
    slab-facing rays point 40 degrees down, which from 0.6-1.4 m above the slab
    land 0.8-1.7 m out -- making them longer changes nothing. Shallow downward
    rays are what reach across the slab: from 1 m up, -8 degrees lands ~7 m out.
    16 azimuths keep the gap between neighbouring rays under a hole's diameter
    (1.56 m) out to ~3.5 m; further out the map fills the gaps as the drone moves.
    """
    d = []
    for el, n_az in ((-8, 16), (-16, 16), (-28, 16), (-45, 16), (-65, 16),
                     (0, 16), (40, 8)):
        e = math.radians(el)
        for k in range(n_az):
            a = 2 * math.pi * k / n_az
            d.append([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    d += [[0, 0, 1], [0, 0, -1]]
    return np.array(d, dtype=np.float64)


RAY_DIRS_V2 = _ray_dirs_v2()     # 106


def _fib_sphere(n):
    """n roughly uniform unit directions (Fibonacci sphere), for the safety filter."""
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    r = np.sqrt(1.0 - z * z)
    a = math.pi * (3.0 - math.sqrt(5.0)) * k
    return np.stack([r * np.cos(a), r * np.sin(a), z], axis=1)
RAY_MAX_V2 = 8.0

# Memory map (sensor "v2"): a top-down grid over the arena, built ONLY from the
# drone's own ray hits -- no layout knowledge, no geodesic field. Channels:
MAP_N = 16                      # 16 x 16 cells of 0.5 m over [-4, 4]^2
MAP_CELL = 2 * scenes.ARENA_XY / MAP_N
MAP_CH = 6                      # seen, lowest free z, highest hit z, visited, drone, target


class RescueDroneEnv:
    # ---- airframe (matches the 2D sim) ----
    MASS = 0.5
    ARM = 0.15
    BODY = 0.11                 # collision box half-extent in x,y
    # Inflation must exceed the collision body's half-DIAGONAL (0.11*sqrt2 = 0.156),
    # or the geodesic field routes through gaps the drone's corners clip.
    RADIUS = 0.28
    MAX_TILT = math.radians(80)
    YAW_DRAG = 0.012            # rotor reaction-torque coefficient

    # ---- control ----
    PHYS_HZ = 240
    CTRL_HZ = 48
    SUBSTEPS = PHYS_HZ // CTRL_HZ
    MAX_SPEED = 1.8             # m/s commanded in "vel" mode
    ACT_GAIN = 0.35             # "rpm" mode: thrust_i = hover * (1 + ACT_GAIN * a_i)
    KP_V, KP_R, KD_R, KD_YAW = 4.5, 0.40, 0.10, 0.02
    MAX_ACC = 6.0               # caps the commanded tilt (~31 degrees)

    # ---- task ----
    GOAL_RADIUS = 0.35
    MAX_STEPS = 800

    # ---- reward weights ----
    LAM_PROGRESS = 10.0
    LAM_GOAL = 50.0
    LAM_MILESTONE = 10.0        # one-time, for getting through an entry hole
    LAM_COLLIDE = 25.0
    LAM_PROX = 0.25             # dense penalty for flying close to rubble
    D_SAFE = 0.35               # metres at which the proximity penalty starts
    HIT_BUDGET = 5              # contact-steps tolerated before the episode ends
    LAM_TIME = 0.03
    LAM_EXPLORE = 0.03          # v2 only: per map cell seen for the first time
    # Progress is (d_prev - d_now), NOT (d_prev - gamma*d_now). The discounted form
    # is the textbook potential-based one, but with Phi = -d it pays a stationary
    # drone (1-gamma)*d every step just for existing far from the goal -- measured
    # at +0.76/step while hovering. Both forms telescope, so neither can be farmed
    # by looping; only this one is zero for standing still.

    def __init__(self, scene="aperture_field", action_mode="vel", difficulty=1.0,
                 pool_size=24, seed=0, gui=False, cell=0.18, sensor="v1", aux_frac=0.0,
                 lam_prox=None, d_safe=None, aux_wall=0.0, shield_k=0.0, shield_dmin=0.25):
        """sensor: "v1" = the original 26 rays out to 3.5 m (40 inputs; every
        checkpoint before the map run). "v2" = 106 rays out to 8 m, heading and
        position, and the memory map (see MAP_*). "v3" = v2 plus the direction of
        the shortest collision-free path (3 inputs, body frame): v2 already gets
        that path's LENGTH; v3 also tells the policy which way it goes.

        lam_prox / d_safe override the near-rubble penalty (LAM_PROX, D_SAFE) for
        training. aux_wall: share of scattered_debris practice starts placed low
        beside the side of a tall block (see _aux_spawn_wall). All three change
        training only: outcomes, and so evaluation, do not depend on them.

        shield_k > 0 turns on the velocity safety filter (see _shield): it is part
        of the controller, so it changes outcomes and must be on in evaluation too."""
        if sensor not in ("v1", "v2", "v3"):
            raise ValueError(f"unknown sensor {sensor!r}")
        self.sensor = sensor
        self._v2 = sensor in ("v2", "v3")      # long rays + memory map
        self.aux_frac = aux_frac
        self.aux_wall = aux_wall
        self.shield_k = float(shield_k)
        self.shield_dmin = float(shield_dmin)
        self._shield_dirs = _fib_sphere(64)
        if lam_prox is not None:
            self.LAM_PROX = float(lam_prox)
        if d_safe is not None:
            self.D_SAFE = float(d_safe)
        self._aux = False
        self.ray_dirs = RAY_DIRS if sensor == "v1" else RAY_DIRS_V2
        self.ray_max = RAY_MAX if sensor == "v1" else RAY_MAX_V2
        self.scene_name = scene
        # The winding channel is ~41 cells (detour x5.75) at full difficulty; the
        # reference controller needs 870-914 steps, so 800 made it infeasible.
        if scene == "narrow_channel":
            self.MAX_STEPS = 1200
        self.action_mode = action_mode
        self.difficulty = difficulty
        self.cell = cell
        self.rng = np.random.default_rng(seed)
        self.hover = self.MASS * GRAVITY / 4.0
        self.max_total_thrust = 4 * self.hover * 2.2

        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -GRAVITY, physicsClientId=self.client)
        p.setTimeStep(1.0 / self.PHYS_HZ, physicsClientId=self.client)
        p.setPhysicsEngineParameter(numSubSteps=1, physicsClientId=self.client)
        # Loaded ONCE. It used to be loaded in every _spawn_layout and never
        # removed, so each episode added another ground plane: 775 bodies after 500
        # resets, and the v2 run slowed from 2,571 to 431 steps/s. Outcomes were
        # unaffected (contact is a yes/no test, and z < 0.05 is out of bounds).
        p.loadURDF("plane.urdf", physicsClientId=self.client)

        n_rays = len(self.ray_dirs)
        if sensor == "v1":
            self.vec_dim = n_rays + 14
            self.map_shape = None
            self.obs_dim = self.vec_dim
        else:
            self.vec_dim = n_rays + 14 + 5          # + heading (cos, sin) + position
            if sensor == "v3":
                self.vec_dim += 3                   # + path direction, body frame
            self.map_shape = (MAP_CH, MAP_N, MAP_N)
            self.obs_dim = self.vec_dim + MAP_CH * MAP_N * MAP_N
        self.act_dim = 3 if action_mode == "vel" else 4

        self._pool = self._build_pool(pool_size, seed)
        self._body_ids = []
        self._drone = None
        self._entry = None

    # ----------------------------------------------------------------- layouts
    def _build_pool(self, n, seed):
        """(layout, target, geodesic field) built once; Dijkstra is far too slow per-episode."""
        pool = []
        lo = (-scenes.ARENA_XY - 0.3, -scenes.ARENA_XY - 0.3, 0.0)
        hi = (scenes.ARENA_XY + 0.3, scenes.ARENA_XY + 0.3, scenes.ARENA_Z)
        for i in range(n):
            lay_seed = seed * 10_000 + i
            lay = scenes.build(self.scene_name, lay_seed, self.difficulty)
            # A DIFFERENT stream from the one the layout used. Sharing it makes the
            # first target draw track the first hole draw, so every target lands in
            # a hole and the whole point of the geodesic detour disappears.
            rng = np.random.default_rng([lay_seed, 0xC0FFEE])
            occ_field = GeodesicField(lo, hi, self.cell, lay.boxes, drone_radius=self.RADIUS)
            for _ in range(80):
                tgt = np.array([rng.uniform(lay.target_lo[d], lay.target_hi[d]) for d in range(3)])
                ti = occ_field.index(tgt)
                if occ_field.occ[ti]:
                    continue
                sl = tuple(slice(max(0, ti[d] - 1), ti[d] + 2) for d in range(3))
                if occ_field.occ[sl].any():      # need room to hover at the target
                    continue
                gf = GeodesicField(lo, hi, self.cell, lay.boxes, drone_radius=self.RADIUS)
                gf.build([tgt])
                # the target must be reachable FROM THE SPAWN REGION, not merely
                # from somewhere: if inflation seals the holes the lower half is
                # still 30% of the grid, which a bare reachability fraction accepts.
                # Judge reachability among FREE probes only. Between difficulty
                # 0.35 and 0.55 the spawn box straddles the slab, so 65-85% of it is
                # inside rubble; counting those as failures rejected almost every
                # layout and crashed the promotion to 0.45. Sealed holes still fail
                # here: the free probes above the slab would be unreachable.
                probes = [np.array([rng.uniform(lay.spawn_lo[d], lay.spawn_hi[d])
                                    for d in range(3)]) for _ in range(40)]
                free = [q for q in probes if not gf.occ[gf.index(q)]]
                ok = sum(1 for q in free if np.isfinite(gf.field[gf.index(q)]))
                if len(free) >= 3 and ok >= 0.8 * len(free):
                    pool.append((lay, tgt, gf))
                    break
        if not pool:
            raise RuntimeError(
                f"no valid layouts for {self.scene_name} at difficulty {self.difficulty} "
                f"- openings are probably narrower than the inflation radius")
        return pool

    def set_difficulty(self, d, pool_size=None, seed=0):
        """Curriculum step: rebuild the pool at a new difficulty."""
        self.difficulty = d
        self._pool = self._build_pool(pool_size or len(self._pool), seed)

    # ----------------------------------------------------------------- build world
    def _spawn_layout(self, lay):
        for b in self._body_ids:
            p.removeBody(b, physicsClientId=self.client)
        self._body_ids = []
        # Visual shapes as well as collision ones. Without them PyBullet renders
        # everything flat white, which is fine for training and useless on camera.
        for centre, half, quat in lay.boxes:
            cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(half),
                                        physicsClientId=self.client)
            # The arena shell gets NO visual shape: it still collides, but the
            # offscreen renderer ignores alpha, so a "transparent" wall is a solid
            # grey slab across the camera. Invisible is the only way to see in.
            if max(half) > 2.0:
                vs = -1
            else:
                g = 0.40 + 0.22 * ((hash((round(centre[0], 2), round(centre[1], 2),
                                          round(centre[2], 2))) % 100) / 100.0)
                vs = p.createVisualShape(p.GEOM_BOX, halfExtents=list(half),
                                         rgbaColor=[g, g * 0.96, g * 0.90, 1.0],
                                         physicsClientId=self.client)
            bid = p.createMultiBody(0, cs, vs, basePosition=list(centre),
                                    baseOrientation=list(quat), physicsClientId=self.client)
            self._body_ids.append(bid)

    def _spawn_drone(self, pos):
        if self._drone is not None:
            p.removeBody(self._drone, physicsClientId=self.client)
        cs = p.createCollisionShape(p.GEOM_BOX,
                                    halfExtents=[self.BODY, self.BODY, 0.035],
                                    physicsClientId=self.client)
        vs = p.createVisualShape(p.GEOM_BOX,
                                 halfExtents=[self.BODY, self.BODY, 0.045],
                                 rgbaColor=[0.95, 0.42, 0.10, 1.0],
                                 physicsClientId=self.client)
        self._drone = p.createMultiBody(self.MASS, cs, vs, basePosition=list(pos),
                                        physicsClientId=self.client)
        p.changeDynamics(self._drone, -1, linearDamping=0.08, angularDamping=0.12,
                         physicsClientId=self.client)

    # ----------------------------------------------------------------- state
    def _state(self):
        pos, quat = p.getBasePositionAndOrientation(self._drone, physicsClientId=self.client)
        vel, omg = p.getBaseVelocity(self._drone, physicsClientId=self.client)
        R = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        return np.array(pos), np.array(vel), np.array(omg), R

    def _rays(self, pos, R):
        world = self.ray_dirs @ R.T
        starts = pos + world * (self.RADIUS + 0.02)
        ends = pos + world * self.ray_max
        hits = p.rayTestBatch(starts.tolist(), ends.tolist(), physicsClientId=self.client)
        frac = np.array([h[2] for h in hits], dtype=np.float32)
        if self._v2:
            hit = frac < 1.0
            self._hit_pts = (starts[hit] + frac[hit, None] * (ends[hit] - starts[hit]))
            # Free space each ray travelled through, sampled every <= 0.25 m. A
            # ray that drops through a hole is below slab level INSIDE the hole's
            # cells; its end point is somewhere under the slab, often by a wall,
            # so mapping end points alone put the evidence in the wrong cell.
            t = np.linspace(0.0, 1.0, self._N_SAMP)[None, :, None] * frac[:, None, None]
            self._free_pts = (starts[:, None, :] + t * (ends - starts)[:, None, :]).reshape(-1, 3)
        return frac

    _N_SAMP = 32

    # ----------------------------------------------------------------- memory map
    @staticmethod
    def _cell(xy):
        return np.clip(((np.asarray(xy) + scenes.ARENA_XY) / MAP_CELL).astype(int),
                       0, MAP_N - 1)

    def _reset_map(self):
        self._m_seen = np.zeros((MAP_N, MAP_N), bool)
        self._m_low = np.full((MAP_N, MAP_N), np.inf)
        self._m_high = np.full((MAP_N, MAP_N), -np.inf)
        self._m_visit = np.zeros((MAP_N, MAP_N), bool)
        self._m_target = np.zeros((MAP_N, MAP_N), np.float32)
        tc = self._cell(self.target[:2])
        self._m_target[tc[0], tc[1]] = 1.0

    def _update_map(self, pos):
        """Fold this step's ray hits into the map. Returns how many cells were
        seen for the first time (the exploration bonus counts these)."""
        before = int(self._m_seen.sum())
        fp = self._free_pts
        inside = (np.abs(fp[:, 0]) < scenes.ARENA_XY) & (np.abs(fp[:, 1]) < scenes.ARENA_XY)
        fp = fp[inside]
        c = self._cell(fp[:, :2])
        self._m_seen[c[:, 0], c[:, 1]] = True
        np.minimum.at(self._m_low, (c[:, 0], c[:, 1]), fp[:, 2])     # lowest free point
        pts = self._hit_pts
        if len(pts):
            c = self._cell(pts[:, :2])
            self._m_seen[c[:, 0], c[:, 1]] = True
            np.maximum.at(self._m_high, (c[:, 0], c[:, 1]), pts[:, 2])  # highest surface
        dc = self._cell(pos[:2])
        self._m_visit[dc[0], dc[1]] = True
        return int(self._m_seen.sum()) - before

    def _map_obs(self, pos):
        seen = self._m_seen
        z = scenes.ARENA_Z
        drone = np.zeros((MAP_N, MAP_N), np.float32)
        dc = self._cell(pos[:2])
        drone[dc[0], dc[1]] = 1.0
        return np.stack([
            seen.astype(np.float32),
            # lowest point a ray has travelled through: a hole reads low
            # (no free sample yet reads 1.0 = "nothing open known", never 0,
            # which would look exactly like a hole)
            np.where(np.isfinite(self._m_low), self._m_low / z, 1.0),
            np.where(np.isfinite(self._m_high), self._m_high / z, 0.0),
            self._m_visit.astype(np.float32),
            drone,
            self._m_target,
        ]).astype(np.float32).ravel()

    def _obs(self, rays=None):
        pos, vel, omg, R = self._state()
        if rays is None:
            rays = self._rays(pos, R)
        self._min_ray = float(rays.min())
        to_goal = self.target - pos
        dist = np.linalg.norm(to_goal)
        parts = [
            rays,                                           # 26 (v1) / 106 (v2)
            (R.T @ to_goal) / max(dist, 1e-6),              # 3  goal direction, body frame
            [min(dist / 8.0, 1.5)],                         # 1  goal distance
            (R.T @ vel) / self.MAX_SPEED,                   # 3  velocity, body frame
            R[2, :],                                        # 3  world-up in body frame
            np.asarray(omg) / 8.0,                          # 3  body rates
            [self._prev_d / 16.0],                          # 1  geodesic distance remaining
        ]
        if self._v2:
            # The map is in the world frame and yaw is free to drift, so the policy
            # needs its heading to relate the map to its body-frame rays and goal.
            yaw = math.atan2(R[1, 0], R[0, 0])
            parts += [[math.cos(yaw), math.sin(yaw)],      # 2  heading
                      pos / np.array([scenes.ARENA_XY, scenes.ARENA_XY, scenes.ARENA_Z])]  # 3
            if self.sensor == "v3":
                # Appended AFTER the v2 vector so a v2 checkpoint warm-starts by
                # adding three zero-weight input columns (warm_start_v3.py).
                parts.append(self._path_dir(pos, R))       # 3  path direction, body frame
            parts.append(self._map_obs(pos))                # 6 x 16 x 16
        return np.concatenate(parts).astype(np.float32)

    _GRAD_EPS = 0.15        # m; a little under one geodesic cell (0.18 m)

    def _path_dir(self, pos, R):
        """Unit direction of steepest descent of the geodesic field: the way the
        shortest collision-free path leaves this point. Privileged, like the
        distance itself. Falls back to the straight-line goal direction where the
        field is flat (at the target)."""
        e = self._GRAD_EPS
        g = np.array([self.gf.distance(pos + d) - self.gf.distance(pos - d)
                      for d in np.eye(3) * e])
        n = np.linalg.norm(g)
        if n < 1e-6:
            w = self.target - pos
            n = np.linalg.norm(w)
            w = w / n if n > 1e-6 else np.zeros(3)
        else:
            w = -g / n
        return R.T @ w

    # ----------------------------------------------------------------- control
    # Rotor layout, X configuration, body frame. Signs alternate so yaw torque
    # comes from the reaction-torque difference between CW and CCW pairs.
    @property
    def _rotors(self):
        a = self.ARM / math.sqrt(2.0)
        return np.array([[a, a, 0.0], [-a, a, 0.0], [-a, -a, 0.0], [a, -a, 0.0]])

    def _mix(self, total, tau):
        """(total thrust, body torque) -> four rotor thrusts."""
        a = self.ARM / math.sqrt(2.0)
        tx, ty, tz = tau[0] / a, tau[1] / a, tau[2] / self.YAW_DRAG
        t = 0.25 * np.array([total + tx - ty + tz,
                             total + tx + ty - tz,
                             total - tx + ty + tz,
                             total - tx - ty - tz])
        return np.clip(t, 0.0, 2.0 * self.hover)

    def _apply_vel(self, a, pos, vel, omg, R):
        """Cascaded velocity -> attitude controller, returning four rotor thrusts."""
        v_cmd = np.clip(a, -1, 1) * self.MAX_SPEED
        acc = self.KP_V * (v_cmd - vel)
        acc[:2] = np.clip(acc[:2], -self.MAX_ACC, self.MAX_ACC)   # bounds the tilt demand
        F_des = self.MASS * (acc + np.array([0.0, 0.0, GRAVITY]))
        F_des[2] = max(F_des[2], 0.25 * self.MASS * GRAVITY)
        bz = R[:, 2]
        total = float(np.clip(np.dot(F_des, bz), 0.0, self.max_total_thrust))
        bz_des = F_des / max(np.linalg.norm(F_des), 1e-6)
        err_b = R.T @ np.cross(bz, bz_des)          # axis * sin(angle), body frame
        omg_b = R.T @ omg
        tau = self.KP_R * err_b - self.KD_R * omg_b
        tau[2] = -self.KD_YAW * omg_b[2]
        return self._mix(total, tau)

    SHIELD_START = 0.17         # outside the collision box (3-D half-diagonal 0.159)
    SHIELD_RANGE = 1.5
    SHIELD_PUSH = 0.6           # fastest it will back away from a surface, m/s

    def _shield(self, a, pos, R):
        """Velocity safety filter on the drone's OWN short-range sensing.

        The crash diagnosis of the 73.5% scattered policy: 71 of 75 crashes are the
        contact budget running out against the SIDE of a block while climbing, and a
        stronger near-rubble penalty did not change that. So the controller caps the
        commanded speed toward any surface its range rays see:
            v . u  <=  k * (d - d_min)
        for every ray direction u with hit distance d (from the centre). Closer
        than d_min that bound is negative and pushes the drone away (at most
        SHIELD_PUSH). 64 body-frame rays from just outside the airframe, 1.5 m long:
        no layout or geodesic knowledge. A geofence does the same for the arena
        top (leaving through it is a crash). Returns the filtered action."""
        v = np.clip(a, -1, 1) * self.MAX_SPEED
        world = self._shield_dirs @ R.T
        starts = pos + world * self.SHIELD_START
        ends = pos + world * self.SHIELD_RANGE
        hits = p.rayTestBatch(starts.tolist(), ends.tolist(), physicsClientId=self.client)
        frac = np.array([h[2] for h in hits])
        hit = frac < 1.0
        u = world[hit]
        d = self.SHIELD_START + frac[hit] * (self.SHIELD_RANGE - self.SHIELD_START)
        lim = np.maximum(self.shield_k * (d - self.shield_dmin), -self.SHIELD_PUSH)
        top = scenes.ARENA_Z + 0.5 - pos[2]              # crash line above the arena
        u = np.vstack([u, [[0.0, 0.0, 1.0]]])
        lim = np.append(lim, max(self.shield_k * (top - 0.4), -self.SHIELD_PUSH))
        v0 = v.copy()
        for _ in range(4):                              # sequential projections
            over = u @ v - lim
            j = int(np.argmax(over))
            if over[j] <= 1e-6:
                break
            v = v - over[j] * u[j]
        self._shield_dv += float(np.linalg.norm(v - v0))
        return np.clip(v / self.MAX_SPEED, -1, 1)

    def _apply_rpm(self, a, R):
        """thrust_i = hover * (1 + gain * a_i) -- the 2D convention, with four rotors."""
        return np.clip(self.hover * (1.0 + self.ACT_GAIN * np.clip(a, -1, 1)),
                       0.0, 2.0 * self.hover)

    # ----------------------------------------------------------------- gym api
    def reset(self, idx=None):
        i = self.rng.integers(len(self._pool)) if idx is None else idx % len(self._pool)
        self.layout, self.target, self.gf = self._pool[i]
        self._spawn_layout(self.layout)

        # aux_frac is a TRAINING aid only (evaluation leaves it 0, and then no
        # random number is drawn here, so evaluation episodes are unchanged).
        self._aux = False
        if (self.aux_frac > 0 and self.scene_name in ("aperture_field", "scattered_debris")
                and self.difficulty >= 0.75 and self.rng.random() < self.aux_frac):
            pos = self._aux_spawn()
            self._aux = pos is not None
        if not self._aux:
            for _ in range(200):
                pos = self.layout.sample_spawn(self.rng, self.target)
                if not self.gf.occ[self.gf.index(pos)] and np.isfinite(self.gf.field[self.gf.index(pos)]):
                    break
        self._spawn_drone(pos)

        self.steps = 0
        self._prev_d = self.gf.distance(pos)
        self._start_d = self._prev_d
        self._closest = self._prev_d
        # A spawn already below the slab has not "got through" anything: no
        # milestone for it. (It used to pay +10 on step one at low difficulty.)
        self._entry = self.scene_name == "aperture_field" and pos[2] < 1.85
        self._hits = 0
        self._shield_dv = 0.0
        self._min_ray = 1.0
        if self._v2:
            self._reset_map()
            p0, _, _, R0 = self._state()
            rays = self._rays(p0, R0)
            self._update_map(p0)            # what is visible from the spawn: no bonus
            return self._obs(rays)
        return self._obs()

    def _aux_spawn(self):
        """A practice start at one of the two places the full-difficulty policy fails.

        Measured on the map policy at difficulty 1.0: of 214 failures, 98 happen
        AFTER getting through the slab (hovering near the target, or hitting the
        up-to-9 columns underneath) and 57 are slab hits on the way into a hole.
        The curriculum only practised under-slab flight at low difficulty, where
        there are 3 columns, and at full difficulty every episode starts above the
        slab. So half of these starts are under the slab, half just above a hole.
        """
        lay, rng = self.layout, self.rng
        if self.scene_name == "scattered_debris":
            return self._aux_spawn_scattered()
        holes = getattr(lay, "holes", None)
        for _ in range(200):
            if rng.random() < 0.5 or not holes:
                q = np.array([rng.uniform(-3.3, 3.3), rng.uniform(-3.3, 3.3),
                              rng.uniform(0.6, 1.6)])
            else:
                hx, hy = holes[int(rng.integers(len(holes)))]
                q = np.array([hx + rng.uniform(-0.6, 0.6), hy + rng.uniform(-0.6, 0.6),
                              rng.uniform(2.5, 3.0)])
            if np.linalg.norm(q - self.target) < 1.0:
                continue
            gi = self.gf.index(q)
            if not self.gf.occ[gi] and np.isfinite(self.gf.field[gi]):
                return q
        return None

    def _aux_spawn_scattered(self):
        """Practice starts for scattered_debris at the places its policy fails.

        Measured on the best 10M-step policy at difficulty 1.0 (228 unseen
        episodes, 140 failures): it climbs to ~3.6 m, crosses above every block,
        then has to drop into a gap beside the target. 32 crashes happen within
        1.5 m of the target and the 68 timeouts end hovering ~2 m beside it, over
        the debris; 16 more crash climbing out from a low start. Every training
        episode starts anywhere in the arena, so the final descent is practised
        only at the end of a full flight. Two thirds of these starts are above the
        debris near the target, one third low among the blocks.

        Widened after the 72.1% (sensor v3) policy: its timeouts end 1-3 m from the
        target at z 1.8-2.5, 35 of 84 of them 2+ m away, so the near-target ring
        went from 0.6-2.0 m to 0.6-3.0 m and its floor from z 1.8 to 1.6. Runs
        before scattered_stable used 0.6-2.0 m, z 1.8-3.4.
        """
        rng, t = self.rng, self.target
        if self.aux_wall > 0 and rng.random() < self.aux_wall:
            q = self._aux_spawn_wall()
            if q is not None:
                return q
        for _ in range(200):
            if rng.random() < 2 / 3:
                ang, rad = rng.uniform(0, 2 * math.pi), rng.uniform(0.6, 3.0)
                q = np.array([t[0] + rad * math.cos(ang), t[1] + rad * math.sin(ang),
                              rng.uniform(1.6, 3.4)])
            else:
                q = np.array([rng.uniform(-3.4, 3.4), rng.uniform(-3.4, 3.4),
                              rng.uniform(0.5, 1.4)])
            if abs(q[0]) > 3.6 or abs(q[1]) > 3.6 or np.linalg.norm(q - t) < 1.0:
                continue
            gi = self.gf.index(q)
            if not self.gf.occ[gi] and np.isfinite(self.gf.field[gi]):
                return q
        return None

    def _aux_spawn_wall(self):
        """A practice start low beside the side of a tall block (scattered_debris).

        Measured on the 73.5% policy (476 unseen episodes): 71 of its 75 crashes are
        the contact budget running out against the SIDE of a block (contact normal
        horizontal), 86% while climbing at ~1.4 m/s up and ~0.7 m/s sideways, all
        3+ m from the target. Only 21% of episodes touch anything, but 74% of those
        then crash: once against a wall it keeps climbing along it. These starts put
        it 0.32-0.65 m from the face of a block at least 1.8 m tall, below its top.
        """
        rng, t = self.rng, self.target
        tall = [(c, h, q) for (c, h, q) in self.layout.boxes
                if max(h[0], h[1]) <= 1.0 and c[2] + h[2] >= 1.8]
        if not tall:
            return None
        for _ in range(200):
            c, h, quat = tall[int(rng.integers(len(tall)))]
            yaw = 2.0 * math.atan2(quat[2], quat[3])
            axis = int(rng.integers(2))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            local = np.zeros(2)
            local[axis] = sign * (h[axis] + rng.uniform(0.32, 0.65))
            local[1 - axis] = rng.uniform(-0.8, 0.8) * h[1 - axis]
            cy, sy = math.cos(yaw), math.sin(yaw)
            q = np.array([c[0] + cy * local[0] - sy * local[1],
                          c[1] + sy * local[0] + cy * local[1],
                          rng.uniform(0.5, min(1.6, c[2] + h[2] - 0.3))])
            if abs(q[0]) > 3.6 or abs(q[1]) > 3.6 or np.linalg.norm(q - t) < 1.0:
                continue
            gi = self.gf.index(q)
            if not self.gf.occ[gi] and np.isfinite(self.gf.field[gi]):
                return q
        return None

    def step(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if self.shield_k > 0 and self.action_mode == "vel":
            pos, _, _, R = self._state()
            a = self._shield(a, pos, R)
        rotors = self._rotors
        spin = np.array([1.0, -1.0, 1.0, -1.0])
        for _ in range(self.SUBSTEPS):
            pos, vel, omg, R = self._state()
            t = (self._apply_vel(a, pos, vel, omg, R) if self.action_mode == "vel"
                 else self._apply_rpm(a, R))
            # Each rotor force is applied at its own offset in the LINK frame, so the
            # roll/pitch torque falls out of the geometry. applyExternalTorque on a
            # base link is unreliable in PyBullet -- driving it that way left the
            # attitude pinned at 7 degrees no matter how large the demand.
            for k in range(4):
                p.applyExternalForce(self._drone, -1, forceObj=[0.0, 0.0, float(t[k])],
                                     posObj=rotors[k].tolist(), flags=p.LINK_FRAME,
                                     physicsClientId=self.client)
            # Yaw alone has no lever arm, so it stays a torque -- applied in the world
            # frame from the body-frame value, which does work for pure z.
            yaw_t = float(self.YAW_DRAG * (spin @ t))
            p.applyExternalTorque(self._drone, -1,
                                  torqueObj=(R @ np.array([0.0, 0.0, yaw_t])).tolist(),
                                  flags=p.WORLD_FRAME, physicsClientId=self.client)
            p.stepSimulation(physicsClientId=self.client)

        self.steps += 1
        pos, vel, omg, R = self._state()

        # ---- outcome tests
        straight = float(np.linalg.norm(self.target - pos))
        reached = straight < self.GOAL_RADIUS
        touching = len(p.getContactPoints(bodyA=self._drone,
                                          physicsClientId=self.client)) > 0
        self._hits += int(touching)
        tilted = R[2, 2] < math.cos(self.MAX_TILT)
        oob = (abs(pos[0]) > scenes.ARENA_XY + 0.5 or abs(pos[1]) > scenes.ARENA_XY + 0.5
               or pos[2] < 0.05 or pos[2] > scenes.ARENA_Z + 0.5)
        # A graze is survivable. Ending the episode on the first touch makes the
        # reward so sparse that early policies almost never see a full trajectory.
        crashed = self._hits >= self.HIT_BUDGET or tilted or oob

        # ---- reward
        d = self.gf.distance(pos)
        self._closest = min(self._closest, d)
        rays = self._rays(pos, R)
        near = float(rays.min()) * self.ray_max
        r = (self.LAM_PROGRESS * (self._prev_d - d)
             - self.LAM_TIME
             - self.LAM_PROX * max(0.0, 1.0 - near / self.D_SAFE))
        if self._v2:
            # Exploration bonus: the geodesic reward points at the TRUE opening,
            # which the drone cannot know yet, so during a search it looks like
            # noise. Paying for newly seen cells gives searching its own signal.
            r += self.LAM_EXPLORE * self._update_map(pos)
        if touching:
            r -= self.LAM_COLLIDE / self.HIT_BUDGET      # each graze costs a share
        self._prev_d = d

        if (not self._entry) and self.scene_name == "aperture_field" and pos[2] < 1.85:
            self._entry = True                 # one-time: got through an entry hole
            r += self.LAM_MILESTONE

        outcome = None
        if reached:
            r += self.LAM_GOAL
            outcome = "success"
        elif crashed:
            r -= self.LAM_COLLIDE
            outcome = "crash"
        elif self.steps >= self.MAX_STEPS:
            outcome = "timeout"

        done = outcome is not None
        info = {"outcome": outcome, "closest": self._closest, "entered": self._entry,
                "hits": self._hits, "aux": self._aux, "shield_dv": self._shield_dv,
                "progress": 1.0 - self._closest / max(self._start_d, 1e-6)}
        return self._obs(rays), float(r), done, info

    def close(self):
        try:
            p.disconnect(physicsClientId=self.client)
        except Exception:
            pass
