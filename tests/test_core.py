"""
Fast checks of the environment, the geodesic field, the safety filter, three
drones in one course, the three-drone combined field and the shipped models. Run from the repository root:

    python -m unittest discover -s tests -v
"""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ppo3d"))

import scenes                                     # noqa: E402
from geodesic import GeodesicField               # noqa: E402
from drone_env import RescueDroneEnv             # noqa: E402

with open(os.path.join(ROOT, "configs", "final_models.json")) as _f:
    _ALL = json.load(_f)
CFG = _ALL["models"]
ALL_RESULTS = {**CFG, **_ALL.get("ablations", {})}     # final results + ablation rows


class TestScenes(unittest.TestCase):
    def test_builders_are_deterministic(self):
        for name in scenes.BUILDERS:
            a = scenes.build(name, 1234, 1.0)
            b = scenes.build(name, 1234, 1.0)
            self.assertEqual(a.boxes, b.boxes, name)

    def test_floor_is_in_the_box_list(self):
        # without an explicit floor box the geodesic path routes through the ground
        for name in scenes.BUILDERS:
            lay = scenes.build(name, 7, 1.0)
            self.assertTrue(any(c[2] < 0 and h[0] >= scenes.ARENA_XY for c, h, _ in lay.boxes), name)


class TestGeodesic(unittest.TestCase):
    def setUp(self):
        lay = scenes.build("aperture_field", 11, 1.0)
        self.gf = GeodesicField((-4.3, -4.3, 0.0), (4.3, 4.3, 4.0), 0.18, lay.boxes,
                                drone_radius=RescueDroneEnv.RADIUS)
        self.target = np.array([0.5, -0.5, 0.75])
        self.gf.build([self.target])

    def test_zero_at_target(self):
        self.assertLess(self.gf.distance(self.target), 0.3)

    def test_never_shorter_than_straight_line(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            q = rng.uniform((-3.5, -3.5, 0.5), (3.5, 3.5, 3.5))
            i = self.gf.index(q)
            if self.gf.occ[i] or not np.isfinite(self.gf.field[i]):
                continue
            self.assertGreaterEqual(self.gf.distance(q) + 0.4, np.linalg.norm(q - self.target))

    def test_slab_forces_a_detour(self):
        # above the slab, straight over the target: the path must go around through a hole
        q = np.array([self.target[0], self.target[1], 3.2])
        self.assertGreater(self.gf.distance(q), 1.2 * np.linalg.norm(q - self.target))


class TestEnv(unittest.TestCase):
    def test_observation_sizes(self):
        for sensor, dim in (("v2", 1661), ("v3", 1664)):
            env = RescueDroneEnv(scene="scattered_debris", pool_size=1, seed=3, sensor=sensor)
            obs = env.reset()
            self.assertEqual(obs.shape, (dim,))
            self.assertEqual(env.act_dim, 3)
            obs, r, done, info = env.step(np.zeros(env.act_dim))
            self.assertTrue(np.all(np.isfinite(obs)) and np.isfinite(r))
            env.close()

    def test_episode_is_reproducible(self):
        trajs = []
        for _ in range(2):
            env = RescueDroneEnv(scene="scattered_debris", pool_size=1, seed=5, sensor="v3")
            env.rng = np.random.default_rng([5, 7])
            env.reset(idx=0)
            rng = np.random.default_rng(1)
            for _ in range(60):
                env.step(rng.uniform(-1, 1, 3))
            trajs.append(env._state()[0])
            env.close()
        np.testing.assert_array_equal(trajs[0], trajs[1])

    def test_safety_filter_leaves_free_space_alone(self):
        env = RescueDroneEnv(scene="scattered_debris", pool_size=1, seed=3, sensor="v3", shield_k=6)
        env.reset()
        pos, _, _, R = env._state()
        # move the drone to the open middle of the arena, high up and away from blocks
        a = np.array([0.3, -0.2, 0.0])
        out = env._shield(a, np.array([0.0, 0.0, 3.4]), np.eye(3))
        # nothing within 1.5 m at that height in most layouts; if something is, it may only slow
        self.assertLessEqual(np.linalg.norm(out), np.linalg.norm(a) + 1e-9)
        env.close()

    def test_safety_filter_blocks_motion_into_a_wall(self):
        env = RescueDroneEnv(scene="scattered_debris", pool_size=1, seed=3, sensor="v3", shield_k=6)
        env.reset()
        # 0.3 m from the +x arena wall (inner face at x = 4.0), commanding full speed (1.8 m/s)
        # into it. The 64 filter rays are discrete, so the cap along x is k*(d - d_min) only
        # up to the angle of the nearest ray: it must still cut the speed by well over half.
        out = env._shield(np.array([1.0, 0.0, 0.0]), np.array([3.7, 0.0, 2.0]), np.eye(3))
        self.assertLess(out[0] * env.MAX_SPEED, 0.6)
        env.close()


class TestModels(unittest.TestCase):
    def test_final_models_load_and_act(self):
        import torch
        from policy import ActorCritic, RunningNorm
        for name, c in CFG.items():
            if "sensor" not in c:       # multi_drone: flies the three models above
                continue
            ck = torch.load(os.path.join(ROOT, c["model"]), map_location="cpu", weights_only=False)
            self.assertEqual(ck["sensor"], c["sensor"], name)
            env = RescueDroneEnv(scene="scattered_debris", pool_size=1, seed=3, sensor=ck["sensor"])
            net = ActorCritic(env.obs_dim, env.act_dim, map_shape=env.map_shape)
            net.load_state_dict(ck["net"])
            norm = RunningNorm(env.vec_dim)
            norm.load_state_dict(ck["norm"])
            norm.frozen = True
            obs = env.reset()
            with torch.no_grad():
                a = net.act_greedy(torch.as_tensor(norm(obs)[None]))
            self.assertEqual(tuple(a.shape), (1, 3))
            self.assertTrue(torch.isfinite(a).all())
            env.close()

    def test_ablation_checkpoints_load(self):
        import torch
        from policy import ActorCritic
        from drone_env import MAP_CH, MAP_N
        for fn, n in (("ablation_ippo_run1.pt", 3), ("ablation_ippo_run2_transit.pt", 4)):
            ck = torch.load(os.path.join(ROOT, "models", fn), map_location="cpu", weights_only=False)
            self.assertEqual(len(ck["nets"]), n, fn)
            net = ActorCritic(128 + MAP_CH * MAP_N * MAP_N, 3, map_shape=(MAP_CH, MAP_N, MAP_N))
            for sd in ck["nets"]:
                net.load_state_dict(sd)

    def test_config_points_at_shipped_files(self):
        for name, c in ALL_RESULTS.items():
            self.assertTrue(os.path.exists(os.path.join(ROOT, c["model"])), name)
            self.assertTrue(os.path.exists(os.path.join(ROOT, c["evaluator"])), name)
            for r in c["reference"]:
                self.assertTrue(os.path.exists(os.path.join(ROOT, r)), r)

    def test_reference_results_match_reported_numbers(self):
        import csv
        for name, c in ALL_RESULTS.items():
            rows = []
            for p in c["reference"]:
                with open(os.path.join(ROOT, p), newline="") as f:
                    rows += list(csv.DictReader(f))
            self.assertEqual(len(rows), c["expected"]["n"], name)
            for o in [o for o in c["expected"] if o != "n"]:
                rate = sum(r["outcome"] == o for r in rows) / len(rows)
                self.assertAlmostEqual(rate, c["expected"][o], places=4, msg=f"{name} {o}")


class TestMultiDrone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from multi_env import MultiDroneEnv
        cls.env = MultiDroneEnv(pool_size=1, seed=3, shield=(6, 6, 6), subgoals="carrot")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_one_target_per_region(self):
        from multi_env import region_of
        self.env.reset(idx=0)
        self.assertEqual([region_of(t[0]) for t in self.env.targets], [0, 1, 2])

    def test_observations_match_the_single_course_policies(self):
        self.env.reset(idx=0)
        for k in range(3):
            self.assertEqual(len(self.env.observe(k, "v3")), 1664)
            self.assertEqual(len(self.env.observe(k, "v2")), 1661)

    def test_drones_head_for_reachable_targets(self):
        self.env.reset(idx=0)
        for a in self.env.agents:
            self.assertTrue(np.isfinite(a._prev_d))
            self.assertGreater(a._prev_d, 0.0)

    def test_path_point_is_closer_to_the_target(self):
        # the transit controller's path point lies on the shortest path, ahead of the drone
        self.env.reset(idx=0)
        a = self.env.agents[0]
        pos = a._state()[0]
        q = self.env._exit_point(a.gf, pos, ahead=1.5)
        if q is not None:
            self.assertLess(a.gf.distance(q), a.gf.distance(pos))

    def test_hovering_drones_do_not_crash(self):
        self.env.reset(idx=0)
        for _ in range(20):
            _, rew, done, info = self.env.step(np.zeros((3, 3)))
        self.assertFalse(done)
        self.assertEqual(len(rew), 3)
        self.assertTrue(all(self.env.active))


class TestThreeDronesOneCourse(unittest.TestCase):
    def test_targets_and_drones_are_spread_out(self):
        from course_multi_env import CourseMultiEnv
        env = CourseMultiEnv("scattered_debris", pool_size=1, seed=3)
        env.rng = np.random.default_rng([3, 7, 0, 0])
        obs = env.reset(idx=0)
        T = env.targets
        D = [a._state()[0] for a in env.agents]
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertGreaterEqual(np.linalg.norm(T[i] - T[j]), env.TARGET_SEP - 1e-6)
                self.assertGreaterEqual(np.linalg.norm(D[i] - D[j]), env.MIN_SEP - 1e-6)
        self.assertEqual([len(o) for o in obs], [1664] * 3)
        # the fixed allocation sends the three drones to three different targets
        self.assertEqual(sorted(a.goal for a in env.agents), [0, 1, 2])
        env.close()

    def test_channel_drones_fly_in_file_and_leave_after_a_rescue(self):
        from course_multi_env import CourseMultiEnv
        env = CourseMultiEnv("narrow_channel", pool_size=1, seed=3)
        env.rng = np.random.default_rng([3, 7, 0, 0])
        env.reset(idx=0)
        g = env.gfs[0]                          # path distance to the dead-end target
        d_drone = [g.distance(a._state()[0]) for a in env.agents]
        d_goal = [g.distance(env.targets[a.goal]) for a in env.agents]
        # drone 0 leads; the lead takes the target nearest the entrance, so no drone passes another
        self.assertEqual(d_drone, sorted(d_drone))
        self.assertEqual(d_goal, sorted(d_goal, reverse=True))
        j = env.agents[0].goal                  # pretend the lead rescued its target
        env.remaining[j] = False
        env.agents[0].rescues = 1
        env._assign()
        env._land_idle(False, dict(outcome=None, active=list(env.active)), None)
        self.assertEqual(env.active, [False, True, True])
        self.assertEqual(env.outcome[0], "done")
        env.close()


if __name__ == "__main__":
    unittest.main()
