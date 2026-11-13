"""Regression checks for keyboard IK, without rendering or a GPU."""

import unittest

import mujoco
import numpy as np

from app import KeyboardController, simplify_visual_meshes
from env import HERE, HOME, JOINTS, SCENE_FILE, build_model


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(HERE / SCENE_FILE, HERE)

    def setUp(self):
        self.controller = KeyboardController(self.model, JOINTS)

    def tip(self, joints):
        data = mujoco.MjData(self.model)
        q = np.deg2rad(joints)
        q[5] = self.controller.lo[5] + joints[5] / 100 * (self.controller.hi[5] - self.controller.lo[5])
        data.qpos[self.controller.qadr] = q
        mujoco.mj_forward(self.model, data)
        return data.site_xpos[self.controller.site].copy()

    def test_cartesian_directions_from_home(self):
        for axis in range(3):
            for direction in (-1, 1):
                with self.subTest(axis=axis, direction=direction):
                    axes = np.zeros(6)
                    axes[axis] = direction
                    target, _ = self.controller.jog(HOME, 30, axes, 0.1)
                    delta = self.tip(target) - self.tip(HOME)
                    self.assertGreater(delta[axis] * direction, 0.001)

    def test_vertical_jog_keeps_orientation_and_sideways_jog_compensates_roll(self):
        before = np.array(HOME, dtype=float)
        up, _ = self.controller.jog(before, 30, [0, 0, 1, 0, 0, 0], 0.1)
        # The three parallel pitch axes must counter-rotate while the tip rises.
        self.assertLess(abs(np.deg2rad(up[1:4].sum() - before[1:4].sum())), 0.01)
        for direction in (-1, 1):
            sideways, _ = self.controller.jog(before, 30, [0, direction, 0, 0, 0, 0], 0.1)
            self.assertGreater(abs(sideways[4] - before[4]), 0.2)
            self.assertGreater((self.tip(sideways)[1] - self.tip(before)[1]) * direction, 0.001)
        roll, _ = self.controller.jog(before, 30, [0, 0, 0, 0, 1, 0], 0.1)
        self.assertGreater(roll[4], before[4] + 5)

    def test_demo_visual_meshes_do_not_change_physics(self):
        import copy
        detailed = self.model
        lightweight = copy.copy(detailed)
        simplify_visual_meshes(lightweight)
        self.assertLess(lightweight.mesh_facenum.sum(), detailed.mesh_facenum.sum() // 2)
        np.testing.assert_array_equal(detailed.body_mass, lightweight.body_mass)
        np.testing.assert_array_equal(detailed.body_inertia, lightweight.body_inertia)
        first, second = mujoco.MjData(detailed), mujoco.MjData(lightweight)
        rng = np.random.default_rng(5)
        for _ in range(100):
            first.ctrl[:] = second.ctrl[:] = rng.uniform(-0.3, 0.3, detailed.nu)
            mujoco.mj_step(detailed, first)
            mujoco.mj_step(lightweight, second)
        np.testing.assert_array_equal(first.qpos, second.qpos)
        np.testing.assert_array_equal(first.qvel, second.qvel)

    def test_wrist_has_no_windup_after_holding_a_limit(self):
        measured = np.array(HOME, dtype=float)
        measured[3] = np.rad2deg(self.controller.hi[3])
        for _ in range(200):
            target, reason = self.controller.jog(measured, 30, [0, 0, 0, 1, 0, 0], 0.1)
            self.assertEqual(reason, "joint")
            measured = target
        target, reason = self.controller.jog(measured, 30, [0, 0, 0, -1, 0, 0], 0.1)
        self.assertLess(target[3], measured[3] - 4)
        self.assertEqual(reason, "")

    def test_screenshot_limit_pose_can_immediately_back_out(self):
        pose = np.array([89, -100, np.rad2deg(self.controller.hi[2]), 95, -7, 32])
        pose[1] = np.rad2deg(self.controller.lo[1])
        pose[3] = np.rad2deg(self.controller.hi[3])
        for axis in range(3):
            results = []
            for direction in (-1, 1):
                axes = np.zeros(6)
                axes[axis] = direction
                target, _ = self.controller.jog(pose, 32, axes, 0.1)
                delta = self.tip(target) - self.tip(pose)
                results.append(delta[axis] * direction)
                self.assertTrue(np.isfinite(target).all())
            self.assertGreater(max(results), 0.0005, (axis, results))
        target, _ = self.controller.jog(pose, 32, [0, 0, 0, -1, 0, 0], 0.1)
        self.assertLess(target[3], pose[3] - 4)

    def test_collision_stalled_target_does_not_affect_next_jog(self):
        controller = self.controller
        # A previous command may be unreachable physically. Repeated attempts cannot accumulate state.
        for _ in range(200):
            controller.jog(HOME, 30, [0, 0, -1, 0, 0, 0], 0.1)
        target, _ = controller.jog(HOME, 30, [0, 0, 1, 0, 0, 0], 0.1)
        fresh, _ = KeyboardController(self.model, JOINTS).jog(HOME, 30, [0, 0, 1, 0, 0, 0], 0.1)
        np.testing.assert_allclose(target, fresh)
        self.assertGreater(self.tip(target)[2], self.tip(HOME)[2])

    def test_bounds_during_long_mixed_control_sequence(self):
        rng = np.random.default_rng(7)
        measured = np.array(HOME, dtype=float)
        for _ in range(500):
            target, _ = self.controller.jog(measured, measured[5], rng.integers(-1, 2, 6), 0.1)
            self.assertTrue(np.isfinite(target).all())
            self.assertTrue(np.all(target[:5] >= np.rad2deg(self.controller.lo[:5]) - 1e-8))
            self.assertTrue(np.all(target[:5] <= np.rad2deg(self.controller.hi[:5]) + 1e-8))
            self.assertGreaterEqual(target[5], 0)
            self.assertLessEqual(target[5], 100)
            measured = target


if __name__ == '__main__':
    unittest.main()
