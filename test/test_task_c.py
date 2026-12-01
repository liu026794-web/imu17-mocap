import unittest

import numpy as np
from scipy.constants import g

from imu17.foot_contact import anchor_root, integrate, support_mask
from imu17.task_c import CONTACT_EXIT_SCALE


class TaskCTest(unittest.TestCase):
    def test_gap_velocity_averages_the_ending_stance_causally_in_xy(self):
        offsets = np.zeros((7, 2, 3))
        offsets[:4, 0, 0] = [0, -0.1, -0.2, -0.2]
        support = np.zeros((7, 2), dtype=bool)
        support[:4, 0] = True
        acc = np.broadcast_to([0., 0., 1.], (7, 3))
        options = dict(coast_xy=True, coast_seconds=0.30)
        baseline, active = anchor_root(acc, offsets, support, 0.1, **options)
        refined, refined_active = anchor_root(acc, offsets, support, 0.1, gap_velocity_seconds=0.2, **options)
        prefix, _ = anchor_root(acc[:5], offsets[:5], support[:5], 0.1, gap_velocity_seconds=0.2, **options)
        np.testing.assert_array_equal(refined_active, active)
        np.testing.assert_array_equal(refined[:, 2], baseline[:, 2])
        np.testing.assert_array_equal(refined[:5], prefix)
        np.testing.assert_allclose(refined[4:, 0], [0.25, 0.30, 0.35])

    def test_zupt_handoff_blends_new_landing_without_a_position_jump(self):
        dt = 0.05
        acceleration = np.zeros((10, 3))
        offsets = np.zeros((10, 2, 3))
        support = np.array([[True, False], [True, True]] + [[False, True]] * 8)
        feet = offsets.copy()
        feet[:, 1, 0] = 0.5
        root, active = anchor_root(acceleration, offsets, support, dt, foot_positions=feet)
        np.testing.assert_array_equal(active, [0, 0] + [1] * 8)
        np.testing.assert_array_equal(root[:3], 0)
        np.testing.assert_allclose(root[2:, 0], 0.5 * (1 - np.exp(-np.arange(8) * dt / 0.25)))
        prefix, _ = anchor_root(acceleration[:5], offsets[:5], support[:5], dt, foot_positions=feet[:5])
        np.testing.assert_array_equal(prefix, root[:5])

    def test_support_is_causal_and_independent_for_each_foot(self):
        acceleration = np.broadcast_to([0., 0., -g], (20, 2, 3))
        gyro = np.zeros_like(acceleration)
        gyro[10:, 0, 1] = 3
        measured = support_mask(acceleration, gyro, 60)
        np.testing.assert_array_equal(measured[:10], support_mask(acceleration[:10], gyro[:10], 60))
        self.assertFalse(measured[10:, 0].any())
        self.assertTrue(measured[4:, 1].all())

    def test_anchor_is_fixed_until_handoff(self):
        offset = np.zeros((6, 2, 3))
        offset[:, 0, 0] = -np.arange(6) * 0.02
        offset[:, 1, 0] = 1 - np.arange(6) * 0.03
        contact = np.array([[True, False], [True, False], [True, True],
                            [False, True], [False, True], [False, False]])
        root, active = anchor_root(np.zeros((6, 3)), offset, contact, 0.02)
        np.testing.assert_array_equal(active, [0, 0, 0, 1, 1, -1])
        np.testing.assert_allclose(root[:3] + offset[:3, 0], 0)
        np.testing.assert_allclose(root[3:5, 0] + offset[3:5, 1, 0], 0.97)
        self.assertAlmostEqual(root[3, 0] - root[2, 0], 0.02)

    def test_support_hysteresis_holds_borderline_readings_and_releases_on_motion(self):
        acceleration = np.broadcast_to([0., 0., -g], (6, 2, 3)).copy()
        acceleration[2, 0, 2] -= 1.0
        gyro = np.zeros_like(acceleration)
        gyro[:, :, 0] = [[0.2, 0.7], [0.7, 0.7], [0.7, 0.2],
                         [0.7, 0.7], [0.2, 1.0], [1.0, 0.7]]
        options = dict(window_seconds=0, exit_scale=CONTACT_EXIT_SCALE)
        measured = support_mask(acceleration, gyro, 60, **options)
        np.testing.assert_array_equal(measured, [[True, False], [True, False], [False, True],
                                                 [False, True], [True, False], [False, False]])
        np.testing.assert_array_equal(measured[:4], support_mask(acceleration[:4], gyro[:4], 60, **options))

    def test_zero_velocity_reduces_constant_bias_drift(self):
        acceleration = np.broadcast_to([0.1, 0.0, 0.0], (300, 3))
        free = integrate(acceleration, 0.01)
        constrained = integrate(acceleration, 0.01, np.ones(300, dtype=bool))
        self.assertGreater(free[-1, 0], 0.4)
        np.testing.assert_array_equal(constrained, 0)

    def test_level_feedback_is_gradual_and_preserves_horizontal_anchors(self):
        frames, dt = 240, 1 / 60
        offset = np.zeros((frames, 2, 3))
        offset[:, 0, 0] = -np.arange(frames) * 0.002
        offset[:, :, 2] = -1.25
        support = np.zeros((frames, 2), dtype=bool)
        support[:120, 0] = True
        support[120:, 1] = True
        acceleration = np.zeros((frames, 3))
        original, active = anchor_root(acceleration, offset, support, dt)
        level, level_active = anchor_root(acceleration, offset, support, dt, [-1., -1.])
        np.testing.assert_array_equal(level_active, active)
        np.testing.assert_array_equal(level[:, :2], original[:, :2])
        np.testing.assert_array_equal(level[0], 0)
        self.assertLessEqual(np.max(np.abs(np.diff(level[:, 2]))), 0.5 * dt + 1e-12)
        self.assertAlmostEqual(level[120, 2], level[119, 2])
        self.assertAlmostEqual(level[-1, 2] + offset[-1, 1, 2], -1., places=4)

    def test_gap_damping_preserves_stance_and_horizontal_motion(self):
        frames, dt = 60, 0.01
        offset = np.zeros((frames, 2, 3))
        offset[:, :, 2] = -1
        offset[:5, 0, 2] += 2 * dt * np.arange(5)
        support = np.zeros((frames, 2), dtype=bool)
        support[:5, 0] = True
        acceleration = np.broadcast_to([1., 0., -1.], (frames, 3))
        level, active = anchor_root(acceleration, offset, support, dt, [-1., -1.])
        damped, damped_active = anchor_root(
            acceleration, offset, support, dt, [-1., -1.], gap_damping=True)
        np.testing.assert_array_equal(damped_active, active)
        np.testing.assert_array_equal(damped[:, :2], level[:, :2])
        np.testing.assert_array_equal(damped[:5], level[:5])
        self.assertLess(level[-1, 2], damped[-1, 2])
        self.assertLess(damped[-1, 2], damped[4, 2])

    def test_short_gap_coasts_only_in_xy_then_resumes_acceleration(self):
        dt = 0.05
        acceleration = np.broadcast_to([2., -1., 1.], (8, 3))
        offsets = np.zeros((8, 2, 3))
        offsets[:, 0, 0] = -dt * np.arange(8)
        support = np.zeros((8, 2), dtype=bool)
        support[:2, 0] = True
        support[-1, 1] = True
        baseline, active = anchor_root(acceleration, offsets, support, dt)
        coast, coast_active = anchor_root(acceleration, offsets, support, dt, coast_xy=True)
        longer, _ = anchor_root(acceleration, offsets, support, dt, coast_xy=True, coast_seconds=0.30)
        prefix, _ = anchor_root(acceleration[:4], offsets[:4], support[:4], dt, coast_xy=True)
        np.testing.assert_array_equal(coast_active, active)
        np.testing.assert_array_equal(coast[:, 2], baseline[:, 2])
        np.testing.assert_array_equal(coast[:4], prefix)
        np.testing.assert_allclose(coast[1:5, 0], dt * np.arange(1, 5))
        np.testing.assert_allclose(coast[1:5, 1], 0)
        self.assertGreater(coast[5, 0] - coast[4, 0], dt)
        np.testing.assert_allclose(longer[:, 0], dt * np.arange(8))
