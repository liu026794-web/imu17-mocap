import unittest

import numpy as np
from scipy.constants import g

from imu17.foot_contact import anchor_root, integrate, support_mask


class TaskCTest(unittest.TestCase):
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

    def test_zero_velocity_reduces_constant_bias_drift(self):
        acceleration = np.broadcast_to([0.1, 0.0, 0.0], (300, 3))
        free = integrate(acceleration, 0.01)
        constrained = integrate(acceleration, 0.01, np.ones(300, dtype=bool))
        self.assertGreater(free[-1, 0], 0.4)
        np.testing.assert_array_equal(constrained, 0)
