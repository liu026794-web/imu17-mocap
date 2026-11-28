import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from imu17.magnetic_heading import MagneticHeading
from imu17.task_b import inject


class TaskBTest(unittest.TestCase):
    def test_paired_injection_changes_only_selected_window(self):
        mag = np.random.default_rng(3).normal(size=(1200, 17, 3))
        direction, start, stop, selected, angles = inject(mag, 60, 300, 42, "direction")
        scaled, start2, stop2, selected2, scales = inject(mag, 60, 300, 42, "norm")
        self.assertEqual((start, stop), (start2, stop2))
        np.testing.assert_array_equal(selected, selected2)
        self.assertTrue(2 <= len(selected) <= 4)
        self.assertTrue(5 <= (stop - start) / 60 <= 15)
        mask = np.zeros(mag.shape[:2], dtype=bool)
        mask[start:stop, selected] = True
        np.testing.assert_array_equal(direction[~mask], mag[~mask])
        np.testing.assert_array_equal(scaled[~mask], mag[~mask])
        before, after = mag[start:stop, selected], direction[start:stop, selected]
        norm = np.linalg.norm(before, axis=-1)
        np.testing.assert_allclose(np.linalg.norm(after, axis=-1), norm)
        actual = np.rad2deg(np.arccos(np.sum(before * after, axis=-1) / norm**2))
        np.testing.assert_allclose(actual, np.broadcast_to(angles, actual.shape))
        np.testing.assert_allclose(scaled[start:stop, selected], before * scales[None, :, None])

    def test_same_norm_fault_is_rejected_and_recovers_independently(self):
        field = np.tile([1.0, 0.0, -1.0], (4, 1))
        poses = np.tile([1.0, 0.0, 0.0, 0.0], (4, 1))
        fusion = MagneticHeading(np.tile(field, (300, 1, 1)), Rotation.identity(4), 60)
        disturbed = field.copy()
        disturbed[0] = [-1, 0, -1]
        for _ in range(300):
            quats, weight, step = fusion.update(poses, disturbed)
        self.assertLess(weight[0], 0.01)
        self.assertEqual(step[0], 0)
        np.testing.assert_allclose(weight[1:], 1)
        np.testing.assert_allclose(quats, poses)
        _, recovered, _ = fusion.update(poses, field)
        self.assertTrue(weight[0] < recovered[0] < 0.02)
        for _ in range(240):
            _, recovered, _ = fusion.update(poses, field)
        self.assertGreater(recovered[0], 0.98)
