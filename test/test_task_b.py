import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from imu17.magnetic_heading import MagneticHeading
from imu17.task_a import SEGMENTS
from imu17.task_b import fusion_estimate, inject


class TaskBTest(unittest.TestCase):
    def test_recovery_probe_admits_small_drift_and_rejects_stable_false_field(self):
        mounts = Rotation.identity(5)
        field = Rotation.from_euler("z", [0, 0, 0, 20, 0], degrees=True).apply([1., 0., 0.])
        calibration = np.tile(field, (300, 1, 1))
        fusion = MagneticHeading(calibration, mounts, 60, local_heading_reference=True,
                                 recovery_probe=True)
        stationary = np.tile([1., 0., 0., 0.], (5, 1))
        fusion.update(stationary, field)
        drifted = stationary.copy()
        drifted[3] = np.roll(Rotation.from_euler("z", 14, degrees=True).as_quat(), 1)
        observed = field.copy()
        observed[4] = [0, 1, 0]  # Stable, same norm, but 90 degrees from the trusted field.
        used = []
        for frame in range(240):
            fusion.update(drifted, observed)
            used.append(fusion.probe_increment.copy())
        used = np.rad2deg(used)
        np.testing.assert_array_equal(used[:29], 0)
        self.assertTrue(np.any(used[:, 3] < 0))
        self.assertLessEqual(np.abs(used[:, 3]).sum(), 4 + 1e-10)
        self.assertGreater(fusion.target[3], 0)
        np.testing.assert_array_equal(used[:, 4], 0)
        self.assertEqual(fusion.target[4], 0)

    def test_local_heading_reference_keeps_static_offset_and_rejects_outlier(self):
        field = Rotation.from_euler("z", [0, 0, 0, 8, 159], degrees=True).apply([1., 0., 0.])
        poses = np.tile([1., 0., 0., 0.], (len(field), 1))
        calibration = np.tile(field, (300, 1, 1))
        local = MagneticHeading(calibration, Rotation.identity(len(field)), 60,
                                local_heading_reference=True)
        shared = MagneticHeading(calibration, Rotation.identity(len(field)), 60)
        _, weights, step = local.update(poses, field)
        _, _, shared_step = shared.update(poses, field)
        np.testing.assert_allclose(step, 0, atol=1e-12)
        self.assertLess(shared_step[3], 0)
        self.assertEqual(weights[4], 0)

        disturbed = field.copy()
        disturbed[3] = [0, 1, 0]
        disturbed[4] = [1, 0, 0]
        _, _, step = local.update(poses, disturbed)
        np.testing.assert_allclose(step, 0, atol=1e-12)
        # A small change from the local baseline remains eligible for feedback.
        disturbed[3] = Rotation.from_euler("z", 10, degrees=True).apply([1., 0., 0.])
        _, _, step = local.update(poses, disturbed)
        self.assertLess(step[3], 0)
        self.assertEqual(step[4], 0)

    def test_fusion_tracks_known_turn_with_calibrated_units(self):
        frequency, first, frames = 60, 300, 360
        count = len(SEGMENTS)
        shape = (frames, count, 3)
        acc = np.broadcast_to([0., 0., -9.80665], shape)
        gyr = np.zeros(shape)
        gyr[first:, :, 2] = np.pi / 3
        yaw = np.maximum(np.arange(frames) - first + 1, 0)
        heading = Rotation.from_euler("z", yaw, degrees=True)
        mag = np.broadcast_to(heading.inv().apply([1., 0., 0.])[:, None, :], shape)
        params = {"acc_magn": np.full(count, 9.80665), "gyr_bias": np.zeros((count, 3))}
        quats, times = fusion_estimate(acc, gyr, mag, Rotation.identity(count), params,
                                       frequency, first)
        self.assertEqual(quats.shape, (frames - first, count, 4))
        self.assertEqual(times.shape, (frames - first,))
        estimated = Rotation.from_quat(quats[-1, :, [1, 2, 3, 0]].T)
        error = (heading[-1].inv() * estimated).magnitude()
        self.assertLess(np.rad2deg(error).max(), 2)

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
