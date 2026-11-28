import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from hipose.rotations import convert_quat_xyzw_to_wxyz
from hipose.skeleton import SkeletonMTwAwinda
from imu17.task_a import joint_errors


class TaskATest(unittest.TestCase):
    def test_local_angle_ignores_world_rotation_and_quaternion_sign(self):
        ref = Rotation.identity(17)
        angles = np.zeros(17)
        angles[-1] = 30
        pred = Rotation.from_euler("z", angles, degrees=True)
        pred = Rotation.from_euler("xyz", [23, 45, 31], degrees=True) * pred
        reference = convert_quat_xyzw_to_wxyz(-ref.as_quat())[None]
        predicted = convert_quat_xyzw_to_wxyz(pred.as_quat())[None]
        np.testing.assert_allclose(joint_errors(predicted, reference),
                                   angles[None, 1:], atol=1e-10)

    def test_skeleton_preserves_bone_lengths(self):
        skeleton = SkeletonMTwAwinda(ref_angles="npose")
        quats = convert_quat_xyzw_to_wxyz(Rotation.identity(17).as_quat())
        points = skeleton.compute_skeleton_kpts_from_seg_orient(quats)
        self.assertEqual(points.shape, (22, 3))
        edges = points[skeleton.seg_end_pt] - points[skeleton.seg_start_pt]
        np.testing.assert_allclose(np.linalg.norm(edges, axis=-1), skeleton.seg_lengths)
