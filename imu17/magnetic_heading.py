"""Per-IMU magnetic confidence and causal heading correction over 6D poses."""

import numpy as np
from scipy.spatial.transform import Rotation

from hipose.rotations import convert_quat_wxyz_to_xyzw, convert_quat_xyzw_to_wxyz


def confidence(error, good, bad):
    return np.clip((bad - error) / (bad - good), 0, 1)


class MagneticHeading:
    def __init__(self, calibration_mag, sensor_to_bone, frequency,
                 use_norm=True, use_direction=True, recovery_seconds=1.0):
        self.sensor_to_bone = sensor_to_bone
        self.dt = 1 / frequency
        self.use_norm = use_norm
        self.use_direction = use_direction
        self.recovery_seconds = recovery_seconds
        norms = np.linalg.norm(calibration_mag, axis=-1)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Magnetic calibration requires finite nonzero vectors")
        self.norm_ref = np.median(norms, axis=0)
        n_imus = len(sensor_to_bone)
        unit_field = calibration_mag / norms[..., None]
        bone_field = np.stack([sensor_to_bone.apply(frame) for frame in unit_field])
        direction = np.median(np.median(bone_field, axis=0), axis=0)
        if np.linalg.norm(direction[:2]) < 0.1:
            raise ValueError("Insufficient horizontal magnetic reference in static N-pose")
        self.field_ref = direction / np.linalg.norm(direction)
        self.heading_ref = np.arctan2(direction[1], direction[0])
        self.yaw = np.zeros(n_imus)
        self.weight = np.ones(n_imus)
        self.attack_gain = -np.expm1(-self.dt / 0.08)
        self.recovery_gain = (-np.expm1(-self.dt / recovery_seconds)
                              if recovery_seconds else 1.0)

    def update(self, pose_6d, mag):
        """Return corrected wxyz poses, smoothed weights and this frame's yaw increments."""
        base = Rotation.from_quat(convert_quat_wxyz_to_xyzw(pose_6d))
        yaw_rotation = Rotation.from_euler("z", self.yaw)
        field = (yaw_rotation * base).apply(self.sensor_to_bone.apply(mag))
        norm = np.linalg.norm(field, axis=-1)
        valid = np.isfinite(field).all(axis=-1) & (norm > 0)
        unit = np.divide(field, norm[:, None], out=np.zeros_like(field), where=valid[:, None])

        norm_score = confidence(np.abs(norm / self.norm_ref - 1), 0.10, 0.25)
        angle = np.rad2deg(np.arccos(np.clip(unit @ self.field_ref, -1, 1)))
        direction_score = confidence(angle, 12, 32)
        target = (norm_score if self.use_norm else 1.0) * (
            direction_score if self.use_direction else 1.0)
        usable = valid & (np.linalg.norm(unit[:, :2], axis=-1) >= 0.1)
        target = np.where(usable, target, 0.0)
        gain = np.where(target < self.weight, self.attack_gain, self.recovery_gain)
        self.weight += gain * (target - self.weight)

        innovation = self.heading_ref - np.arctan2(unit[:, 1], unit[:, 0])
        innovation = (innovation + np.pi) % (2 * np.pi) - np.pi
        slew_limit = np.deg2rad(12)
        # The current target caps authority immediately while the recovery state ramps up.
        step = self.dt * np.minimum(self.weight, target) * np.clip(
            innovation / 2.0, -slew_limit, slew_limit)
        self.yaw += step
        corrected = Rotation.from_euler("z", self.yaw) * base
        return convert_quat_xyzw_to_wxyz(corrected.as_quat()), self.weight.copy(), step
