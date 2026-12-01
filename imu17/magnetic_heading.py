"""Per-IMU magnetic confidence and causal heading correction over 6D poses."""

import numpy as np
from scipy.spatial.transform import Rotation

from hipose.rotations import convert_quat_wxyz_to_xyzw, convert_quat_xyzw_to_wxyz


def confidence(error, good, bad):
    return np.clip((bad - error) / (bad - good), 0, 1)


class MagneticHeading:
    def __init__(self, calibration_mag, sensor_to_bone, frequency,
                 use_norm=True, use_direction=True, recovery_seconds=1.0,
                 local_heading_reference=False, recovery_probe=False):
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
        sensor_field = np.median(bone_field, axis=0)
        direction = np.median(sensor_field, axis=0)
        if np.linalg.norm(direction[:2]) < 0.1:
            raise ValueError("Insufficient horizontal magnetic reference in static N-pose")
        self.field_ref = direction / np.linalg.norm(direction)
        self.heading_ref = np.arctan2(direction[1], direction[0])
        self.calibration_usable = np.ones(n_imus, dtype=bool)
        if local_heading_reference:
            # 共同方向依然负责检测。静态期明显离群的 IMU 不建立自己的航向基准。
            norm = np.linalg.norm(sensor_field, axis=-1)
            unit = np.divide(sensor_field, norm[:, None], out=np.zeros_like(sensor_field),
                             where=norm[:, None] > 0)
            angle = np.rad2deg(np.arccos(np.clip(unit @ self.field_ref, -1, 1)))
            self.calibration_usable = (angle < 32) & (np.linalg.norm(unit[:, :2], axis=-1) >= 0.1)
            self.heading_ref = np.arctan2(sensor_field[:, 1], sensor_field[:, 0])
        self.yaw = np.zeros(n_imus)
        self.weight = self.calibration_usable.astype(float)
        self.attack_gain = -np.expm1(-self.dt / 0.08)
        self.recovery_gain = (-np.expm1(-self.dt / recovery_seconds)
                              if recovery_seconds else 1.0)
        self.recovery_probe = recovery_probe
        if recovery_probe:
            self.last_trusted_field = np.zeros((n_imus, 3))
            self.previous_field = np.zeros((n_imus, 3))
            self.stable_time = np.zeros(n_imus)
            self.probe_used = np.zeros(n_imus)

    def probe_step(self, field, angle, norm_score, usable, innovation, common_error, slew_limit):
        """Try limited yaw feedback near the gate after a stable, familiar field returns."""
        trusted = self.target >= 0.5
        self.last_trusted_field[trusted] = field[trusted]
        self.probe_used[trusted] = 0.0
        familiar = np.sum(field * self.last_trusted_field, axis=-1) >= np.cos(np.deg2rad(15))
        stable = np.sum(field * self.previous_field, axis=-1) >= np.cos(np.deg2rad(30 * self.dt))
        self.previous_field = field
        eligible = (usable & self.calibration_usable & (self.target == 0)
                    & (norm_score == 1) & (angle >= 32) & (angle <= 42)
                    & familiar & stable & (innovation * common_error > 0))
        self.stable_time = np.where(eligible, self.stable_time + self.dt, 0.0)
        speed = np.clip(innovation / 2.0, -slew_limit, slew_limit)
        budget = np.maximum(np.deg2rad(4) - self.probe_used, 0)
        step = np.sign(speed) * np.minimum(0.15 * self.dt * np.abs(speed), budget)
        step = np.where(self.stable_time >= 0.5, step, 0.0)
        self.probe_used += np.abs(step)
        return step

    def update(self, pose_6d, mag):
        """Return corrected wxyz poses, smoothed weights and this frame's yaw increments."""
        base = Rotation.from_quat(convert_quat_wxyz_to_xyzw(pose_6d))
        yaw_rotation = Rotation.from_euler("z", self.yaw)
        field = (yaw_rotation * base).apply(self.sensor_to_bone.apply(mag))
        norm = np.linalg.norm(field, axis=-1)
        valid = np.isfinite(field).all(axis=-1) & (norm > 0)
        unit = np.divide(field, norm[:, None], out=np.zeros_like(field), where=valid[:, None])

        self.norm_error = np.abs(norm / self.norm_ref - 1)
        norm_score = confidence(self.norm_error, 0.10, 0.25)
        angle = np.rad2deg(np.arccos(np.clip(unit @ self.field_ref, -1, 1)))
        direction_score = confidence(angle, 12, 32)
        target = (norm_score if self.use_norm else 1.0) * (
            direction_score if self.use_direction else 1.0)
        usable = valid & (np.linalg.norm(unit[:, :2], axis=-1) >= 0.1)
        target = np.where(usable & self.calibration_usable, target, 0.0)
        self.direction_error_deg = angle
        self.target = target
        gain = np.where(target < self.weight, self.attack_gain, self.recovery_gain)
        self.weight += gain * (target - self.weight)

        heading = np.arctan2(unit[:, 1], unit[:, 0])
        innovation = self.heading_ref - heading
        innovation = (innovation + np.pi) % (2 * np.pi) - np.pi
        slew_limit = np.deg2rad(12)
        # The current target caps authority immediately while the recovery state ramps up.
        step = self.dt * np.minimum(self.weight, target) * np.clip(
            innovation / 2.0, -slew_limit, slew_limit)
        if self.recovery_probe:
            common_heading = np.arctan2(self.field_ref[1], self.field_ref[0])
            common_error = (common_heading - heading + np.pi) % (2 * np.pi) - np.pi
            # 去掉本算法累计的航向修正，让稳定性检查独立于试探动作本身。
            field_6d = yaw_rotation.inv().apply(unit)
            self.probe_increment = self.probe_step(
                field_6d, angle, norm_score, usable, innovation, common_error, slew_limit)
            step += self.probe_increment
        self.yaw += step
        corrected = Rotation.from_euler("z", self.yaw) * base
        return convert_quat_xyzw_to_wxyz(corrected.as_quat()), self.weight.copy(), step
