"""Test causal foot contacts on a full MTwAwinda skeleton and PyShoe."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from ahrs.common.orientation import acc2q
from scipy.constants import g
from scipy.io import loadmat
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
from vqf import VQF

from hipose.data.trial_parsing.extract_xsens_analyse import extract_xsens_analyse_raw_data
from hipose.data.trial_parsing.extract_xsens_mtmanager import extract_mtmanager_raw_data
from hipose.imu import imus_static_calibration
from hipose.rotations import convert_euler_to_quat, convert_quat_wxyz_to_xyzw, quat_mult
from hipose.skeleton import SkeletonMTwAwinda, map_segs_xsens2mtwawinda
from imu17.foot_contact import anchor_root, integrate, support_mask
from imu17.task_a import MOUNTING_DEG, SEGMENTS, SENSOR_ORDER, estimate


FEET = [SEGMENTS.index("right_foot"), SEGMENTS.index("left_foot")]
CONTACT_EXIT_SCALE = 0.85 / 0.65
SUPPORT_COLUMNS = "reference_still_samples,detected_still_samples,reference_moving_samples,locked_moving_samples"


def rotation_wxyz(q):
    return Rotation.from_quat(convert_quat_wxyz_to_xyzw(q))


def horizontal_angle(vector):
    return np.arctan2(vector[..., 1], vector[..., 0])


def cip_estimate(data, calibration_seconds, level_ground=False, gap_damping=False, hysteresis=False,
                 coast_xy=False, *, coast_seconds=0.15, foot_zupt=False, refine_contact=False):
    acc, gyr = data["acc"], data["gyr"]
    frequency = data["freq"]
    dt = 1 / frequency
    first = round(calibration_seconds * frequency)
    if not 0 < first < len(acc):
        raise ValueError("Calibration duration must leave evaluation frames")
    if not (np.isfinite(acc).all() and np.isfinite(gyr).all()):
        raise ValueError("CIP acceleration and gyroscope data must be finite")
    start = perf_counter()
    quats, _ = estimate(acc, gyr, None, frequency, first)
    mounting = convert_euler_to_quat(np.deg2rad(MOUNTING_DEG), seq="XYZ")
    calibration = imus_static_calibration(
        acc[:first], gyr[:first], np.zeros_like(acc[:first]), mounting, "static")
    skeleton = SkeletonMTwAwinda(ref_angles="npose")
    keypoints = np.stack([skeleton.compute_skeleton_kpts_from_seg_orient(q) for q in quats])
    pelvis_acc = rotation_wxyz(calibration["s2s_offset"][0]).inv().apply(acc[first:, 0])
    pelvis_acc *= g / calibration["acc_magn"][0]
    free_acc = rotation_wxyz(quats[:, 0]).apply(pelvis_acc) + [0, 0, g]
    feet_acc = acc[:, FEET] * (g / calibration["acc_magn"][FEET])[None, :, None]
    feet_gyr = gyr[:, FEET] - calibration["gyr_bias"][FEET]
    contact = support_mask(feet_acc, feet_gyr, frequency)[first:]
    root_free = integrate(free_acc, dt)
    root_contact, active = anchor_root(free_acc, keypoints[:, FEET], contact, dt)
    level = {}
    ankle_z = None
    if level_ground or gap_damping or foot_zupt:
        # Derive ankle heights from the static calibration window alone. Match the 6D
        # startup's gravity-based tilt initialization and the NED-to-NWU conversion.
        static_acc = rotation_wxyz(calibration["s2s_offset"]).inv().apply(acc[:first].mean(axis=0))
        static_quats = quat_mult(convert_euler_to_quat([np.pi, 0, 0], seq="XYZ"),
                                np.stack([acc2q(vector) for vector in static_acc]))
        initial_feet = skeleton.compute_skeleton_kpts_from_seg_orient(static_quats)[FEET]
    if level_ground or gap_damping:
        ankle_z = initial_feet[:, 2]
        root_level, _ = anchor_root(free_acc, keypoints[:, FEET], contact, dt, ankle_z)
        level = dict(root_level=root_level, level_ankle_z=ankle_z)
        if gap_damping:
            level["root_damped"], _ = anchor_root(
                free_acc, keypoints[:, FEET], contact, dt, ankle_z, gap_damping=True)
    if hysteresis or refine_contact:
        contact_hysteresis = support_mask(
            feet_acc, feet_gyr, frequency, exit_scale=CONTACT_EXIT_SCALE)[first:]
        level["contact_hysteresis"] = contact_hysteresis
    if hysteresis:
        root_hysteresis, active_hysteresis = anchor_root(
            free_acc, keypoints[:, FEET], contact_hysteresis, dt, ankle_z, gap_damping=gap_damping)
        level.update(active_hysteresis=active_hysteresis, root_hysteresis=root_hysteresis)
    if coast_xy:
        root_coast, _ = anchor_root(free_acc, keypoints[:, FEET], contact, dt,
                                    coast_xy=True, coast_seconds=coast_seconds)
        level.update(root_coast=root_coast, coast_seconds=coast_seconds)
    if refine_contact:
        for mode, support, velocity_seconds in (
                ("coast_hysteresis", contact_hysteresis, 0.0),
                ("coast_window", contact, 0.10),
                ("coast_refined", contact_hysteresis, 0.10)):
            root, active_refined = anchor_root(free_acc, keypoints[:, FEET], support, dt, coast_xy=True,
                                               coast_seconds=coast_seconds, gap_velocity_seconds=velocity_seconds)
            level[f"root_{mode}"] = root
            level[f"active_{mode}"] = active_refined
    if foot_zupt:
        bone_from_sensor = rotation_wxyz(calibration["s2s_offset"][FEET]).inv()
        bone_acc = np.einsum("fij,tfj->tfi", bone_from_sensor.as_matrix(), feet_acc[first:])
        foot_rotations = rotation_wxyz(quats[:, FEET].reshape(-1, 4))
        foot_acc = foot_rotations.apply(bone_acc.reshape(-1, 3)).reshape(bone_acc.shape) + [0, 0, g]
        for mode, zero_velocity in (("foot_free", None), ("zupt", contact)):
            positions = np.stack([
                integrate(foot_acc[:, side], dt, None if zero_velocity is None else zero_velocity[:, side])
                for side in range(len(FEET))
            ], axis=1) + initial_feet
            root, _ = anchor_root(free_acc, keypoints[:, FEET], contact, dt, coast_xy=coast_xy,
                                  coast_seconds=coast_seconds, foot_positions=positions)
            level[f"root_{mode}"] = root
            level[f"{mode}_foot_positions"] = positions
    ms = (perf_counter() - start) * 1000 / len(quats)
    return dict(first=first, frequency=frequency, seconds=np.arange(len(quats))*dt,
                pelvis_quat=quats[:, 0], contact=contact, active=active, keypoints=keypoints,
                edges=np.column_stack([skeleton.seg_start_pt, skeleton.seg_end_pt]),
                root_free=root_free, root_fixed=np.zeros_like(root_free),
                root_contact=root_contact, processing_ms=ms, **level)


def reference_speed(points, frequency):
    # Offline labels only. A centered 0.15 s filter limits derivative noise.
    window = min(round(frequency * 0.075) * 2 + 1, (len(points) - 1) // 2 * 2 + 1)
    velocity = savgol_filter(points, window, 2, deriv=1, delta=1/frequency, axis=0)
    return np.linalg.norm(velocity, axis=-1)


def rms_error(predicted, reference, mask, dimensions):
    return np.sqrt(np.mean(np.sum((predicted[mask, :dimensions] - reference[mask, :dimensions])**2, axis=-1)))


def support_counts(contact, speed):
    """Offline agreement with low-speed and clearly moving reference frames."""
    still = speed < 0.12
    moving = speed >= 0.30
    return [int(still.sum()), int((contact & still).sum()),
            int(moving.sum()), int((contact & moving).sum())]


def evaluate_cip(trial, output, calibration_seconds, level_ground=False, gap_damping=False,
                 hysteresis=False, coast_xy=False, *, coast_seconds=0.15, foot_zupt=False, refine_contact=False):
    data = extract_mtmanager_raw_data(str(trial), sensor_order=SENSOR_ORDER)
    motion = cip_estimate(data, calibration_seconds, level_ground, gap_damping, hysteresis,
                          coast_xy, coast_seconds=coast_seconds, foot_zupt=foot_zupt, refine_contact=refine_contact)
    # No reference position or label enters cip_estimate.
    reference = extract_xsens_analyse_raw_data(str(trial))
    first, frequency = motion["first"], motion["frequency"]
    end = min(len(data["acc"]), len(reference["segments_pos"]))
    n = end - first
    if n < 3:
        raise ValueError(f"{trial} has fewer than three paired frames after calibration")
    np.testing.assert_allclose(data["timestamps"][:end], reference["timestamps"][:end])
    positions = map_segs_xsens2mtwawinda(reference["segments_pos"][first:end])
    root_ref = positions[:, 0] - positions[0, 0]
    forward = [1, 0, 0]
    ref_forward = rotation_wxyz(reference["segments_quat"][first:end, 0]).apply(forward)
    pred_forward = rotation_wxyz(motion["pelvis_quat"][0]).apply(forward)
    yaw = horizontal_angle(ref_forward[0]) - horizontal_angle(pred_forward)
    alignment = Rotation.from_euler("z", yaw)
    root_speed = reference_speed(positions[:, 0, :2], frequency)
    foot_speed = reference_speed(positions[:, FEET, :], frequency)
    support_ref = foot_speed < 0.12
    heading = np.unwrap(horizontal_angle(ref_forward))
    yaw_speed = np.abs(np.rad2deg(np.gradient(heading) * frequency))
    stationary = (root_speed < 0.10) & support_ref.all(axis=1)
    straight = (root_speed > 0.35) & (yaw_speed < 20)
    turning = (root_speed > 0.20) & (yaw_speed > 35)
    scenes = {"all": np.ones(n, dtype=bool), "stationary": stationary,
              "straight": straight, "turning": turning}
    rows = []
    fps = 1 / (motion["processing_ms"] / 1000)
    motion.update(root_ref=root_ref, keypoints_ref=positions - positions[0, 0],
                  support_ref=support_ref, foot_speed_ref=foot_speed,
                  evaluation_yaw_rad=yaw,
                  stationary=stationary, straight=straight, turning=turning)
    modes = [mode for mode in ("free", "fixed", "contact", "level", "damped", "hysteresis", "coast",
                               "foot_free", "zupt", "coast_hysteresis", "coast_window", "coast_refined")
             if f"root_{mode}" in motion]
    for mode in modes:
        root = motion[f"root_{mode}"][:n]
        aligned = alignment.apply(root)
        motion[f"aligned_{mode}"] = aligned
        foot = motion["keypoints"][:n, FEET] + root[:, None, :]
        speed = np.linalg.norm(np.diff(foot[:, :, :2], axis=0), axis=-1) * frequency * 100
        contact_key = "contact_hysteresis" if mode in ("hysteresis", "coast_hysteresis", "coast_refined") else "contact"
        active_key = f"active_{mode}" if f"active_{mode}" in motion else "active"
        for scene, frames in scenes.items():
            if not np.any(frames):
                continue
            mask = (support_ref[1:] & support_ref[:-1] & frames[1:, None] & frames[:-1, None])
            samples = speed[mask]
            rmse = rms_error(aligned, root_ref, frames, 2)
            z_error = np.abs(aligned[frames, 2] - root_ref[frames, 2])
            z_rmse = np.sqrt(np.mean(z_error**2))
            rows.append([trial.name, scene, mode, int(frames.sum()), len(samples),
                         samples.mean() if len(samples) else "",
                         np.percentile(samples, 95) if len(samples) else "", rmse,
                         rms_error(aligned, root_ref, frames, 3),
                         np.linalg.norm(aligned[-1, :2] - root_ref[-1, :2]) if scene == "all" else "",
                         motion[contact_key][:n][frames].mean(),
                         (motion[active_key][:n][frames] >= 0).mean(), motion["processing_ms"], fps,
                         z_rmse, np.percentile(z_error, 95), z_error.max(),
                         *support_counts(motion[contact_key][:n][frames], foot_speed[frames])])
    np.savez_compressed(output / f"{trial.name}.npz", **motion)
    return rows


def evaluate_pyshoe(path, output, hysteresis=False, *, comparison_window=None):
    data = loadmat(path, variable_names=["imu", "ts", "gt"])
    imu = data["imu"]
    t = data["ts"].ravel()
    reference = data["gt"][:, :3]
    if len(t) < 3 or imu.shape != (len(t), 6) or reference.shape != (len(t), 3):
        raise ValueError(f"{path}: time, IMU and reference dimensions do not match")
    intervals = np.diff(t)
    if not (np.isfinite(imu).all() and np.isfinite(reference).all()
            and np.isfinite(intervals).all() and np.all(intervals > 0)):
        raise ValueError(f"{path}: expected finite measurements and increasing timestamps")
    dt = np.median(intervals)
    frequency = 1 / dt
    gravity = 9.8029
    # PyShoe uses negative vertical acceleration at rest. Feed positive specific force to VQF.
    acc, gyr = imu[:, :3], imu[:, 3:6]
    contact = support_mask(acc, gyr, frequency, gravity=gravity)
    filt = VQF(dt)
    result = filt.updateBatch(np.ascontiguousarray(gyr), np.ascontiguousarray(-acc))
    free_acc = rotation_wxyz(result["quat6D"]).apply(acc) + [0, 0, gravity]
    free = integrate(free_acc, dt)
    zupt = integrate(free_acc, dt, contact)
    relative = reference - reference[0]
    # Resolve arbitrary 6D yaw once using the first 0.35 m of reference travel, offline.
    travelled = np.flatnonzero(np.linalg.norm(relative[:, :2], axis=-1) >= 0.35)
    if not len(travelled):
        raise ValueError(f"{path}: not enough initial travel to align heading")
    index = travelled[0]
    yaw = horizontal_angle(relative[index]) - horizontal_angle(zupt[index])
    alignment = Rotation.from_euler("z", yaw)
    modes = {"free": (free, contact), "zupt": (zupt, contact)}
    extra = {}
    if comparison_window is not None:
        contact_window = support_mask(acc, gyr, frequency, gravity=gravity,
                                      window_seconds=comparison_window)
        modes["zupt_window"] = (integrate(free_acc, dt, contact_window), contact_window)
        extra.update(contact_window=contact_window, window_seconds=comparison_window)
    if hysteresis:
        contact_hysteresis = support_mask(acc, gyr, frequency, gravity=gravity,
                                          exit_scale=CONTACT_EXIT_SCALE)
        root_hysteresis = integrate(free_acc, dt, contact_hysteresis)
        modes["hysteresis"] = (root_hysteresis, contact_hysteresis)
        extra["contact_hysteresis"] = contact_hysteresis
    aligned = {mode: alignment.apply(points) for mode, (points, _) in modes.items()}
    mask = np.ones(len(t), dtype=bool)
    foot_speed = reference_speed(relative, frequency)
    optical_stance = foot_speed < 0.12
    stance_pairs = optical_stance[1:] & optical_stance[:-1]
    np.savez_compressed(output / f"{path.stem}.npz", seconds=t-t[0], reference=relative,
                        contact=contact, optical_stance=optical_stance,
                        alignment_index=index, foot_speed_ref=foot_speed, **aligned, **extra)
    rows = []
    for mode, (_, detected) in modes.items():
        points = aligned[mode]
        rows.append([path.stem, mode, len(t), detected.mean(), index,
                     rms_error(points, relative, mask, 2), rms_error(points, relative, mask, 3),
                     np.linalg.norm(points[-1, :2] - relative[-1, :2]), int(stance_pairs.sum()),
                     (np.linalg.norm(np.diff(points[:, :2], axis=0)[stance_pairs], axis=-1).mean()
                      * frequency * 100 if np.any(stance_pairs) else ""),
                     *support_counts(detected, foot_speed)])
    return rows


def write_rows(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="*", type=Path)
    parser.add_argument("--pyshoe", nargs="*", type=Path, default=[])
    parser.add_argument("--pyshoe-window", type=float, help="Add a PyShoe ZUPT detector window comparison in seconds")
    parser.add_argument("--calibration-seconds", type=float, default=5.0)
    parser.add_argument("--level-ground", action="store_true",
                        help="Also compare ankle-height feedback on known level-ground CIP trials")
    parser.add_argument("--gap-damping", action="store_true",
                        help="Compare level-ground feedback with and without vertical gap damping")
    parser.add_argument("--hysteresis", action="store_true",
                        help="Add a support detector comparison with a wider exit threshold")
    parser.add_argument("--coast-xy", action="store_true",
                        help="Compare constant horizontal velocity during short support gaps")
    parser.add_argument("--foot-zupt", action="store_true",
                        help="Compare pelvis trajectories inferred from foot integration with and without ZUPT")
    parser.add_argument("--refine-contact", action="store_true",
                        help="Compare hysteresis and trailing stance velocity for XY coasting")
    parser.add_argument("--coast-seconds", type=float, default=0.15,
                        help="Duration of the constant-velocity window with --coast-xy (default: 0.15)")
    parser.add_argument("--output", type=Path, default=Path("outputs/task_c"))
    args = parser.parse_args()
    if not (args.trials or args.pyshoe):
        parser.error("provide CIP trial directories or --pyshoe MAT files")
    if args.pyshoe_window is not None and (not args.pyshoe or not np.isfinite(args.pyshoe_window)
                                          or args.pyshoe_window <= 0):
        parser.error("--pyshoe-window requires PyShoe trials and a finite positive duration")
    if args.refine_contact and (not args.coast_xy or not args.trials):
        parser.error("--refine-contact requires CIP trials and --coast-xy")
    if args.coast_xy and (not np.isfinite(args.coast_seconds) or args.coast_seconds <= 0):
        parser.error("--coast-seconds must be finite and positive")
    names = [trial.name for trial in args.trials] + [file.stem for file in args.pyshoe]
    if len(set(names)) != len(names):
        parser.error("trial names must be unique")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.trials:
        rows = []
        for trial in args.trials:
            print(f"CIP {trial.name}", flush=True)
            rows.extend(evaluate_cip(trial, args.output, args.calibration_seconds,
                                     args.level_ground, args.gap_damping, args.hysteresis, args.coast_xy,
                                     coast_seconds=args.coast_seconds, foot_zupt=args.foot_zupt,
                                     refine_contact=args.refine_contact))
        write_rows(args.output / "cip.csv",
                   "trial,scene,mode,frames,stance_foot_samples,slip_mean_cm_s,slip_p95_cm_s,"
                   "root_xy_rmse_m,root_xyz_rmse_m,root_endpoint_xy_m,foot_contact_fraction,"
                   "any_anchor_fraction,processing_ms,frames_per_second,"
                   "root_z_rmse_m,root_z_p95_m,root_z_peak_m," + SUPPORT_COLUMNS, rows)
    if args.pyshoe:
        rows = [row for file in args.pyshoe for row in evaluate_pyshoe(
            file, args.output, args.hysteresis, comparison_window=args.pyshoe_window)]
        write_rows(args.output / "pyshoe.csv",
                   "trial,mode,frames,contact_fraction,alignment_index,foot_xy_rmse_m,"
                   "foot_xyz_rmse_m,foot_endpoint_xy_m,optical_stance_samples,slip_mean_cm_s,"
                   + SUPPORT_COLUMNS, rows)


if __name__ == "__main__":
    main()
