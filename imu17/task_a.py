"""Run HIPose Madgwick baselines and score local rotations offline."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from hipose.api.fusion_filter import InertialPoseFusionFilter
from hipose.data.dataset_parsing.parse_cip_mtwawinda_dataset import sensorID_to_segmentName
from hipose.data.trial_parsing.extract_xsens_analyse import extract_xsens_analyse_data
from hipose.data.trial_parsing.extract_xsens_mtmanager import extract_mtmanager_raw_data
from hipose.rotations import convert_euler_to_quat, convert_quat_wxyz_to_xyzw
from hipose.skeleton import SkeletonMTwAwinda, map_segs_xsens2mtwawinda
from hipose.skeleton.skeletons.mtwawinda import mtwawinda_segment_names


SEGMENTS = mtwawinda_segment_names
SENSOR_ORDER = [next(serial for serial, name in sensorID_to_segmentName.items()
                     if name == segment) for segment in SEGMENTS]
# Parent indices in the 17 measured segments. Pelvis has no parent.
PARENTS = [0, 1, 1, 3, 4, 5, 1, 7, 8, 9, 0, 11, 12, 0, 14, 15]
# HIPose extract_mtwawinda_data default mounting angles, in the same order.
MOUNTING_DEG = [
    [0, 90, 0], [0, 90, 180], [0, 90, 0],
    [90, 0, -90], [0, 90, -90], [0, 90, -90], [0, 90, -90],
    [90, 0, -90], [0, 90, 90], [0, 90, 90], [0, 90, 90],
    [0, 90, -90], [45, 90, 90], [0, -30, 180],
    [0, 90, 90], [-45, 90, -90], [0, -30, 180],
]


def estimate(acc, gyr, mag, frequency, calibration_frames):
    """Estimate NWU segment quaternions. mag=None selects strict 6D."""
    fusion = InertialPoseFusionFilter(
        num_imus=len(SEGMENTS), ignore_mag=mag is None,
        fusion_filter_alg="madgwick", s2s_calib_method="static",
        default_data_freq=frequency, magn_reject_thresholds=(0.0, np.inf),
    )
    calibration = fusion.compute_imus_calibration(
        acc[:calibration_frames], gyr[:calibration_frames],
        None if mag is None else mag[:calibration_frames],
        manual_s2s_alignment=convert_euler_to_quat(np.deg2rad(MOUNTING_DEG), seq="XYZ"),
    )
    if mag is None:
        # HIPose normalizes its placeholder zero magnetometer even in 6D.
        calibration["mag_magn"].fill(1.0)

    predicted = []
    elapsed_ms = []
    for idx in range(calibration_frames, len(acc)):
        start = perf_counter()
        predicted.append(fusion.update(acc[idx], gyr[idx], None if mag is None else mag[idx]))
        elapsed_ms.append((perf_counter() - start) * 1000)
    return np.stack(predicted), np.asarray(elapsed_ms)


def local_rotations(quats):
    shape = quats.shape[:2]
    indices = convert_quat_wxyz_to_xyzw(quats).reshape(-1, 4)
    matrices = Rotation.from_quat(indices).as_matrix().reshape(*shape, 3, 3)
    return matrices[:, PARENTS].swapaxes(-1, -2) @ matrices[:, 1:]


def joint_errors(predicted, reference):
    delta = local_rotations(reference).swapaxes(-1, -2) @ local_rotations(predicted)
    angle = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()
    return np.rad2deg(angle.reshape(-1, len(PARENTS)))


def load_reference(trial, data, calibration_frames):
    """Read the synchronized evaluation-only reference in N-pose coordinates."""
    xsens = extract_xsens_analyse_data(
        str(trial), resample_freq=data["freq"], ref_angles="npose",
        reset_orientation=False, reset_position=False, add_g_vec=False,
    )
    end = min(len(data["acc"]), len(xsens["segments_quat"]))
    if end <= calibration_frames:
        raise ValueError(f"{trial}: no paired motion frames")
    # CIP's paired exports share the first sample; retain the common prefix.
    np.testing.assert_allclose(data["timestamps"][:end], xsens["timestamps"][:end])
    return map_segs_xsens2mtwawinda(xsens["segments_quat"][calibration_frames:end])


def run_trial(trial, output, calibration_seconds):
    data = extract_mtmanager_raw_data(str(trial), sensor_order=SENSOR_ORDER)
    acc, gyr, mag = (data[key] for key in ("acc", "gyr", "mag"))
    frequency = data["freq"]
    calibration_frames = round(calibration_seconds * frequency)
    if not 0 < calibration_frames < len(acc):
        raise ValueError(f"{trial}: calibration window must leave motion frames")
    if not all(np.isfinite(values).all() for values in (acc, gyr, mag)):
        raise ValueError(f"{trial}: non-finite raw IMU data")
    if np.any(np.linalg.norm(mag, axis=-1) == 0):
        raise ValueError(f"{trial}: zero magnetic vector in 9D input")

    predictions = {
        "6D": estimate(acc, gyr, None, frequency, calibration_frames),
        "9D": estimate(acc, gyr, mag, frequency, calibration_frames),
    }
    skeleton = SkeletonMTwAwinda(ref_angles="npose")
    # Reference is loaded only after both estimates have finished.
    reference = load_reference(trial, data, calibration_frames)
    frames = len(reference)
    end = calibration_frames + frames
    results = {}
    arrays = dict(time_s=data["timestamps"][calibration_frames:end], frequency_hz=frequency,
                  calibration_frames=calibration_frames, sensor_order=SENSOR_ORDER,
                  joint_names=skeleton.joint_names, edges=np.column_stack(
                      [skeleton.seg_start_pt, skeleton.seg_end_pt]),
                  evaluated_joints=SEGMENTS[1:])
    for mode, (quats, elapsed_ms) in predictions.items():
        quats = quats[:frames]
        points = np.stack([skeleton.compute_skeleton_kpts_from_seg_orient(q) for q in quats])
        errors = joint_errors(quats, reference)
        if not np.isfinite(points).all() or not np.isfinite(errors).all():
            raise ValueError(f"{trial}: invalid skeleton or error values")
        results[mode] = (errors, elapsed_ms[:frames])
        arrays.update({f"quats_{mode}": quats, f"keypoints_{mode}": points,
                       f"errors_deg_{mode}": errors, f"update_ms_{mode}": elapsed_ms[:frames]})
    np.savez_compressed(output / f"{trial.name}.npz", **arrays)
    return results


def write_summary(path, runs):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["trial", "mode", "joint", "frames", "mean_deg", "p95_deg",
                         "mean_update_ms", "p95_update_ms", "updates_per_second"])
        for trial, results in runs.items():
            for mode, (errors, elapsed) in results.items():
                timing = (elapsed.mean(), np.percentile(elapsed, 95), 1000 / elapsed.mean())
                writer.writerow([trial, mode, "all", len(errors), errors.mean(),
                                 np.percentile(errors, 95), *timing])
                for name, joint in zip(SEGMENTS[1:], errors.T):
                    writer.writerow([trial, mode, name, len(joint), joint.mean(),
                                     np.percentile(joint, 95), "", "", ""])
                print(f"{trial} {mode} frames={len(errors)} "
                      f"mean={errors.mean():.3f} deg p95={np.percentile(errors, 95):.3f} deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+", help="Paired CIP MTwAwinda directories")
    parser.add_argument("--output", type=Path, default=Path("outputs/task_a"))
    parser.add_argument("--calibration-seconds", type=float, default=5.0)
    args = parser.parse_args()
    names = {trial.name for trial in args.trials}
    if len(names) != len(args.trials) or "pooled" in names:
        parser.error("trial directory names must be unique and cannot be 'pooled'")
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {trial.name: run_trial(trial, args.output, args.calibration_seconds)
            for trial in args.trials}
    runs["pooled"] = {
        mode: tuple(np.concatenate(parts) for parts in
                    zip(*(result[mode] for result in runs.values())))
        for mode in ("6D", "9D")
    }
    write_summary(args.output / "summary.csv", runs)


if __name__ == "__main__":
    main()
