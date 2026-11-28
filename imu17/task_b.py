"""Paired clean/disturbed comparisons for causal magnetic heading fusion."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from vqf import VQF

from hipose.data.trial_parsing.extract_xsens_mtmanager import extract_mtmanager_raw_data
from hipose.imu import imus_static_calibration
from hipose.rotations import convert_euler_to_quat, convert_quat_wxyz_to_xyzw
from imu17.magnetic_heading import MagneticHeading
from imu17.task_a import MOUNTING_DEG, PARENTS, SEGMENTS, SENSOR_ORDER, estimate, joint_errors, load_reference


VARIANTS = {
    "adaptive": {},
    "norm_only": {"use_direction": False},
    "direction_only": {"use_norm": False},
    "instant_recovery": {"recovery_seconds": 0.0},
    "fixed_weight": {"use_norm": False, "use_direction": False},
}


def inject(mag, frequency, calibration, seed, kind):
    """Inject identical IMU selection and time range for either fault type."""
    rng = np.random.default_rng(seed)
    margin_before = round(2 * frequency)
    margin_after = round(4 * frequency)
    maximum = min(round(15 * frequency), len(mag) - calibration - margin_before - margin_after)
    minimum = round(5 * frequency)
    if maximum < minimum:
        raise ValueError("Trial too short to fit calibration, disturbance and recovery")
    duration = int(rng.integers(minimum, maximum + 1))
    start = int(rng.integers(calibration + margin_before, len(mag) - duration - margin_after + 1))
    stop = start + duration
    selected = np.sort(rng.choice(mag.shape[1], int(rng.integers(2, 5)), replace=False))
    result = mag.copy()
    window = mag[start:stop, selected]
    if kind == "norm":
        strength = rng.uniform(1.6, 2.2, len(selected))
        result[start:stop, selected] = window * strength[None, :, None]
    elif kind == "direction":
        strength = rng.uniform(80, 120, len(selected))
        direction = window / np.linalg.norm(window, axis=-1, keepdims=True)
        tangent = np.cross(rng.normal(size=(len(selected), 3)), direction)
        small = np.linalg.norm(tangent, axis=-1) < 1e-8
        tangent[small] = np.cross(np.eye(3)[np.argmin(abs(direction[small]), axis=-1)],
                                  direction[small])
        tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
        angle = np.deg2rad(strength)[None, :, None]
        result[start:stop, selected] = (np.cos(angle) * window
                                       + np.sin(angle) * tangent * np.linalg.norm(window, axis=-1, keepdims=True))
    else:
        raise ValueError(f"Unknown magnetic fault: {kind}")
    return result, start, stop, selected, strength


def vqf_estimate(acc, gyr, mag, rotation, params, frequency, first):
    """Run VQF at one sample per update, including the static startup window."""
    filters = [VQF(1 / frequency, magDistRejectionEnabled=True) for _ in SEGMENTS]
    predicted = np.empty((len(acc), len(filters), 4))
    elapsed = np.empty(len(acc))
    for i, (a, g, m) in enumerate(zip(acc, gyr, mag)):
        start = perf_counter()
        # VQF expects positive specific force along world +Z at rest.
        bone_acc = rotation.apply(-a * (9.80665 / params["acc_magn"][:, None]))
        bone_gyr = rotation.apply(g - params["gyr_bias"])
        bone_mag = rotation.apply(m)
        for j, filt in enumerate(filters):
            filt.update(bone_gyr[j], bone_acc[j], bone_mag[j])
            predicted[i, j] = filt.getQuat9D()
        elapsed[i] = (perf_counter() - start) * 1000
    return predicted[first:], elapsed[first:]


def adaptive_estimate(base, mag, fusion):
    quats = np.empty_like(base)
    weights = np.empty(base.shape[:2])
    steps = np.empty_like(weights)
    elapsed = np.empty(len(base))
    for i, (pose, sample) in enumerate(zip(base, mag)):
        start = perf_counter()
        quats[i], weights[i], steps[i] = fusion.update(pose, sample)
        elapsed[i] = (perf_counter() - start) * 1000
    return quats, elapsed, weights, np.rad2deg(steps)


def scenarios(data, seeds):
    acc, gyr, mag = (data[k] for k in ("acc", "gyr", "mag"))
    frequency = data["freq"]
    first = round(5 * frequency)
    if not all(np.isfinite(values).all() for values in (acc, gyr, mag)):
        raise ValueError("Non-finite IMU values")
    if np.any(np.linalg.norm(mag, axis=-1) == 0):
        raise ValueError("Zero magnetic vector in experiment data")
    mounting = convert_euler_to_quat(np.deg2rad(MOUNTING_DEG), seq="XYZ")
    params = imus_static_calibration(acc[:first], gyr[:first], mag[:first], mounting, "static")
    rotation = Rotation.from_quat(convert_quat_wxyz_to_xyzw(params["s2s_offset"])).inv()
    q6, t6 = estimate(acc, gyr, None, frequency, first)

    inputs = [("clean", None, mag, 0, 0, [], [])]
    for seed in seeds:
        for kind in ("norm", "direction"):
            inputs.append((kind, seed, *inject(mag, frequency, first, seed, kind)))
    runs = []
    for kind, seed, disturbed, start, stop, selected, strength in inputs:
        print(f"  {kind} seed={seed} start={start} stop={stop} IMUs={list(selected)}", flush=True)
        outputs = {
            "6D": (q6, t6),
            "9D": estimate(acc, gyr, disturbed, frequency, first),
            "VQF": vqf_estimate(acc, gyr, disturbed, rotation, params, frequency, first),
        }
        traces = {}
        for name, options in VARIANTS.items():
            fusion = MagneticHeading(mag[:first], rotation, frequency, **options)
            q, elapsed, weight, step = adaptive_estimate(q6, disturbed[first:], fusion)
            outputs[name] = (q, elapsed + t6)
            traces[name] = (weight, step)
        runs.append((kind, seed, start, stop, selected, strength, outputs, traces))
    return first, runs


def statistics(path, columns, groups):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns + ["method", "joint_samples", "mean_deg", "p95_deg", "mean_improvement_vs_9D_pct"])
        for group, methods in groups.items():
            baseline = np.concatenate(methods["9D"]).mean()
            for method, chunks in methods.items():
                samples = np.concatenate(chunks)
                mean = samples.mean()
                improvement = 100 * (baseline - mean) / baseline if baseline > 0 else np.nan
                writer.writerow([*group, method, len(samples), mean, np.percentile(samples, 95), improvement])


def evaluate_trial(trial, output, seeds, detailed, pooled, timings, manifest):
    data = extract_mtmanager_raw_data(str(trial), sensor_order=SENSOR_ORDER)
    first, runs = scenarios(data, seeds)
    reference = load_reference(trial, data, first)
    n = len(reference)
    for kind, seed, start, stop, selected, strength, outputs, traces in runs:
        if kind == "clean":
            phases = {"clean": slice(0, n)}
            scopes = {"all": slice(None)}
        else:
            on, off = start - first, stop - first
            recovery_frames = round(4 * data["freq"])
            if off + recovery_frames > n:
                raise ValueError(f"{trial}: paired reference does not cover the recovery window")
            phases = {"before": slice(0, on), "during": slice(on, off),
                      "recovery_4s": slice(off, off + recovery_frames)}
            changed = np.isin(np.arange(len(SEGMENTS)), selected)
            scopes = {"all": slice(None), "affected": changed[1:] | changed[PARENTS]}
            manifest.append(dict(trial=trial.name, kind=kind, seed=seed,
                                 start_frame=start, stop_frame_exclusive=stop,
                                 time_s=start / data["freq"], duration_s=(stop-start) / data["freq"],
                                 imu_indices=selected.tolist(),
                                 imu_names=[SEGMENTS[i] for i in selected],
                                 imu_serials=[SENSOR_ORDER[i] for i in selected],
                                 strength=strength.tolist()))
        arrays = dict(time_s=np.arange(first, first+n) / data["freq"],
                      start_frame=start, stop_frame_exclusive=stop, imu_indices=selected)
        for method, (q, t) in outputs.items():
            errors = joint_errors(q[:n], reference)
            if not np.isfinite(errors).all():
                raise ValueError(f"{trial}: nonfinite errors for {method}")
            arrays[f"error_{method}"] = errors
            timings[method].append(t[:n])
            for phase, frames in phases.items():
                for scope, joints in scopes.items():
                    values = errors[frames, joints].ravel()
                    detailed[(trial.name, kind, seed, phase, scope)][method].append(values)
                    pooled[(kind, phase, scope)][method].append(values)
        for method, (weights, steps) in traces.items():
            arrays[f"weight_{method}"] = weights[:n]
            arrays[f"heading_step_deg_{method}"] = steps[:n]
        np.savez_compressed(output / f"{trial.name}_{kind}_{seed}.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 91])
    parser.add_argument("--output", type=Path, default=Path("outputs/task_b"))
    args = parser.parse_args()
    if len({p.name for p in args.trials}) != len(args.trials) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Trial names and seeds must be unique")
    args.output.mkdir(parents=True, exist_ok=True)
    detailed = defaultdict(lambda: defaultdict(list))
    pooled = defaultdict(lambda: defaultdict(list))
    timings = defaultdict(list)
    manifest = []
    for trial in args.trials:
        print(trial.name, flush=True)
        evaluate_trial(trial, args.output, args.seeds, detailed, pooled, timings, manifest)
    statistics(args.output / "per_run.csv", ["trial", "kind", "seed", "phase", "scope"], detailed)
    statistics(args.output / "pooled.csv", ["kind", "phase", "scope"], pooled)
    (args.output / "injections.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output / "timing.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "frames", "mean_ms", "p95_ms", "frames_per_second"])
        for method, chunks in timings.items():
            values = np.concatenate(chunks)
            writer.writerow([method, len(values), values.mean(), np.percentile(values, 95), 1000 / values.mean()])


if __name__ == "__main__":
    main()
