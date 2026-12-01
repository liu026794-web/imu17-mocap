"""Paired clean/disturbed comparisons for causal magnetic heading fusion."""

# 阅读顺序：从文件底部 main() 进入，跟着 evaluate_trial() 看一个试次。
# scenarios() 负责制造干扰和跑姿态算法，之后才读取参考姿态做离线评分。

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import imufusion
import numpy as np
from scipy.spatial.transform import Rotation
from vqf import VQF

from hipose.data.trial_parsing.extract_xsens_mtmanager import extract_mtmanager_raw_data
from hipose.imu import imus_static_calibration
from hipose.rotations import convert_euler_to_quat, convert_quat_wxyz_to_xyzw
from imu17.magnetic_heading import MagneticHeading
from imu17.task_a import MOUNTING_DEG, PARENTS, SEGMENTS, SENSOR_ORDER, estimate, joint_errors, load_reference


# 自研算法的完整版本和四种消融。消融就是关掉某个机制，观察结果怎样变化。
# 空字典表示使用 MagneticHeading 的默认配置，也就是模长、方向和渐进恢复都开启。
VARIANTS = {
    "adaptive": {},
    "adaptive_local_ref": {"local_heading_reference": True},
    "adaptive_fast_recovery": {"local_heading_reference": True, "recovery_seconds": 0.5},
    "adaptive_recovery_probe": {"local_heading_reference": True, "recovery_probe": True},
    "norm_only": {"use_direction": False},
    "direction_only": {"use_norm": False},
    "instant_recovery": {"recovery_seconds": 0.0},  # 去掉权重回升的平滑过程
    "fixed_weight": {"use_norm": False, "use_direction": False},  # 去掉两项可信度门控，仍检查测量是否可用
}


def inject(mag, frequency, calibration, seed, kind, imu_indices=None):
    """Inject identical IMU selection and time range for either fault type."""
    # mag 的形状是 (总帧数, IMU 数, 3)，最后一维是磁场 XYZ。
    # calibration 是已留给静态标定的帧数。频率乘秒数，可以换算成帧数。
    rng = np.random.default_rng(seed)
    margin_before = round(2 * frequency)
    margin_after = round(4 * frequency)
    # 标定段不受干扰。标定之后预留至少 2 秒观察干扰前的表现，
    # 干扰结束后再留至少 4 秒观察恢复。短试次可能放不下 15 秒的扰动。
    maximum = min(round(15 * frequency), len(mag) - calibration - margin_before - margin_after)
    minimum = round(5 * frequency)
    if maximum < minimum:
        raise ValueError("Trial too short to fit calibration, disturbance and recovery")
    # integers 的上界不含在内，所以加 1 让最后一个合法值也能取到。
    # 实际修改 [start, stop)，即包含 start 帧，不包含 stop 帧。
    duration = int(rng.integers(minimum, maximum + 1))
    start = int(rng.integers(calibration + margin_before, len(mag) - duration - margin_after + 1))
    stop = start + duration
    # 抽 2、3 或 4 颗不同的 IMU。抽帧和抽 IMU 都在 kind 分支之前，
    # 所以同一试次、同一 seed 下两种干扰用的是同一批 IMU 和同一时间段。
    selected = np.sort(rng.choice(mag.shape[1], int(rng.integers(2, 5)), replace=False))
    # 指定 IMU 时仍保留上面的随机抽取，避免改变后续随机数的起点。
    if imu_indices is not None:
        selected = imu_indices
    # 只修改副本 result。window 形状是 (干扰帧数, 选中的 IMU 数, 3)。
    result = mag.copy()
    window = mag[start:stop, selected]
    if kind == "norm":
        # 给每颗被选中的 IMU 抽一个固定倍数，三个轴一起乘。
        # 例如 [3, 4, 0] 乘 2 得 [6, 8, 0]，长度加倍，方向不变。
        # None 增加维度，形状变为 (1, 选中的 IMU 数, 1)，便于跨帧和 XYZ 相乘。
        strength = rng.uniform(1.6, 2.2, len(selected))
        result[start:stop, selected] = window * strength[None, :, None]
    elif kind == "direction":
        # 每颗被选中的 IMU 抽一个固定偏转角。原向量除以模长，
        # 得到长度为 1 的原方向，再用叉乘构造与它垂直的方向。
        strength = rng.uniform(80, 120, len(selected))
        direction = window / np.linalg.norm(window, axis=-1, keepdims=True)
        tangent = np.cross(rng.normal(size=(len(selected), 3)), direction)
        # 随机辅助向量若恰好近似平行，叉乘会接近 0。
        # 此时选原方向绝对分量最小的坐标轴重新叉乘，避免归一化时除以近零值。
        small = np.linalg.norm(tangent, axis=-1) < 1e-8
        tangent[small] = np.cross(np.eye(3)[np.argmin(abs(direction[small]), axis=-1)],
                                  direction[small])
        tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
        # 角度转成弧度。用 cos 和 sin 混合两个互相垂直的单位方向，
        # 再乘回原模长。这样新向量偏转指定角度，长度保持不变。
        angle = np.deg2rad(strength)[None, :, None]
        result[start:stop, selected] = (np.cos(angle) * window
                                       + np.sin(angle) * tangent * np.linalg.norm(window, axis=-1, keepdims=True))
    else:
        raise ValueError(f"Unknown magnetic fault: {kind}")
    # 返回整段副本和注入记录。strength 在两种分支中分别表示倍数和角度。
    return result, start, stop, selected, strength


def vqf_estimate(acc, gyr, mag, rotation, params, frequency, first):
    """Run VQF at one sample per update, including the static startup window."""
    # VQF 是已有的抗磁干扰对照方法。每颗 IMU 一个滤波器，1 / frequency 是采样间隔。
    filters = [VQF(1 / frequency, magDistRejectionEnabled=True) for _ in SEGMENTS]
    predicted = np.empty((len(acc), len(filters), 4))
    elapsed = np.empty(len(acc))
    for i, (a, g, m) in enumerate(zip(acc, gyr, mag)):
        start = perf_counter()
        # 加速度按 VQF 所需符号和重力尺度处理，角速度先减掉零偏。
        # rotation 将三类读数从传感器轴转到骨段轴。
        bone_acc = rotation.apply(-a * (9.80665 / params["acc_magn"][:, None]))
        bone_gyr = rotation.apply(g - params["gyr_bias"])
        bone_mag = rotation.apply(m)
        for j, filt in enumerate(filters):
            filt.update(bone_gyr[j], bone_acc[j], bone_mag[j])
            predicted[i, j] = filt.getQuat9D()
        elapsed[i] = (perf_counter() - start) * 1000
    # 静态段用来启动 VQF，但和任务 A 一样，输出给评分的是标定结束后的帧。
    return predicted[first:], elapsed[first:]


def adaptive_estimate(base, mag, fusion):
    # base 是任务 A 的 6D 骨段朝向。逐帧传入当前 6D 四元数和磁场读数，
    # 由 MagneticHeading.update() 计算磁可信度，再给 6D 姿态施加航向修正。
    quats = np.empty_like(base)
    weights = np.empty(base.shape[:2])
    steps = np.empty_like(weights)
    elapsed = np.empty(len(base))
    diagnostics = {name: np.empty_like(weights)
                   for name in ("direction_error_deg", "norm_error", "target")}
    if fusion.recovery_probe:
        diagnostics["probe_step_deg"] = np.empty_like(weights)
    for i, (pose, sample) in enumerate(zip(base, mag)):
        start = perf_counter()
        quats[i], weights[i], steps[i] = fusion.update(pose, sample)
        elapsed[i] = (perf_counter() - start) * 1000
        diagnostics["direction_error_deg"][i] = fusion.direction_error_deg
        diagnostics["norm_error"][i] = fusion.norm_error
        diagnostics["target"][i] = fusion.target
        if fusion.recovery_probe:
            diagnostics["probe_step_deg"][i] = np.rad2deg(fusion.probe_increment)
    # quats 是修正后的姿态，weights 是每帧各 IMU 的权重，
    # steps 是每帧的航向修正量。保存时把修正量从弧度转为度。
    return quats, elapsed, dict(diagnostics, weight=weights, heading_step_deg=np.rad2deg(steps))


def fusion_estimate(acc, gyr, mag, rotation, params, frequency, first):
    """Run the official x-io Fusion AHRS with magnetic rejection enabled."""
    settings = imufusion.AhrsSettings(
        sample_rate=frequency, convention=imufusion.CONVENTION_NWU,
        gain=0.5, gyroscope_range=2000, acceleration_rejection=10,
        magnetic_rejection=10, rejection_timeout=5,
    )
    filters = [imufusion.Ahrs() for _ in SEGMENTS]
    for filt in filters:
        filt.set_settings(settings)
        filt.set_sample_period(1 / frequency)
    predicted = np.empty((len(acc), len(filters), 4))
    elapsed = np.empty(len(acc))
    for i, (a, g, m) in enumerate(zip(acc, gyr, mag)):
        start = perf_counter()
        # 与 VQF 共用骨段标定。Fusion 的接口要求正静止比力（g）和角速度（度/秒）。
        bone_acc = rotation.apply(-a / params["acc_magn"][:, None])
        bone_gyr = np.rad2deg(rotation.apply(g - params["gyr_bias"]))
        bone_mag = rotation.apply(m)
        for j, filt in enumerate(filters):
            filt.update(bone_gyr[j], bone_acc[j], bone_mag[j])
            predicted[i, j] = filt.get_quaternion()
        elapsed[i] = (perf_counter() - start) * 1000
    # 让官方滤波器用未注入的静态段完成启动，再取同一评分区间。
    return predicted[first:], elapsed[first:]


def scenarios(data, seeds, imu_indices=None):
    # 一个试次内共享前 5 秒的静态标定。磁向量为零时无法归一化和比较方向。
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
    # 6D 不使用磁场，所有干扰场景的 6D 输入都相同，所以只计算一次。
    q6, t6 = estimate(acc, gyr, None, frequency, first)

    # 先跑原始磁场对照，再对每个种子各跑一次模长干扰和方向干扰。
    inputs = [("clean", None, mag, 0, 0, [], [])]
    for seed in seeds:
        for kind in ("norm", "direction"):
            inputs.append((kind, seed, *inject(mag, frequency, first, seed, kind, imu_indices)))
    runs = []
    for kind, seed, disturbed, start, stop, selected, strength in inputs:
        print(f"  {kind} seed={seed} start={start} stop={stop} IMUs={list(selected)}", flush=True)
        # 公平对照：同一场景的 9D、VQF、Fusion 和自研方法收到同样的受扰磁场。
        outputs = {
            "6D": (q6, t6),
            "9D": estimate(acc, gyr, disturbed, frequency, first),
            "VQF": vqf_estimate(acc, gyr, disturbed, rotation, params, frequency, first),
            "Fusion": fusion_estimate(acc, gyr, disturbed, rotation, params, frequency, first),
        }
        traces = {}
        for name, options in VARIANTS.items():
            # 每个场景、每种消融都新建状态。前 5 秒未注入干扰，可用于磁场初始化。
            # 姿态算法只收到传感器数据，不会收到 selected、start 或 stop。
            fusion = MagneticHeading(mag[:first], rotation, frequency, **options)
            q, elapsed, diagnostics = adaptive_estimate(q6, disturbed[first:], fusion)
            # 自研方法依赖 6D，计时要把 6D 估计和航向修正两段都算进去。
            outputs[name] = (q, elapsed + t6)
            traces[name] = diagnostics
        runs.append((kind, seed, start, stop, selected, strength, outputs, traces))
    return first, runs


def statistics(path, columns, groups):
    # 先拼接同组的逐关节、逐帧误差，再计算 Mean 和 P95。
    # 改善率用同组 9D 做基准，正值表示平均误差更低，负值表示更高。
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


def evaluate_trial(trial, output, seeds, detailed, pooled, timings, manifest, imu_indices=None):
    data = extract_mtmanager_raw_data(str(trial), sensor_order=SENSOR_ORDER)
    first, runs = scenarios(data, seeds, imu_indices)
    # 所有姿态估计完成后才读取 Xsens 参考。后续切片和受影响关节标记都只用于评分。
    reference = load_reference(trial, data, first)
    n = len(reference)
    for kind, seed, start, stop, selected, strength, outputs, traces in runs:
        if kind == "clean":
            phases = {"clean": slice(0, n)}
            scopes = {"all": slice(None)}
        else:
            # start/stop 是原始帧号，预测数组已经跳过前 first 帧，所以要减 first。
            on, off = start - first, stop - first
            recovery_frames = round(4 * data["freq"])
            if off + recovery_frames > n:
                raise ValueError(f"{trial}: paired reference does not cover the recovery window")
            phases = {"before": slice(0, on), "during": slice(on, off),
                      "recovery_4s": slice(off, off + recovery_frames)}
            # 一个局部关节旋转由父段和子段共同决定，任意一端的 IMU 被注入干扰，
            # 就把这对父子段标记为 affected。changed[1:] 跳过没有父段的根骨盆。
            changed = np.isin(np.arange(len(SEGMENTS)), selected)
            scopes = {"all": slice(None), "affected": changed[1:] | changed[PARENTS]}
            # 记录原始帧号、传感器与干扰强度，便于复现本次实验。
            manifest.append(dict(trial=trial.name, kind=kind, seed=seed,
                                 start_frame=start, stop_frame_exclusive=stop,
                                 time_s=start / data["freq"], duration_s=(stop-start) / data["freq"],
                                 imu_indices=selected.tolist(),
                                 imu_names=[SEGMENTS[i] for i in selected],
                                 imu_serials=[SENSOR_ORDER[i] for i in selected],
                                 strength=strength.tolist()))
        arrays = dict(time_s=np.arange(first, first+n) / data["freq"],
                      start_frame=start, stop_frame_exclusive=stop, imu_indices=selected)
        # 每种方法的误差数组为 (可评分帧数, 16 个局部关节)，单位是度。
        for method, (q, t) in outputs.items():
            errors = joint_errors(q[:n], reference)
            if not np.isfinite(errors).all():
                raise ValueError(f"{trial}: nonfinite errors for {method}")
            arrays[f"error_{method}"] = errors
            timings[method].append(t[:n])
            for phase, frames in phases.items():
                for scope, joints in scopes.items():
                    # 先按时间段和关节范围选样，再展平成一列供 CSV 汇总。
                    values = errors[frames, joints].ravel()
                    detailed[(trial.name, kind, seed, phase, scope)][method].append(values)
                    pooled[(kind, phase, scope)][method].append(values)
        # NPZ 保存逐帧误差、权重和航向修正量，恢复曲线就是从这些数组画出来的。
        for method, diagnostics in traces.items():
            for name, values in diagnostics.items():
                arrays[f"{name}_{method}"] = values[:n]
        np.savez_compressed(output / f"{trial.name}_{kind}_{seed}.npz", **arrays)


def main():
    # 命令行传试次目录，可用 --seeds 指定种子，--output 指定结果目录。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 91])
    parser.add_argument("--imus", nargs="+", choices=SEGMENTS, help="Select 2 to 4 distinct IMUs for injection")
    parser.add_argument("--output", type=Path, default=Path("outputs/task_b"))
    args = parser.parse_args()
    if len({p.name for p in args.trials}) != len(args.trials) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Trial names and seeds must be unique")
    imu_indices = None
    if args.imus is not None:
        if not 2 <= len(args.imus) <= 4 or len(set(args.imus)) != len(args.imus):
            parser.error("--imus requires 2 to 4 distinct IMUs")
        imu_indices = np.array(sorted(SEGMENTS.index(name) for name in args.imus))
    args.output.mkdir(parents=True, exist_ok=True)
    # detailed 保留试次名和种子，pooled 合并同类型、同时段和同关节范围的样本。
    detailed = defaultdict(lambda: defaultdict(list))
    pooled = defaultdict(lambda: defaultdict(list))
    timings = defaultdict(list)
    manifest = []
    for trial in args.trials:
        print(trial.name, flush=True)
        evaluate_trial(trial, args.output, args.seeds, detailed, pooled, timings, manifest, imu_indices)
    # 分别保存逐试次结果、合并结果、注入记录和整帧处理耗时。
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
