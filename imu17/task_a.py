"""Run HIPose Madgwick baselines and score local rotations offline."""

# 阅读顺序：从文件底部的 main() 进入，再读 run_trial()。
# 数据流：17 个 IMU 的 CSV → 静态标定 → 逐帧姿态融合 → 三维骨架 → 离线评分。
# 常用数组形状写成 (帧数, 传感器/骨段数, 每项分量数)。
#先录制数据，后放到任务A的算法里面进行计算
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


# 一、骨段顺序与安装标定（先定义）
# SEGMENTS 是 HIPose 约定的 17 个受测骨段名称，骨盆排在第 0 位。
# SENSOR_ORDER 按骨段名称查到 IMU 序列号，确保读入顺序和骨架顺序相同。
SEGMENTS = mtwawinda_segment_names
SENSOR_ORDER = [next(serial for serial, name in sensorID_to_segmentName.items()
                     if name == segment) for segment in SEGMENTS]
# PARENTS 的第 i 项是第 i+1 个骨段的父段下标。例如第一个 0 表示
# 胸骨（下标 1）的父段是骨盆（下标 0）。骨盆无父段，所以只有 16 项。
PARENTS = [0, 1, 1, 3, 4, 5, 1, 7, 8, 9, 0, 11, 12, 0, 14, 15]
# HIPose 默认安装角，单位为度，顺序与 SEGMENTS 一致。每行是 XYZ 欧拉角，
# 表示对应 IMU 在标准站姿（躯干直立，双臂自然下垂，双脚朝前）（N-pose）下的安装方向先验。静态重力会进一步校准倾角。
MOUNTING_DEG = [
    [0, 90, 0], [0, 90, 180], [0, 90, 0],  # 骨盆、胸骨、头
    [90, 0, -90], [0, 90, -90], [0, 90, -90], [0, 90, -90],  # 右肩、上臂、前臂、手
    [90, 0, -90], [0, 90, 90], [0, 90, 90], [0, 90, 90],  # 左肩、上臂、前臂、手
    [0, 90, -90], [45, 90, 90], [0, -30, 180],  # 右大腿、小腿、脚
    [0, 90, 90], [-45, 90, -90], [0, -30, 180],  # 左大腿、小腿、脚
]


# 二、根据 IMU 逐帧估计骨段姿态
def estimate(acc, gyr, mag, frequency, calibration_frames):
    """Estimate NWU segment quaternions. mag=None selects strict 6D."""
    # 输入为 (帧数, 17, 3)。acc 是加速度，gyr 是角速度，mag 是磁场,frequency采样频率，calibration_frames用于标定的帧数。
    fusion = InertialPoseFusionFilter(
        num_imus=len(SEGMENTS), ignore_mag=mag is None,  #len(SEGMENTS) 是 17。HIPose 为每颗 IMU 建一个滤波器，各自保存上一帧的姿态。mag is None 是一个判断。传入 None 时结果为 True，只用加速度和陀螺仪，也就是 6D。传入磁场数组时结果为 False，允许使用磁场，也就是 9D。
        fusion_filter_alg="madgwick", s2s_calib_method="static",#选用 Madgwick 姿态滤波。陀螺仪用来估计这一帧转了多少，加速度观测帮助校正倾角，9D 还用磁场观测帮助校正航向。
        default_data_freq=frequency, magn_reject_thresholds=(0.0, np.inf),
    )     #创建一个姿态融合对象 fusion。它告诉 HIPose 要处理几颗 IMU、用哪种滤波算法、怎样标定，以及是否使用磁场。
    # 取开头的静态帧估计陀螺零偏、加速度尺度和传感器到骨段的偏移。
    # 9D 还估计磁模长尺度。deg2rad 将安装角转成 HIPose 所需的弧度。
    calibration = fusion.compute_imus_calibration(
        acc[:calibration_frames], gyr[:calibration_frames],
        None if mag is None else mag[:calibration_frames],
        manual_s2s_alignment=convert_euler_to_quat(np.deg2rad(MOUNTING_DEG), seq="XYZ"),
    )
    if mag is None:
        # HIPose 在 6D 内部仍会归一化全零的磁场占位数组。
        # 把归一化分母设为 1，避免 0/0。6D 更新只用加速度和陀螺仪。
        calibration["mag_magn"].fill(1.0)
     #开头几秒的静态站姿数据为 17 颗 IMU 做标定。如果人完全站着，但某颗陀螺仪一直报 0.02 rad/s，就把这段静止读数的均值当作零偏。后面人真正转动时，先减掉它，再计算姿态。
    predicted = []
    elapsed_ms = []
    for idx in range(calibration_frames, len(acc)):
        start = perf_counter()
        predicted.append(fusion.update(acc[idx], gyr[idx], None if mag is None else mag[idx]))
        elapsed_ms.append((perf_counter() - start) * 1000)
    # 堆叠为 (动作帧数, 17, 4)，耗时数组与动作帧一一对应。
    return np.stack(predicted), np.asarray(elapsed_ms)
     #实际逐帧计算姿态，姿态估计时，每次取 1 帧.

# 三、把全局骨段姿态转换成局部关节旋转，再计算误差
def local_rotations(quats):
    # 输入形状为 (帧数, 17, 4)。HIPose 用 wxyz，SciPy 用 xyzw，
    # 这里先换分量顺序并展平，再转换成 (帧数, 17, 3, 3) 的旋转矩阵。
    shape = quats.shape[:2]
    indices = convert_quat_wxyz_to_xyzw(quats).reshape(-1, 4)
    matrices = Rotation.from_quat(indices).as_matrix().reshape(*shape, 3, 3)
    # R_parent.T @ R_child 给出子骨段在父段坐标系中的旋转。
    # swapaxes 只转置最后两个轴；[:, 1:] 跳过没有父段的骨盆。
    return matrices[:, PARENTS].swapaxes(-1, -2) @ matrices[:, 1:]
   #17 个骨段各自相对于世界的朝向，转换成 16 个子骨段相对于各自父段的旋转，供后面计算关节旋转误差

def joint_errors(predicted, reference):
    # 每个关节的旋转差为 R_reference.T @ R_predicted。magnitude()
    # 返回这个旋转的最短角度（弧度），再转成度并恢复为 (帧数, 16)。
    delta = local_rotations(reference).swapaxes(-1, -2) @ local_rotations(predicted)
    angle = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()
    return np.rad2deg(angle.reshape(-1, len(PARENTS)))
    #对每一帧、每个关节，预测姿态与参考姿态相差多少度？预测姿态上面72行算出来的，参考姿态是用商用动捕软件 Xsens Analyse 解算出来的

def load_reference(trial, data, calibration_frames):
    """Read the synchronized evaluation-only reference in N-pose coordinates."""
    # CIP 配套的 Xsens 姿态是离线参考。读取时转换到与估计相同的 N-pose 约定。
    # reset_orientation/position=False 表示不额外重置参考的世界朝向或位置。
    xsens = extract_xsens_analyse_data(
        str(trial), resample_freq=data["freq"], ref_angles="npose",
        reset_orientation=False, reset_position=False, add_g_vec=False,
    )
    end = min(len(data["acc"]), len(xsens["segments_quat"]))
    if end <= calibration_frames:
        raise ValueError(f"{trial}: no paired motion frames")
    # 配对导出按共同起点和采样索引比较，截到较短序列并核对采样时间轴。
    # 两边都跳过标定段，再用 HIPose 的映射把 Xsens 23 骨段选成对应的 17 骨段。
    np.testing.assert_allclose(data["timestamps"][:end], xsens["timestamps"][:end])
    return map_segs_xsens2mtwawinda(xsens["segments_quat"][calibration_frames:end])
    #统一坐标约定 → 对齐帧范围 → 对齐骨段顺序。做完这三步，`joint_errors()` 才能拿同一时刻的右前臂预测去和右前臂参考比较。

# 四、跑完一个试次并保存明细
def run_trial(trial, output, calibration_seconds):
    # 试次目录含 17 个 CSV 和配套参考表。先按指定序列号顺序读取原始 IMU。
    data = extract_mtmanager_raw_data(str(trial), sensor_order=SENSOR_ORDER)
    acc, gyr, mag = (data[key] for key in ("acc", "gyr", "mag"))
    frequency = data["freq"]
    # 秒数乘采样率得到帧数，例如 5 秒 × 60 Hz = 300 帧。
    # 检查标定后仍有动作帧，也检查非有限值和 9D 无法使用的全零磁向量。
    calibration_frames = round(calibration_seconds * frequency)
    if not 0 < calibration_frames < len(acc):
        raise ValueError(f"{trial}: calibration window must leave motion frames")
    if not all(np.isfinite(values).all() for values in (acc, gyr, mag)):
        raise ValueError(f"{trial}: non-finite raw IMU data")
    if np.any(np.linalg.norm(mag, axis=-1) == 0):
        raise ValueError(f"{trial}: zero magnetic vector in 9D input")

    # 两种模式各建一套全新的滤波器，使用相同试次和标定窗口。
    predictions = {
        "6D": estimate(acc, gyr, None, frequency, calibration_frames),
        "9D": estimate(acc, gyr, mag, frequency, calibration_frames),
    }
    skeleton = SkeletonMTwAwinda(ref_angles="npose")
    # 两路估计都完成后才读取参考。参考只用于评分，所以滤波时无需 Xsens 姿态。
    reference = load_reference(trial, data, calibration_frames)
    frames = len(reference)
    end = calibration_frames + frames
    results = {}
    # NPZ 同时保存绘图所需的元数据。edges 的每一行是骨架边的起点、终点下标。
    arrays = dict(time_s=data["timestamps"][calibration_frames:end], frequency_hz=frequency,
                  calibration_frames=calibration_frames, sensor_order=SENSOR_ORDER,
                  joint_names=skeleton.joint_names, edges=np.column_stack(
                      [skeleton.seg_start_pt, skeleton.seg_end_pt]),
                  evaluated_joints=SEGMENTS[1:])
    for mode, (quats, elapsed_ms) in predictions.items():
        # 只评价与参考重叠的帧。逐帧从根位置出发，沿骨架叠加旋转后的骨向量，
        # 得到 (帧数, 22, 3) 的关键点。任务 A 的骨盆位置固定在原点。
        quats = quats[:frames]
        points = np.stack([skeleton.compute_skeleton_kpts_from_seg_orient(q) for q in quats])
        errors = joint_errors(quats, reference)
        if not np.isfinite(points).all() or not np.isfinite(errors).all():
            raise ValueError(f"{trial}: invalid skeleton or error values")
        results[mode] = (errors, elapsed_ms[:frames])
        arrays.update({f"quats_{mode}": quats, f"keypoints_{mode}": points,
                       f"errors_deg_{mode}": errors, f"update_ms_{mode}": elapsed_ms[:frames]})
    # NPZ 保存逐帧明细供绘图和复核，results 把评分和耗时交给汇总函数。
    np.savez_compressed(output / f"{trial.name}.npz", **arrays)
    return results
    #run_trial() 是任务 A 跑完一个试次的总入口。一个试次就是一次连续录制，比如受试者做完的一段动作。函数负责从读取数据一直跑到保存结果。
# 五、汇总每个试次、模式和关节的误差
def write_summary(path, runs):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["trial", "mode", "joint", "frames", "mean_deg", "p95_deg",
                         "mean_update_ms", "p95_update_ms", "updates_per_second"])
        for trial, results in runs.items():
            for mode, (errors, elapsed) in results.items():
                # 整帧融合耗时的 P95 表示约 95% 的帧用时不超过该值。
                # 1000 除以每帧平均毫秒数，得到平均每秒可处理的帧数。
                timing = (elapsed.mean(), np.percentile(elapsed, 95), 1000 / elapsed.mean())
                # all 行把所有帧和 16 个关节的误差一起统计。
                writer.writerow([trial, mode, "all", len(errors), errors.mean(),
                                 np.percentile(errors, 95), *timing])
                # errors.T 让每一行对应一个关节在全部帧中的误差。
                # 耗时按整帧测量，所以逐关节行的耗时列留空。
                for name, joint in zip(SEGMENTS[1:], errors.T):
                    writer.writerow([trial, mode, name, len(joint), joint.mean(),
                                     np.percentile(joint, 95), "", "", ""])
                print(f"{trial} {mode} frames={len(errors)} "
                      f"mean={errors.mean():.3f} deg p95={np.percentile(errors, 95):.3f} deg")


# 六、命令行入口，支持一次传入多个试次目录
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+", help="Paired CIP MTwAwinda directories")
    parser.add_argument("--output", type=Path, default=Path("outputs/task_a"))
    parser.add_argument("--calibration-seconds", type=float, default=5.0)
    args = parser.parse_args()
    # 每个试次用目录名作为结果文件名，限制同名避免覆盖。
    # pooled 是合并统计使用的保留名称。
    names = {trial.name for trial in args.trials}
    if len(names) != len(args.trials) or "pooled" in names:
        parser.error("trial directory names must be unique and cannot be 'pooled'")
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {trial.name: run_trial(trial, args.output, args.calibration_seconds)
            for trial in args.trials}
    # 每个模式分别拼接各试次的逐帧误差与耗时，再计算整体 Mean/P95。
    # 这里汇总的是原始样本，因此较长试次贡献更多帧。
    runs["pooled"] = {
        mode: tuple(np.concatenate(parts) for parts in
                    zip(*(result[mode] for result in runs.values())))
        for mode in ("6D", "9D")
    }
    write_summary(args.output / "summary.csv", runs)


# 以 python -m imu17.task_a 启动时运行 main()，供其他模块导入时只加载定义。
if __name__ == "__main__":
    main()
