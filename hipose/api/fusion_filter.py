
import numpy as np

from ahrs.filters import Mahony, Madgwick
from ahrs.common.orientation import ecompass, acc2q

from hipose.imu import apply_imu_calibration, imus_static_calibration
from hipose.rotations import quat_mult, convert_euler_to_quat


# 阅读顺序：创建对象 → compute_imus_calibration() 做一次静态标定 →
# update() 按时间顺序处理每一帧。Madgwick/Mahony 的数学更新由 AHRS 库实现。
class InertialPoseFusionFilter(object):
    def __init__(self, num_imus=17, fusion_filter_alg="madgwick",
                 ignore_mag=False, default_data_freq=100.0,
                 s2s_calib_method="static_mag", output_transform_quats=None,
                 magn_reject_thresholds=(0.90, 1.10)):

        assert fusion_filter_alg in ["mahony", "madgwick"]
        assert s2s_calib_method in [None, "static", "static_mag"]

        # 一、保存配置。ignore_mag=True 时只用加速度和陀螺仪（6D）。
        # s2s 是 sensor-to-segment，即传感器外壳坐标轴与人体骨段坐标轴的关系。
        # static 用重力校准倾角，可结合预设安装角；static_mag 同时用磁场方向。
        self.num_imus = num_imus
        self.fusion_filter_alg = fusion_filter_alg
        self.ignore_mag = ignore_mag
        self.data_freq = default_data_freq
        self.s2s_calib_method = s2s_calib_method
        self.output_transform_quats = output_transform_quats
        self.mreject_thrsh = magn_reject_thresholds

        self.calib_params = dict()  # 保存每颗 IMU 的静态标定结果
        self.fusion_filters = None  # 稍后为每颗 IMU 建立独立滤波器
        self.reset_state()

    def reset_state(self):
        # 清空旧标定，并创建一组新的滤波器，旧的逐帧姿态状态也随之清除。
        self.calib_params = dict()
        # initialize sensor fusion filter for each IMU
        self.fusion_filters = [self.create_fusion_filter(algorithm=self.fusion_filter_alg,
                                                         freq=self.data_freq)
                               for _ in range(self.num_imus)]

    def compute_imus_calibration(self, acc_calib_data, gyr_calib_data,
                                 mag_calib_data=None,
                                 manual_s2s_alignment=None):
        """
        Computes ergowear calibration parameters from raw IMU
        calibration samples.

        Args:
            acc_calib_data(np.ndarray[NxIx3]): raw accelerometer data
                containing n-pose standing calibration samples.
            gyr_calib_data(np.ndarray[NxIx3]): raw gyroscope data
                containing n-pose standing calibration samples.
            mag_calib_data(None|np.ndarray[NxIx3]): raw magnetometer
                data containing n-pose standing calibration samples.
            manual_s2s_alignment(None|np.ndarray[Ix3]): manual
                rotations to apply to sensor referentials.
        """
        # 二、静态标定。输入形状为 (标定帧数, IMU 数, 3)。
        # 任务 A 的安装角已在调用处转成 (IMU 数, 4) 的四元数。
        # static_mag 必须有真实磁场；6D 的 static 可以传 None，这里用全零占位。
        assert (self.s2s_calib_method != "static_mag") or (mag_calib_data is not None), \
            "Magnetometer data is needed when s2s_calib_method='static_mag'."

        mag_calib_data = (mag_calib_data
                          if (mag_calib_data is not None)
                          else np.zeros_like(acc_calib_data))

        # 委托 HIPose 计算每路的加速度尺度、陀螺零偏、磁模长尺度和安装偏移。
        # 传入副本，后续仍可用原始序列运行另一种模式。
        calib_params = imus_static_calibration(
                acc_calib_data=acc_calib_data.copy(),
                gyr_calib_data=gyr_calib_data.copy(),
                mag_calib_data=mag_calib_data.copy(),
                manual_align_rots=manual_s2s_alignment,
                s2s_calib_method=self.s2s_calib_method)
        # 保存的字典供 update() 使用。任务 A 的 6D 调用方会把占位磁尺度设为 1。
        self.calib_params = calib_params
        return calib_params

    def create_fusion_filter(self, algorithm, freq, q0=None):
        """
        Creates filter to fuse raw IMU data to obtain orientation.
        """
        # 任务 A 在此创建 AHRS 的 Madgwick 对象。频率决定每次更新的采样间隔。
        # q0 为空时，由 update() 在遇到第一帧时初始化姿态。
        if isinstance(algorithm, str):
            algorithm = algorithm.lower()
            if algorithm == "madgwick":
                filt = Madgwick(frequency=freq, q0=q0)
            elif algorithm == "mahony":
                filt = Mahony(frequency=freq, q0=q0)
            else:
                raise NotImplementedError(
                        f"Chosen orientation algorithm not implemented '{algorithm}'! "
                        "Choose one of ['mahony', 'madgwick'], or pass your own filter object."
                )
        else:
            # 复制传入的滤波对象，避免多颗 IMU 共享同一份可变状态。
            from copy import deepcopy
            filt = deepcopy(algorithm)
        return filt

    def update(self, acc, gyr, mag=None, dt=None):
        """
        Processes sample of inertial data. Applies calibration
        and calculates orientation.

        Args:
            acc(np.ndarray[Ix3]): accelerometer data from each IMU.
            gyr(np.ndarray[Ix3]): gyroscope data from each IMU.
            mag(None|np.ndarray[Ix3]): magnetometer data from each IMU.
            dt(float): time elapsed since last sample.

        Return:
            np.ndarray[Ix4]: segments_orientation

        """
        # 三、处理一帧。任务 A 中每项输入是 (17, 3)，一行对应一颗 IMU。
        # dt 虽保留在接口中，本实现没有使用它，滤波间隔来自创建时设置的频率。
        assert (self.ignore_mag) or (mag is not None), \
            "No magnetometer data as passed and ignore_mag=False."
        mag = mag if (mag is not None) else np.zeros_like(acc)

        assert acc.shape == gyr.shape == mag.shape, \
            f"Not all inertial data has the same dimenions:" \
            f" [{acc.shape}, {gyr.shape}, {mag.shape}]"
        assert acc.shape[0] == self.num_imus

        # 用开头的标定参数校正当前帧，包括减去陀螺零偏、调整模长尺度，
        # 再把各三轴向量从传感器系转到骨段系。[:, None] 让尺度能作用于 XYZ 三轴。
        acc, gyr, mag = apply_imu_calibration(
                acc, gyr, mag,
                acc_magn=self.calib_params["acc_magn"][:, None],
                gyr_bias=self.calib_params["gyr_bias"],
                mag_magn=self.calib_params["mag_magn"][:, None],
                s2s_offset=self.calib_params["s2s_offset"])

        segs_orient = []
        # 逐颗处理。这里的 s 是 IMU 下标；s_acc/s_gyr/s_mag 各有三个分量。
        for s, (s_acc, s_gyr, s_mag) in enumerate(zip(acc, gyr, mag)):
            # 这里检查的是标定后的磁模长。超出开区间就让这颗 IMU 本帧走 6D。
            # 任务 A 的 9D 对照传入 (0, +∞)，让有效的非零磁场通过。
            mag_norm = np.linalg.norm(s_mag, axis=-1)
            mag_reject = (not (self.mreject_thrsh[0] < mag_norm < self.mreject_thrsh[1]))

            # 6D 分支：用陀螺仪推进上一帧姿态，再用加速度帮助校正倾角。
            if self.ignore_mag or mag_reject:

                # 首次进入时用加速度初始化倾角，重力本身无法确定航向。
                # 之后 q0 保存上一帧算出的姿态。
                self.fusion_filters[s].q0 = (
                        acc2q(s_acc)
                        if self.fusion_filters[s].q0 is None
                        else self.fusion_filters[s].q0
                )
                # compute next state
                s_orient = self.fusion_filters[s].updateIMU(
                        self.fusion_filters[s].q0, gyr=s_gyr, acc=s_acc
                )

            # 9D 分支：在加速度和陀螺仪之外，让磁场也参与航向修正。
            else:

                # 初次用电子罗盘（重力和磁场方向）初始化；后续继续用上一帧姿态。
                self.fusion_filters[s].q0 = (
                        ecompass(s_acc, s_mag, representation="quaternion", frame="NED")
                        if self.fusion_filters[s].q0 is None else
                        self.fusion_filters[s].q0
                )

                # compute next state
                s_orient = self.fusion_filters[s].updateMARG(
                        self.fusion_filters[s].q0, gyr=s_gyr, acc=s_acc, mag=s_mag
                )

            # 先把滤波器内部坐标约定下的姿态保存起来，供下一帧继续更新。
            self.fusion_filters[s].q0 = s_orient.copy()
            segs_orient.append(s_orient)

        # 四、把一帧的 I 路姿态整理成 (I, 4)，四元数顺序为 wxyz。
        # 绕 X 轴转 π，将输出从 NED（北、东、下）换到 NWU（北、西、上），
        # 然后归一化。这里变换的是对外输出，上面保存的滤波器状态保持内部约定。
        segs_orient = np.array(segs_orient)
        segs_orient = quat_mult(convert_euler_to_quat([np.pi, 0, 0], seq="XYZ"), segs_orient)
        segs_orient = segs_orient / np.linalg.norm(segs_orient, axis=-1, keepdims=True)

        if self.output_transform_quats is not None:
            segs_orient = quat_mult(segs_orient, self.output_transform_quats)

        return segs_orient
