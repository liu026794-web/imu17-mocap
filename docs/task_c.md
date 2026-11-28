# 任务 C · 足部接触与根轨迹

## 复现

复用任务 A/B 的 `imu17` 环境和依赖锁定文件。从 [CIP v1.1](https://zenodo.org/records/6480543) 的两个受试者压缩包中提取 `subject00_calibration_npose`、`subject00_circuit_rep1` 和 `subject01_circuit_rep1`，每个试次包含 17 个 CSV 和一个配套 Xsens XLSX。两个 PyShoe Vicon 试次来自 [公开数据镜像](https://github.com/mtahakoroglu/gait-driven-inertial-navigation-dataset/tree/main/data/vicon/processed)，名称与 [PyShoe 官方示例](https://github.com/utiasSTARS/pyshoe/blob/master/ins_demos.py) 一致。只读取 `imu`、`ts` 和 Vicon 的 `gt`，没有使用预训练模型、预计算接触标签或逐试次优化阈值。

```powershell
$imu17Python = 'D:/Miniconda3/envs/imu17/python.exe'
& $imu17Python -m imu17.task_c data/cip/subject00_calibration_npose data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 --pyshoe data/pyshoe/2017-11-27-11-13-10.mat data/pyshoe/2017-11-22-11-22-03.mat
& $imu17Python -m imu17.plot_task_c outputs/task_c/subject01_circuit_rep1.npz outputs/task_c/cip-root.png
& $imu17Python -m imu17.plot_task_c outputs/task_c/2017-11-22-11-22-03.npz outputs/task_c/vicon-foot.png
& $imu17Python -m imu17.plot_task_c outputs/task_c/subject01_circuit_rep1.npz outputs/task_c/contact-demo.gif --start 63.43 --seconds 8
& $imu17Python -m unittest discover -s test -p 'test_task_*.py'
```

## 算法和调用关系

1. **支撑检测。** `imu17/foot_contact.py` 在每侧脚的尾随窗口计算 $\operatorname{RMS}(\|\omega\|)$ 和 $\operatorname{RMS}(\|a\|-g)$。两项分别低于 0.65 rad/s 与 0.65 m/s² 时标记为近静止。窗口为 0.08 秒，CIP 60 Hz 下为 5 帧，PyShoe 约 200 Hz 下为 16 帧。检测仅依赖当前及历史样本。CIP 从前 5 秒静态帧估计加速度缩放和陀螺零偏。相同检测阈值用于两套数据，subject01 未参与参数选择。
2. **全身位置。** `imu17/task_c.py` 复用任务 A 的 17 路 6D 和 HIPose 正向运动学，得到根相对的踝点 $r_i(q_t)$。支撑脚被选为锚点时，记录当前位置 $A_i=p_t+r_i(q_t)$。该脚持续支撑期间更新 $p_t=A_i-r_i(q_t)$。双支撑时保留已有锚点，旧脚退出后用预测位置建立新锚点，避免把根位置跳到预存脚点上。短暂无锚点时用上一速度和去重力的骨盆加速度推进。最终全身世界坐标为 $p_t$ 加各根相对关键点。可分开运行骨盆加速度双积分和固定根两个基线，三者使用相同骨架姿态。
3. **足部光学验证。** 对 PyShoe 用同一个因果 VQF 6D 姿态序列与去重力加速度，分别执行双积分和速度置零。速度更新为 $v_t=v_{t-1}+a_t\Delta t$，当足部近静止时以 0 替换预测速度，位置按前后速度梯形积分。步长取时间戳间隔中位数。该通路验证共享检测和零速约束的效果；全身通路采用固定脚点而非单脚速度积分。

## 离线评价

两条估计通路只接收 IMU。CIP 用 Xsens 的骨盆段位置作商用惯性参考，PyShoe 用独立 Vicon 足部轨迹。CIP 只用第一评分帧的骨盆位置和航向消除全局平移及任意初始航向。PyShoe 只对参考首次水平位移达到 0.35 m 的初段做一次航向对齐，双积分与 ZUPT 共用同一旋转，起点归零。全程无逐帧配准。由于初始对齐涉及短段 Vicon，仅用于离线量化相对轨迹漂移。

脚滑速度统计参考定义为支撑的连续帧，条件为平滑参考踝点或 Vicon 足点的 3D 速度低于 0.12 m/s，输出估计脚点水平速度（cm/s）。该评价窗不依赖算法检测或所选锚脚。CIP 场景标签也只在离线由参考速度划分，静止为骨盆水平速度低于 0.10 m/s 且双足参考近静止，直行类为水平速度高于 0.35 m/s 且航向速率低于 20°/s，转弯类为水平速度高于 0.20 m/s 且航向速率高于 35°/s。三类是参考规则得到的运动分组，仍有部分混合帧只统计在全片。

## 实测结果

### CIP 全身约束

| 试次 | 评价帧 | 脚滑 Mean，自由积分 / 固定根 / 接触（cm/s） | 根轨迹 XY RMSE，自由积分 / 固定根 / 接触（m） |
|---|---:|---:|---:|
| subject00 静态 N-pose | 64 | 3.86 / 3.86 / 2.62 | 0.0021 / 0.0024 / 0.0019 |
| subject00 circuit rep1 | 5,524 | 79.87 / 12.89 / 7.35 | 36.412 / 1.748 / 0.928 |
| subject01 circuit rep1 | 5,287 | 168.48 / 14.85 / 4.84 | 66.621 / 1.714 / 0.741 |

两个行走回路相对固定根，脚滑 Mean 分别降低 43.0% 和 67.4%，水平根轨迹 RMSE 降低 46.9% 和 56.8%。相对同一个固定根基线，subject00 的直行类/转弯类脚滑从 41.56/38.31 降到 27.51/14.30 cm/s，subject01 从 56.66/49.24 降到 16.57/7.58 cm/s。两个回路约 94% 和 92% 的帧有足部锚点，具体每场景覆盖率见 CSV。实测全身计算含标定、6D、骨架与位置对照分支，平均约 0.98–1.04 ms/帧，检测窗口约 80 ms。

仍有垂直漂移。subject01 接触约束的 XYZ RMSE 为 2.424 m，固定根为 1.725 m；本次改善主要来自水平位置。锚点切换会继承前一阶段的高度误差，尤其在脚掌转动、模型腿长不匹配或短暂无支撑时。静态 N-pose 测试只有约 1.07 秒，脚滑 Mean 下降，但 P95 从固定根 6.24 上升到 7.99 cm/s。CIP 参考本身来自惯性动捕，水平根轨迹指标应读作与商业惯性解算的偏差。

### PyShoe 光学足部验证

| Vicon 试次 | XY RMSE，双积分 → ZUPT（m） | 光学支撑期水平滑速，双积分 → ZUPT（cm/s） |
|---|---:|---:|
| 2017-11-27-11-13-10 | 16.055 → 4.693 | 164.50 → 23.74 |
| 2017-11-22-11-22-03 | 1.625 → 0.198 | 30.77 → 6.98 |

第一条试次检测到的近静止帧约占 18.2%，应用 ZUPT 后仍有 4.69 m 的水平误差。零速更新无法约束未识别区段中的累计位移，且足部姿态误差仍会影响积分。Vicon 实验验证的是足部漂移，CIP 的人体根节点对照来自另一组全身数据。

## AI 辅助开发记录

Codex 使用 Ponytail 复用 HIPose 的标定、逐帧融合与骨架，以及现有 VQF 6D。新增实现集中在支撑检测、固定脚点和速度置零。用回归测试核对双脚独立、因果窗口、锚点切换和零速抑制，用实际输出复算水平根轨迹和脚滑指标，并检查锚脚在约束持续期间位置恒定。
