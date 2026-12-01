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

CIP 的 GIF 按同一帧并排显示骨盆双积分、足部接触约束和 Xsens 参考骨架。若 NPZ 含 `coast` 轨迹，默认在中栏展示该改进版本。三栏采用同一视角，各自固定坐标范围。旧 NPZ 若缺少 Xsens 骨架关键点，先复跑计算命令再导出 GIF。

## 算法和调用关系

1. **支撑检测。** `imu17/foot_contact.py` 在每侧脚的尾随窗口计算 $\operatorname{RMS}(\|\omega\|)$ 和 $\operatorname{RMS}(\|a\|-g)$。两项分别低于 0.65 rad/s 与 0.65 m/s² 时标记为近静止。窗口为 0.08 秒，CIP 60 Hz 下为 5 帧，PyShoe 约 200 Hz 下为 16 帧。检测仅依赖当前及历史样本。CIP 从前 5 秒静态帧估计加速度缩放和陀螺零偏。相同检测阈值用于两套数据，subject01 未参与参数选择。
2. **全身位置。** `imu17/task_c.py` 复用任务 A 的 17 路 6D 和 HIPose 正向运动学，得到根相对的踝点 $r_i(q_t)$。支撑脚被选为锚点时，记录当前位置 $A_i=p_t+r_i(q_t)$。该脚持续支撑期间更新 $p_t=A_i-r_i(q_t)$。双支撑时保留已有锚点，旧脚退出后用预测位置建立新锚点，避免把根位置跳到预存脚点上。短暂无锚点时用上一速度和去重力的骨盆加速度推进。最终全身世界坐标为 $p_t$ 加各根相对关键点。可分开运行骨盆加速度双积分和固定根两个基线，三者使用相同骨架姿态。
3. **足部光学验证。** 对 PyShoe 用同一个因果 VQF 6D 姿态序列与去重力加速度，分别执行双积分和速度置零。速度更新为 $v_t=v_{t-1}+a_t\Delta t$，当足部近静止时以 0 替换预测速度，位置按前后速度梯形积分。步长取时间戳间隔中位数。该通路验证共享检测和零速约束的效果；全身通路采用固定脚点而非单脚速度积分。

## 全身双脚 ZUPT 对照

`--foot-zupt` 复用 CIP 的 6D 姿态、标定和支撑检测。两脚的初始位置取静态 N-pose 的骨架踝点。将各脚 IMU 的加速度转到世界系并去除重力，再分别调用 `integrate()`，在各自支撑帧执行硬零速更新。实现将脚部 IMU 的平移近似为踝点平移，未做传感器到踝点的杆臂补偿。支撑脚提供的骨盆位置观测为该脚的积分位置减去当前骨架的骨盆到脚踝偏移。双支撑沿用旧支撑脚，换脚时保留骨盆预测位置，此后以固定 0.25 秒时间常数逐步消去新脚观测与预测间的偏移。这个反馈量不计入空档传播速度。对照两组的无锚点水平匀速窗口均为 0.30 秒，Xsens 仅用于离线对齐和评分。

```powershell
$out = 'outputs/task_c/experiments/foot_zupt'
& $imu17Python -m imu17.task_c data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 --coast-xy --coast-seconds 0.30 --foot-zupt --output $out
foreach ($trial in 'subject00_circuit_rep1','subject01_circuit_rep1') {
    $subject = $trial.Split('_')[0]
    & $imu17Python -m imu17.plot_task_c "$out/$trial.npz" "$out/$subject-trajectory.png"
    & $imu17Python -m imu17.plot_task_c "$out/$trial.npz" "$out/$subject-handoff.png" --zupt-handoffs
}
```

两个行走回路的实测指标如下。完整表见 `outputs/task_c/experiments/foot_zupt/cip.csv`。

| 试次 | 方法 | 水平 RMSE（m） | 终点水平误差（m） | 垂直 RMSE（m） | 平均脚滑（cm/s） |
|---|---|---:|---:|---:|---:|
| subject00 | 无约束双积分 | 36.412 | 58.834 | 9.006 | 79.87 |
| subject00 | 基础固定接触 | 0.928 | 1.733 | 1.057 | 7.35 |
| subject00 | 固定接触 + 0.30 秒匀速 | 0.773 | 1.224 | 1.057 | 7.26 |
| subject00 | 双脚 ZUPT + 骨架 | 3.156 | 6.541 | 0.275 | 31.94 |
| subject01 | 无约束双积分 | 66.621 | 142.762 | 4.091 | 168.48 |
| subject01 | 基础固定接触 | 0.741 | 0.838 | 2.308 | 4.84 |
| subject01 | 固定接触 + 0.30 秒匀速 | 0.337 | 0.360 | 2.308 | 4.33 |
| subject01 | 双脚 ZUPT + 骨架 | 3.141 | 5.897 | 0.349 | 31.93 |

同批复跑的无约束、基础固定接触、匀速分支与此前 `coast_030` 输出逐帧一致。两脚各自的积分轨迹在连续支撑帧内保持固定，但前一摆动期的位置误差仍会留在落脚点。两个试次直接换脚时，两脚反推出的水平骨盆位置最大相差 1.11 m 和 1.33 m。换脚帧本身保持连续，图中的明显位移出现在后续反馈帧。平滑修正也会让画出来的全身骨架脚点在支撑期移动。因此本次双脚 ZUPT 虽降低了垂直误差，水平轨迹和脚滑仍以固定接触加匀速版更好。

### 双脚积分的零速更新消融

`--foot-zupt` 现在同时输出 `foot_free`（关闭零速更新）和 `zupt`（开启零速更新）。两版复用同一份脚部去重力加速度、初始踝点、支撑脚选择、0.25 秒换脚反馈与 0.30 秒水平匀速窗口。关闭零速更新时，仍按支撑检测选择用于反推骨盆的脚，该脚的惯性位置继续随积分更新。

```powershell
$out = 'outputs/task_c/experiments/foot_zupt_ablation'
& $imu17Python -m imu17.task_c data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 --coast-xy --coast-seconds 0.30 --foot-zupt --output $out
foreach ($subject in 'subject00','subject01') {
    & $imu17Python -m imu17.plot_task_c "$out/${subject}_circuit_rep1.npz" "$out/$subject-trajectory.png"
}
```

| 试次 | 骨盆水平 RMSE（m） | 终点水平误差（m） | 骨盆垂直 RMSE（m） | 平均脚滑（cm/s） |
|---|---:|---:|---:|---:|
| subject00 · 关 → 开 | 41.374 → 3.156 | 104.000 → 6.541 | 5.075 → 0.275 | 589.82 → 31.94 |
| subject01 · 关 → 开 | 51.364 → 3.141 | 89.931 → 5.897 | 3.909 → 0.349 | 782.12 → 31.93 |

两条试次开启 ZUPT 后的水平 RMSE 分别下降约 92.4% 和 93.9%。原有开启 ZUPT、骨盆双积分、固定接触和匀速轨迹均与上次保存结果逐帧一致。轨迹图用红色虚线表示关闭 ZUPT，紫线表示开启 ZUPT。蓝线为固定接触加匀速版，其水平 RMSE 和脚滑在两条试次中均更低。完整记录见 `outputs/task_c/experiments/foot_zupt_ablation/cip.csv`。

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

## 平地高度约束改进

原脚点约束会在获得新锚点时，记录当前估计的脚踝位置。估计的脚踝高度若已偏低，新锚点也会继承该误差。两个行走回路分别有 64 和 61 次新锚点建立（包含无锚点后的重新获得）；原方法的末帧骨盆高度相对首帧分别约为 −2.026 m、−3.550 m，而 Xsens 参考均回到初始高度附近。随时间累积的漂移可以通过图中的锚点和高度曲线核查。这组数据无法仅凭时间对应关系把漂移全部归因于换脚。

已知地面平整时，可启用 `--level-ground`。先对前 5 秒的平均加速度应用同一骨段安装标定，再用与 6D 初始化相同的重力倾角计算站姿骨架。以骨盆为原点，取左右踝点的静态 Z 坐标作为各自的参考 $z_i^*$。这些参考不依赖 Xsens。与原方法共用同一套姿态、加速度、脚部支撑检测和锚点选择。

取得新锚点时保留原来的位置预测。锚点延续的后续帧只更新它的垂直坐标，更新量为

$$
\Delta A_z=\operatorname{clip}\bigl((1-e^{-\Delta t/0.25})(z_i^*-A_z),\;-0.5\Delta t,\;0.5\Delta t\bigr).
$$

其中 0.25 秒是回拉时间常数，0.5 m/s 是垂直校正速度上限。骨盆位置仍用锚点减去当前踝点的骨架偏移。回拉产生的高度变化从传播速度中扣除，避免把人工校正误当成下一帧的运动速度。XY 按原脚点约束更新。`level` 是新增实验分支。平地约束依赖支撑面高度近似固定，上楼、下坡或跨台阶时应选用原接触方法。

```powershell
& $imu17Python -m imu17.task_c data/cip/subject00_calibration_npose data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 --level-ground --output outputs/task_c/experiments/level
& $imu17Python -m imu17.plot_task_c outputs/task_c/experiments/level/subject01_circuit_rep1.npz outputs/task_c/experiments/level/subject01-height.png --height
& $imu17Python -m imu17.plot_task_c outputs/task_c/experiments/level/subject01_circuit_rep1.npz outputs/task_c/experiments/level/contact-level-demo.gif --root-mode level --start 63.43 --seconds 8
```

### 平地版本实测

三个 CIP 试次均用同一配置复跑。下表按固定根、原接触约束、平地高度约束的顺序列出全片指标。

| 试次 | 垂直 RMSE（m） | 三维 RMSE（m） | 水平 RMSE（m） | 水平脚滑 Mean（cm/s） |
|---|---:|---:|---:|---:|
| subject00 静态 N-pose | 0.0001 / 0.0005 / 0.0002 | 0.0024 / 0.0020 / 0.0020 | 0.0024 / 0.0019 / 0.0019 | 3.86 / 2.62 / 2.62 |
| subject00 circuit rep1 | 0.194 / 1.057 / **0.059** | 1.759 / 1.406 / **0.929** | 1.748 / 0.928 / 0.928 | 12.89 / 7.35 / 7.35 |
| subject01 circuit rep1 | 0.195 / 2.308 / **0.090** | 1.725 / 2.424 / **0.747** | 1.714 / 0.741 / 0.741 | 14.85 / 4.84 / 4.84 |

相对原接触约束，两个行走回路的垂直 RMSE 分别下降 94.39% 和 96.11%，三维 RMSE 分别下降 33.91% 和 69.20%。逐帧核对表明两版的 XY 轨迹完全一致，水平脚滑的 Mean 和 P95 也一致。高度图同时显示骨盆 Z、支撑踝点相对静态高度的偏差，以及重新建立锚点的时刻。CIP 的参考仍是 Xsens 商用惯性解算，结果适用于本次平地试次。

短时垂直偏差仍存在。subject01 在标定后约 7.67 秒的一帧，比 Xsens 参考低约 0.71 m。限速回拉能减轻长期漂移，接触间隙后的误差仍需要一段时间才能消退。

新增回归测试验证支撑期间高度渐进回拉、换脚帧位置连续及 XY 约束保持一致。PyShoe 的单脚 ZUPT 是独立验证通路，此改进未改变其计算。

## 无锚点阶段的垂直速度阻尼

以 subject01 为例，标定后约 6.70–7.22 秒，右脚仍有锚点，原平地版跟着骨架正确降低了骨盆。之后约 0.43 秒没有可用锚点，算法继续积分继承的下降速度和骨盆加速度。Xsens 参考高度已趋于稳定，原平地版仍快速下探。

在已知平地的实验分支中，无锚点时给垂直速度加阻尼。将当前帧的去重力加速度 \(a_z\) 视为常量，\(\dot v_z=a_z-v_z/\tau\) 的逐帧更新为

$$
v_{z,t}=e^{-\Delta t/\tau}v_{z,t-1}+\tau(1-e^{-\Delta t/\tau})a_{z,t}.
$$

本次固定选择 \(\tau=0.15\) 秒。没有垂直加速度时，旧速度在 0.15 秒后约剩 37%，骨盆高度仍按前后两帧速度做梯形积分。有锚点时继续用原平地版的骨架约束与高度回拉。此模型也会衰减无支撑期间的真实垂直速度，跳跃等场景的效果还需要单独验证。

`imu17/foot_contact.py` 的 `anchor_root` 接收骨盆去重力加速度、骨架脚点偏移、双脚支撑标记、采样间隔与平地脚踝高度。开启 `gap_damping` 时，该函数在无锚点分支更新 Z 速度。`imu17/task_c.py` 的 `--gap-damping` 在同一批数据上运行原平地版和阻尼版，分别保存 `root_level`、`root_damped` 及其离线对齐结果。Xsens 参考用于离线评价。该对照的算法参数统一，因 subject01 的已知尖峰启发了本次改动，subject01 在这轮应视为诊断验证样例，独立泛化仍需新受试者验证。

### 同批数据复跑

| CIP 试次 | 骨盆 Z RMSE（m） | Z 绝对误差 P95（m） | Z 绝对误差峰值（m） |
|---|---:|---:|---:|
| subject00 静态 N-pose | 0.00023 → 0.00023 | 0.00049 → 0.00049 | 0.00061 → 0.00061 |
| subject00 circuit rep1 | 0.0593 → 0.0282 | 0.0898 → 0.0530 | 0.403 → 0.128 |
| subject01 circuit rep1 | 0.0897 → 0.0396 | 0.1939 → 0.0818 | 0.711 → 0.257 |

两段行走的垂直 RMSE 分别降低 52.4% 和 55.9%。subject01 在原尖峰时刻（7.67 秒）的误差由 0.711 m 降到 0.224 m。该时刻之前有右脚锚点的 6.70–7.22 秒，参考骨盆下降 23.5 cm，旧版估计下降 23.5 cm，阻尼版估计下降 25.2 cm。三个试次逐帧核对了两版的 XY 坐标、支撑检测与锚脚选择。两个行走试次的水平根轨迹 RMSE 仍分别为 0.928 m 和 0.741 m，水平脚滑均值分别为 7.35 cm/s 和 4.84 cm/s。CSV 中的耗时为复跑流程的汇总耗时，两种平地模式共用该值。

```powershell
& $imu17Python -m imu17.task_c data/cip/subject00_calibration_npose data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 --gap-damping --output outputs/task_c/experiments/gap
& $imu17Python -m imu17.plot_task_c outputs/task_c/experiments/gap/subject01_circuit_rep1.npz outputs/task_c/experiments/gap/subject01-height.png --height
& $imu17Python -m imu17.plot_task_c outputs/task_c/experiments/gap/subject01_circuit_rep1.npz outputs/task_c/experiments/gap/subject01-gap-detail.png --height --height-range 6.6 8.5
```

Codex 沿用 Ponytail，把改动限制在无锚点的 Z 速度传播，并增加针对性回归测试。该测试同时检查支撑段运动、无锚点时仍有垂直位移，以及逐帧 XY 一致性。实测指标由保存的 NPZ 重新计算并与 CSV 核对。

## 足部支撑双阈值实验

subject01 标定后 7.233 秒时，右脚的尾随窗口角速度 RMS 为 0.71 rad/s，加速度模长残差 RMS 为 0.79 m/s²，均越过原阈值 0.65。此帧的 Xsens 参考脚点速度约为 0.045 m/s，仍在低速范围。随后角速度 RMS 升到约 0.86 rad/s，之后加速度残差 RMS 超过 9 m/s²。双阈值在这段挽回了开头 5 帧（约 83 ms）。右脚的 Xsens 低速标签覆盖这段缺口，标签表示低速代理，物理触地没有力板确认。

进入条件沿用原来的 0.65 rad/s 和 0.65 m/s²。若某脚上一帧已有支撑，本帧两个 RMS 均低于各自的退出阈值 0.85，则继续保留该脚的支撑状态。任一指标达到退出阈值即释放。左右脚独立，只读取当前及历史数据。退出阈值按 subject01 诊断片段选为 0.85，所有后续试次共用这组参数。代码在 `imu17/foot_contact.py` 的 `support_mask`，`imu17/task_c.py` 的 `--hysteresis` 添加配对结果。平地回路同时启用 `--gap-damping`，只在两个对照分支之间替换检测器。subject02 的独立任务 C 验证和 PyShoe 使用各自的通用脚点约束、ZUPT 基线。

### 全片对照实测

| 试次 | 水平轨迹 RMSE（m） | 骨盆 Z RMSE（m） | 水平脚滑 Mean（cm/s） | 检出低速脚帧数 | 锁住明显移动脚的帧数 |
|---|---:|---:|---:|---:|---:|
| CIP subject00 平地回路 | 0.928 → 0.806 | 0.0282 → 0.0327 | 7.35 → 7.40 | 8607 → 8669 / 9000 | 1 → 2 / 1493 |
| CIP subject01 平地回路 | 0.741 → 0.685 | 0.0396 → 0.0355 | 4.84 → 4.61 | 7793 → 7848 / 8256 | 7 → 19 / 1740 |
| CIP subject02 task rep1 | 0.102 → 0.096 | 0.2548 → 0.2905 | 3.60 → 3.71 | 6355 → 6372 / 6519 | 3 → 4 / 318 |
| PyShoe Vicon 2017-11-27 | 4.693 → 4.706 | — | 23.74 → 23.79 | 974 → 997 / 1542 | 0 → 0 / 3357 |
| PyShoe Vicon 2017-11-22 | 0.198 → 0.210 | — | 6.98 → 7.11 | 2466 → 2481 / 2851 | 0 → 0 / 3094 |

CIP 的水平轨迹指标对应骨盆，PyShoe 对应足部。低速用参考三维速度 <0.12 m/s，明显移动用 ≥0.30 m/s。两组速度标签只用于事后评估，两阈值之间的帧不计入这两列。subject01 的原尖峰时刻（7.67 秒）误差从阻尼版 22.4 cm 降到 4.4 cm，整段的最大高度误差从 25.7 cm 降到 24.0 cm。同时，在参考显示脚明显移动但检测器仍标支撑的帧数增加了 12，最长连续段由 1 帧增至 2 帧。subject02 的阈值未单独调整，此试次已在任务 B 中使用过。静态 N-pose 的结果逐帧一致。两段 PyShoe 的高速误锁帧数均为零，足部轨迹误差仍略有上升。

平地回路适合展示双阈值水平轨迹的收益。混合动作与两段 Vicon 的指标支持继续以原单阈值为默认，用实验开关展示该权衡。Codex 沿用 Ponytail 复用原 RMS 和位置更新，新增了检测器状态的回归测试，核对了进入、维持、退出、双脚独立及因果性。用保存的 NPZ 复算了有效和误锁帧数，并逐数组核对原有对照结果。

```powershell
& $imu17Python -m imu17.task_c data/cip/subject00_calibration_npose data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 --gap-damping --hysteresis --pyshoe data/pyshoe/2017-11-27-11-13-10.mat data/pyshoe/2017-11-22-11-22-03.mat --output outputs/task_c/experiments/hysteresis
& $imu17Python -m imu17.task_c data/cip/subject02_task_rep1 --hysteresis --output outputs/task_c/experiments/hysteresis_subject02
```

## 无锚点短间隔的水平匀速推算

用同一初始对齐下的估计与参考计算逐帧水平误差增量。subject01 的无锚点帧只占约 8.3%，这些帧的 X 方向有符号误差增量合计约 −0.99 m，终点 X 偏差为 −0.81 m。该分组定位了误差增长的阶段。

`--coast-xy` 新增配对分支，沿用原 6D 姿态、骨架、接触检测与锚点选择。失去可用锚点后的前 0.15 秒（60 Hz 约 9 帧），设 \(v_{xy,t}=v_{xy,t-1}\)，所以 \(p_{xy,t}=p_{xy,t-1}+v_{xy,t-1}\Delta t\)。无锚点时间超过窗口时恢复骨盆加速度积分。算法启动后尚未获得任何锚点时也走原积分分支。Z 坐标沿用原脚点约束分支。短间隔匀速假设在急起步、刹停或转向时可能有误差。

| CIP 试次 | 全片水平 RMSE（m） | 水平终点误差（m） | 平均水平脚滑（cm/s） |
|---|---:|---:|---:|
| subject00 circuit rep1 | 0.928 → 0.822 | 1.733 → 1.495 | 7.35 → 7.32 |
| subject01 circuit rep1 | 0.741 → 0.417 | 0.838 → 0.439 | 4.84 → 4.46 |
| subject02 task rep1 | 0.102 → 0.099 | 0.174 → 0.158 | 3.60 → 3.58 |

三个试次窗口统一，subject02 作为本轮额外验证。subject01 的直行和转弯脚滑均值从 16.57、7.58 降到 15.46、7.34 cm/s。subject00 的直行类脚滑均值从 27.51 小幅增至 27.68 cm/s，全片脚滑 P95 由 40.64 增至 40.80 cm/s。`imu17/foot_contact.py` 的 `anchor_root` 做逐帧更新，`imu17/task_c.py` 在结果中保存 `root_coast` 和同一初始航向对齐后的 `aligned_coast`，参考只用于离线评价。Codex 沿用 Ponytail，在原分支内加入短间隔更新，并用针对性测试覆盖因果性、超时后恢复积分和 Z 一致性。

```powershell
& $imu17Python -m imu17.task_c data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 data/cip/subject02_task_rep1 --coast-xy --output outputs/task_c/experiments/coast
& $imu17Python -m imu17.plot_task_c outputs/task_c/experiments/coast/subject01_circuit_rep1.npz outputs/task_c/demo/cip-root.png
```

### 0.30 秒窗口对照

`--coast-seconds` 可调整匀速窗口，`--coast-xy` 默认仍为 0.15 秒。用此前的两个行走回路比较 0.15 与 0.30 秒，再用 `subject02_task_rep1` 的混合动作核对。三个试次均从原始 IMU 复跑，模型输入、支撑检测、垂直轨迹与初始航向对齐逐项核对一致。

| CIP 试次 | 水平 RMSE（m） | 终点误差（m） | 最大水平误差（m） | 平均脚滑（cm/s） |
|---|---:|---:|---:|---:|
| subject00 circuit rep1 | 0.822 → 0.773 | 1.495 → 1.224 | 1.511 → 1.274 | 7.32 → 7.26 |
| subject01 circuit rep1 | 0.417 → 0.337 | 0.439 → 0.360 | 0.659 → 0.570 | 4.46 → 4.33 |
| subject02 task rep1 | 0.0987 → 0.0999 | 0.1581 → 0.1592 | 0.1600 → 0.1612 | 3.584 → 3.585 |

subject01 的直行和转弯类平均脚滑分别从 15.46、7.34 降到 14.80、6.96 cm/s。subject02 的直行类平均脚滑从 2.49 升到 2.64 cm/s。0.30 秒用于 subject01 演示图的蓝色轨迹，0.15 秒保留为默认实验配置。两种窗口的轨迹评价集中在这些试次，行走演示配置的推广效果仍需用其他受试者的行走回路验证。

```powershell
& $imu17Python -m imu17.task_c data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 data/cip/subject02_task_rep1 --coast-xy --coast-seconds 0.30 --output outputs/task_c/experiments/coast_030
& $imu17Python -m imu17.plot_task_c outputs/task_c/experiments/coast_030/subject01_circuit_rep1.npz outputs/task_c/demo/cip-root.png
```

## 固定脚踝轨迹的支撑退出与空档速度对照

`--refine-contact` 在同一组 IMU 输入上增加三条轨迹。`coast_hysteresis` 仍用原进入阈值 0.65，沿用之前已验证的退出阈值 0.85。`coast_window` 在从有锚点进入无锚点的首帧，用同一支撑段末尾最多 0.10 秒的水平位移除以实际时间，替换最后一帧速度。支撑段太短没有可用位移时沿用原速度。`coast_refined` 同时启用两项。四组的匀速上限均为 0.30 秒，继续使用固定踝点和同一套 6D 姿态。Xsens 只用于既有的离线初始对齐、场景划分和评分。0.10 秒作为本次固定诊断窗口，与支撑检测的时间尺度相近。

| 试次 | 原 0.30 秒 | 支撑迟滞 | 空档初速取平均 | 两项同时 |
|---|---:|---:|---:|---:|
| subject00 行走 | 0.773 | 0.752 | 0.836 | 0.830 |
| subject01 行走 | 0.337 | 0.410 | 0.316 | 0.360 |
| subject02 混合动作 | 0.100 | 0.095 | 0.112 | 0.099 |

表中为骨盆水平 RMSE（m）。受试者 00 只加迟滞后，终点水平误差由 1.224 m 降到 0.997 m，平均脚滑由 7.26 增至 7.36 cm/s。标定后 15–25 秒的 RMSE 从 0.633 降到 0.600 m，70–80 秒从 0.864 降到 0.850 m。原版这些时段的换脚或重新建锚帧误差变化仅为厘米量级，累计偏差分布在多个帧段。70–80 秒无锚点时间由 2.70 降到 2.43 秒。作为离线诊断，71.93 秒进入空档时估计的 Y 速度为 0.11 m/s，参考在该空档至重获锚点的平均 Y 速度约为 1.07 m/s。末端平均速度未能补回 00 的位移，两项叠加时 70–80 秒 RMSE 增至 1.046 m。迟滞增加了参考脚速至少 0.30 m/s 仍被检测为支撑的足帧数，00 从 1 到 2、01 从 7 到 19。现有主展示保留原 0.30 秒配置。00、01 都参与过方案诊断，02 为混合动作，三条试次不足以确定新分支对其他行走回路的效果。

```powershell
$out = 'outputs/task_c/experiments/contact_refinement'
& $imu17Python -m imu17.task_c data/cip/subject00_circuit_rep1 data/cip/subject01_circuit_rep1 data/cip/subject02_task_rep1 --coast-xy --coast-seconds 0.30 --refine-contact --output $out
& $imu17Python -m imu17.plot_task_c "$out/subject00_circuit_rep1.npz" "$out/subject00-trajectory.png"
& $imu17Python -m imu17.plot_task_c "$out/subject00_circuit_rep1.npz" "$out/subject00-15-25s.png" --contact-detail 15 25
& $imu17Python -m imu17.plot_task_c "$out/subject00_circuit_rep1.npz" "$out/subject00-70-80s.png" --contact-detail 70 80
```

全片指标保存在 `cip.csv`。`intervals.csv` 记录诊断区间的 RMSE、无锚点时长和迟滞额外判为支撑的参考低速与高速度足帧数。原版无约束、固定脚踝与 0.30 秒匀速轨迹均与 `coast_030` 逐帧一致。
