# 任务 A · 17 路姿态与关节旋转评价

上游基线为 HIPose `3e966ddbab76345f915e16056efa7e433d0cb70e`。任务 A 的入口在 `imu17/task_a.py`。复用上游的 MT Manager 解析、Madgwick 逐帧更新、静态标定、Xsens 参考转换和 MTwAwinda 骨架。新增代码负责组织 6D/9D 对照、计算局部旋转误差并导出结果。`imu17/show_task_a.py` 读取结果中的 22 个关键点和骨架边，展示两种模式。

## Windows 复现

从项目根目录使用已安装的 `imu17` 环境。若需重建依赖，先安装锁定文件，再对当前目录做 editable 安装：

```powershell
$imu17Python = 'D:/Miniconda3/envs/imu17/python.exe'
& $imu17Python -m pip install -r requirements-imu17-win.lock.txt
& $imu17Python -m pip install --no-deps -e .
& $imu17Python -m pip check
& $imu17Python -m imu17.task_a resources/sample_trials/mtwawinda/example_calibration_xsens
& $imu17Python -m imu17.show_task_a outputs/task_a/example_calibration_xsens.npz --gif outputs/task_a/6d-9d.gif
```

可以传入多个配对试次目录。每个目录包含 17 个 MT Manager CSV 和一个同步的 Xsens Analyse XLSX，目录名须唯一。默认标定窗口 `--calibration-seconds 5` 对应 60 Hz 下的前 300 帧 N-pose。若片段的静态准备时间不同，应按数据采集协议明确窗口并在两种模式间保持一致。`--output` 指定结果目录。

完整对照使用 HIPose 自带片段，以及 [CIP v1.1](https://zenodo.org/records/6480543) 的 `MTwAwinda_trials_subject00.zip`、`MTwAwinda_trials_subject01.zip` 中的 `task_rep1`。将两个试次分别放入 `data/cip/subject00_task_rep1` 和 `data/cip/subject01_task_rep1`。Zenodo 的 `example_trials.zip` 包含视频，传感器数据在受试者压缩包内。

```powershell
& $imu17Python -m imu17.task_a resources/sample_trials/mtwawinda/example_calibration_xsens data/cip/subject00_task_rep1 data/cip/subject01_task_rep1
& $imu17Python -m imu17.show_task_a outputs/task_a/subject00_task_rep1.npz --gif outputs/task_a/subject00-6d-9d.gif
& $imu17Python -m unittest discover -s test -p test_task_a.py
```

## 数据怎样流过程序

1. HIPose 按传感器序列号读取并排列数据为 `[帧, 17, 3]`，处理短缺包并应用 MT Manager 的轴符号约定。陀螺输入为 rad/s，加速度为 m/s²，磁场按标定窗口模长归一化。
2. 两模式共享 HIPose 的默认安装旋转和重力倾角标定。安装方向给出 N-pose 下的方位先验，静态加速度矫正倾角，陀螺零偏取窗口均值。若 $R_{S\leftarrow B}$ 把骨段坐标变到传感器坐标，在线观测用 $v_B=R_{S\leftarrow B}^{\mathsf T}v_S$ 变换。重力对绕竖直轴的转动不可观。6D 沿用安装方向确定初始航向，9D 用磁场初始化和修正航向。
3. Madgwick 用陀螺传播四元数并用观测残差梯度修正，形式为 $\dot q=\tfrac12q\otimes[0,\omega]-\beta\widehat{\nabla f}$。6D 的标定和每帧更新只使用加速度与陀螺仪。9D 打开磁观测，对有效非零磁向量关闭上游固定模长门控，作为后续抗扰对照。HIPose 输出从骨段到 NWU 世界系的单位四元数，顺序为 `wxyz`。
4. 正向运动学复用上游 N-pose 骨架。每条边由父关键点加上旋转后的骨向量 $R\,b$ 得到子关键点。根固定在原点，骨长取上游默认值。左右肩胛和髋偏移由骨架的虚拟边表示。
5. 两种模式的估计结束后，才读入参考。Xsens 参考经上游 T-pose 到 N-pose 转换与 23→17 映射。按配对导出的共同起点和采样索引取公共区间，统一跳过标定帧。评价没有估计逐帧配准变换。Xsens 是同类商用参考解算。
6. 对 16 个非根骨段，用最近的受测父段计算 $R_j=R_p^{\mathsf T}R_c$。误差是 $R_{j,\mathrm{ref}}^{\mathsf T}R_{j,\mathrm{pred}}$ 的最短旋转角，单位为度。骨盆无父段，未纳入关节误差；公共世界航向在相对旋转中消去。

`summary.csv` 包含各试次、逐关节及合并结果。合并 Mean/P95 直接对所有帧和关节的误差计算。`*.npz` 保存时间、关键点、预测四元数、逐帧误差及融合耗时。耗时的每帧单位是 17 路融合更新，覆盖标定系下观测变换和融合代码。它与读取、离线评分及骨架渲染分开计量。

## 2026-11-28 实测结果

各项误差单位为度。两种模式使用同样的默认安装角和 5 秒标定窗口，没有用 subject01 选择参数。

| 试次 | 评价帧数 | 6D Mean | 6D P95 | 9D Mean | 9D P95 |
|---|---:|---:|---:|---:|---:|
| HIPose 自带动作样例 | 953 | 8.918 | 18.165 | 21.283 | 42.258 |
| CIP subject00 task rep1 | 4,286 | 15.164 | 33.222 | 36.861 | 168.629 |
| CIP subject01 task rep1 | 3,409 | 12.937 | 35.046 | 19.262 | 38.373 |
| 合并 | 8,648 | 13.598 | 32.725 | 28.207 | 154.867 |

Windows 测试机配置来自项目记录，Intel i5-11320H、16 GB RAM、Intel Iris Xe。单帧 17 路融合的 Mean/P95 为 6D 0.824/1.641 ms，9D 1.093/1.689 ms。平均吞吐量分别约 1,214 和 915 帧/秒。统计口径不含文件读取、评价和渲染。

subject00 的 9D 左髋和左膝误差从首个评分帧起就分别约 167° 和 158°，随后持续偏大。用共同标定后的静态段磁场均值计算，左大腿和骨盆的水平投影夹角约 159°。这与两段独立磁航向初始化不一致的现象相符。仅凭该记录无法区分磁环境、磁计偏差和实际佩戴方向的贡献，因此保留原始结果，不据此调参。

## AI 辅助开发记录

Codex 使用 Ponytail 复用上游实现，核对了序列号映射、参考姿势与骨架父子关系。任务 A 的改动放在独立模块。Windows 复现另做两处上游兼容修正，分别处理 Ergowear 文件名路径分隔符和 Qt 的 `QApplication` 导入位置。AHRS 固定到 0.3.1，以兼容 Python 3.9。用已知 30° 旋转、共同世界旋转、四元数符号和骨长验证评分与骨架。

主要局限是 6D 的独立航向漂移，9D 的磁航向偏差，以及默认安装角与实际佩戴之间的偏差。跨受试者结果应保持同一参数配置，并注明该受试者是否参与选择参数。
