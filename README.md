# Human Inertial Pose

![GitHub Workflow Status](https://github.com/ManuelPalermo/HumanInertialPose/actions/workflows/run_tests.yml/badge.svg?branch=main)
![Codecov](https://codecov.io/gh/ManuelPalermo/HumanInertialPose/branch/main/graph/badge.svg)
![PyPI - License](https://img.shields.io/pypi/l/hipose)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/hipose)
![PyPI - Version](https://img.shields.io/pypi/v/hipose)

Human whole-body pose estimation using inertial sensor data.

## 17 路 IMU 考核项目

在本地打开项目后，可按下表找到每项任务的入口、报告和结果。

| 任务 | 代码入口与相关模块 | 报告 | 本地结果 |
|---|---|---|---|
| A · 6D/9D 全身姿态 | [计算](imu17/task_a.py)、[骨架演示](imu17/show_task_a.py) | [任务 A](docs/task_a.md) | `outputs/task_a/` 的 `summary.csv`、骨架动画和 `report/pdf/task-a-report.pdf` |
| B · 磁场抗干扰 | [计算](imu17/task_b.py)、[自适应航向](imu17/magnetic_heading.py)、[画图](imu17/plot_task_b.py) | [任务 B](docs/task_b.md) | `outputs/task_b/demo/` 的 `direction_17.png`，以及 `experiments/recovery/` 的完整对照 CSV |
| C · 足部接触与骨盆轨迹 | [计算](imu17/task_c.py)、[足部约束](imu17/foot_contact.py)、[画图](imu17/plot_task_c.py) | [任务 C](docs/task_c.md) | `outputs/task_c/demo/` 的 `cip-root.png`、`vicon-foot.png` 和 `contact-demo.gif`，以及 `experiments/` 下的各版对照 |

- `hipose/` 和 `examples/` 存放上游算法与官方示例，`resources/` 存放上游样例。
- `data/cip/` 是三项任务共用的原始数据，`data/pyshoe/` 是 C 的足部验证数据，`data/downloads/` 存放原始下载和下载缓存。
- `outputs/task_a/`、`outputs/task_b/`、`outputs/task_c/` 是命令的默认输出位置。`demo/` 存放现场演示结果，`experiments/` 存放各次对照。实验结果、报告及演示文件随仓库提交。`data/` 的本地原始数据和 `outputs/_work/` 的临时制作文件由 Git 忽略。
- 提交版报告见 [`assessment-summary.pdf`](outputs/report/pdf/assessment-summary.pdf)，演示视频见 [`imu17-demo.mp4`](outputs/report/video/imu17-demo.mp4)。
- 环境依赖见 [Windows 锁定文件](requirements-imu17-win.lock.txt)。答辩讲解和练习命令见 [答辩学习记录](docs/defense_study.md)。



https://user-images.githubusercontent.com/794111/147855142-25f2cc08-d4f8-4aea-9510-814c9f388e3c.mp4


(Demo video: (Left) Xsens-Analyse GT; (Right) MTwAwinda MARG sensor data calibrated and fused using this library.)



# Contains code to
* Calculate sensors orientation (based on [ahrs](https://github.com/Mayitzin/ahrs/)) library.
* Perform sensor-to-segment calibration.
* Perform imu sensor calibration.
* Compute evaluation metrics.
* Define and compute skeleton kinematics (get joint 3D positions and 3D visualization).
* Mapping between some skeleton formats (Xsens(23) / MTwAwinda(17) / XsensUpper(15) / MTwAwindaUpper(11) Ergowear(9))
* Handle some common external exported data (Xsens-Analyse, Xsens-MtManager).
* Parse popular inertial pose datasets (WIP).



---



# Usage
```python
from hipose.data.trial_parsing.extract_xsens_mtmanager import extract_mtmanager_raw_data
example_data_path = "./resources/sample_trials/xsens2mtmanager/example_calibration_xsens/"
imu_data = extract_mtmanager_raw_data(example_data_path)

# initialize filter fusion (example trial has 17 IMUs)
from hipose.api.fusion_filter import InertialPoseFusionFilter
ffilts = InertialPoseFusionFilter(
        num_imus=17, 
        ignore_mag=False,
        fusion_filter_alg="madgwick",
        s2s_calib_method="static_mag",
        default_data_freq=imu_data["freq"],
)

# initialize calibration params from static NPose
# (example trial has 5s of NPose at the start)
calib_s = int(imu_data["freq"] * 5)
ffilts.compute_imus_calibration(acc_calib_data=imu_data["acc"][0:calib_s],
                                gyr_calib_data=imu_data["gyr"][0:calib_s],
                                mag_calib_data=imu_data["mag"][0:calib_s])

# perform filter fusion on trial data to obtain segment orientations
for idx, (acc, gyr, mag) in enumerate(zip(imu_data["acc"][calib_s:],
                                          imu_data["gyr"][calib_s:],
                                          imu_data["mag"][calib_s:])):
    pred_ori = ffilts.update(acc=acc, gyr=gyr, mag=mag)
```

Look at ```/examples/example_visualize_evaluate_inertial_pose.py``` for a more
detailed example showing additional features (e.g. 3D skeleton display,
skeleton mapping, metrics calculation, etc...).



---



# Installation

Minimal Installation
```bash
pip install hipose                                # install package with base requirements
```

Complete Installation
```bash
pip install hipose"[parse,plot,vis3d,test,doc]"   # install package with desired extra dependencies
# pip install hipose"[all]"                       # or install package with all extra dependencies
```


# TODOs

(Pull Request are welcome!)
- [ ] Add parsing utils for commonly used inertial pose estimation datasets in the literature.
  - [ ] [DIP_IMU](https://dip.is.tuebingen.mpg.de/).
  - [ ] [TotalCapture](https://cvssp.org/data/totalcapture/).
- [ ] Improve dynamic optimization s2s calibration method.
- [ ] Rewrite skeleton implementation + improve functionality.
- [ ] Improve unittest coverage.
- [ ] Improve Docs.

---


# Development

### Install latest repository version
```bash
git clone https://github.com/ManuelPalermo/HumanInertialPose.git
cd HumanInertialPose/
pip install -e .                                                        # install package with base requirements
# pip install -e ."[parse,plot,vis3d,test,doc]"  # or ."[all]"          # install package with extra dependencies
```

### Running Unittests

Unittests should ideally be added to cover all implemented code and should be run before submitting any commit!
Running them requires additional dependencies which can be installed with: ```pip install -e ."[test]"```

Tests can be run by calling (from the project root) one of:
```bash
sh test/test.sh               # run all unittests
# sh test/test_complete.sh    # run all unittests + code quality + docs quality
```

### Building docs
Building the api documentation requires additional dependencies which can be installed with: ```pip install -e ."[doc]"```

The docs can be compiled by calling (from the project root):
```bash
cd docs
make html
```

### Common Problems / Fixes

#### 3D Visualizer
* "libGL error: MESA-LOADER: failed to open swrast : .../lib/libstdc++.so.6: version `GLIBCXX_3.4.29' not found (required by /usr/lib/dri/swrast_dri.so) (search paths /usr/lib/dri)":
https://unix.stackexchange.com/questions/655495/trying-to-run-pygame-on-my-conda-environment-on-my-fresh-manjaro-install-and-ge


---


# Acknowledgements

This project was developed from a research scholarship at the 
[BirdLab-UMinho](http://birdlab.dei.uminho.pt/), supported by grant POCI-01-0247-FEDER-39479.
You can check out other works being developed there through the lab's
([Github](https://github.com/BiRDLab-UMinho) / [Instagram](https://www.instagram.com/bird.uminho) / [Facebook](https://www.facebook.com/BiRDLab.Uminho/)). 

A special thanks to the people in the [Ergoaware project](http://birdlab.dei.uminho.pt/ergoaware/) 
who also contributed to the library through helpful discussions, data acquisition and testing.


  
# Citation
If you find the project helpful, please consider citing us (temporary citations):
```
@misc{palermo2022complete,
    author      = {Manuel Palermo and Sara Cerqueira and João André and António Pereira and Cristina P. Santos},
    title       = {Complete Inertial Pose Dataset: from raw measurements to pose with low-cost and high-end MARG sensors},
    year        = {2022},
    eprint      = {2202.06164},
    eprinttype  = {arXiv},
    url         = {https://arxiv.org/abs/2202.06164}
}
```
```
@dataset{palermo2022cipdatabase,
    author       = {Manuel Palermo and Sara Cerqueira and João André and António Pereira and Cristina P. Santos},
    title        = {Complete Inertial Pose (CIP) Dataset},
    year         = {2022},
    publisher    = {Zenodo},
    doi          = {10.5281/zenodo.5801928},
    url          = {https://doi.org/10.5281/zenodo.5801928}
}
```
