# 第六周作业

| 实验 | 报告 | 程序入口 |
| --- | --- | --- |
| 相机标定 | [标定结果与运行截图](01_相机标定/相机标定报告.md) | [calibrate_camera.py](01_相机标定/calibrate_camera.py) |
| 手眼标定 | [矩阵与坐标变换说明](02_手眼标定/手眼标定报告.pdf) · [运行截图](02_手眼标定/程序运行截图.png) | [solve.py](代码/05_手眼标定/solve.py) |
| 视觉伺服 | [实现思路与离线验证](03_视觉伺服/视觉伺服实现思路.pdf) | [visual_servo_plan.py](代码/06_视觉控制/visual_servo_plan.py) |

## 离线复现

解压后在“第六周作业”目录下依次执行以下命令。重新标定会写入 camera_calibration.npz。

```powershell
python -m pip install -r 代码/requirements.txt
cd 01_相机标定
python calibrate_camera.py
cd ..
python 代码/05_手眼标定/solve.py
python 代码/06_视觉控制/visual_servo_plan.py
```

视觉伺服程序用于验证从图像偏差到关节目标的计算。离线结果不代表机械臂已完成实机闭环跟踪。
