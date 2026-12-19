# SO-101 机械臂控制与标定

## 功能入口

各链接包含脚本说明、参数和运行示例。命令从项目根目录执行。

- [舵机基础控制](01_舵机基础控制/README.md) · `舵机通信检测.py --list-ports`
- [机械臂运动控制](02_机械臂运动控制/README.md) · `键盘控制机械臂.py --plan z 10`
- [机械臂标定](03_机械臂标定/README.md) · `舵机角度标定.py inspect`
- [相机标定](04_相机标定/README.md) · `camera_preview.py`
- [手眼标定](05_手眼标定/README.md) · `solve.py`
- [视觉控制](06_视觉控制/README.md) · `visual_servo_plan.py`

## 离线启动

在已激活的 Python 环境中运行。新环境先用 `python -m pip install -r requirements.txt` 安装直接依赖。已有的 Windows 环境可以用 `.\lerobot_env\Scripts\python.exe` 替代 `python`。相机预览需要带 GUI 的 OpenCV，同一环境只选一个 OpenCV 发行包。

```powershell
python -B -m unittest discover -s tests
python 03_机械臂标定/舵机角度标定.py inspect
python 05_手眼标定/solve.py
python 06_视觉控制/visual_servo_plan.py
```

以上命令不连接硬件。真机执行前核对标定、供电和机械臂活动空间，模型规划不检查环境碰撞。单关节和末端脚本的预览仍需串口。

## 共用文件

- `so101_control/` 中的 `communication.py` 负责总线读取，`hardware.py` 负责关节控制，`servo.py` 保存单关节算法。
- `reference.py` 和 `calibration.py` 处理模型参考与标定，`kinematics.py` 负责正逆运动学，`vision.py` 提供视觉计算，`console.py` 提供按键输入。
- `paths.py` 以项目目录定位数据。URDF 在 `models/`，技术说明在 `docs/`。本项目不含 STL 网格。
- `logs/` 存放本地运行记录和缓存。第三方仓库 `lerobot/` 与虚拟环境 `lerobot_env/` 独立管理。
