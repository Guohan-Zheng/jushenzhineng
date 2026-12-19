"""项目路径相对于源码位置解析，不依赖启动目录。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "models" / "so101_new_calib.urdf"
CALIBRATION_DIR = ROOT / "03_机械臂标定" / "标定数据"
CAMERA_DIR = ROOT / "04_相机标定"
HANDEYE_DIR = ROOT / "05_手眼标定"
SAMPLES = HANDEYE_DIR / "原始采集数据"
POSES = HANDEYE_DIR / "标定数据" / "姿态数据"
FIXED = HANDEYE_DIR / "标定数据" / "handeye_fixed"
LOG_DIR = ROOT / "logs"
SERVO_LOG = LOG_DIR / "servo"
MOTION_LOG = LOG_DIR / "motion"
