"""兼容旧命令，使用统一带载平滑控制。要求已上力，最多90度。"""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from 单关节平滑转动 import main
    raise SystemExit(main(segmented=True))
