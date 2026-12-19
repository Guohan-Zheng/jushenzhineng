"""离线检查目录迁移、运动学和脚本导入，不连接设备。"""
import json
import runpy
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from so101_control.calibration import load_calibration
from so101_control.kinematics import Kinematics
from so101_control.paths import CAMERA_DIR, FIXED, POSES, ROOT
from so101_control.servo import goal_for, quintic


class OfflineTests(unittest.TestCase):
    def test_imports_without_devices(self):
        with patch("serial.Serial", side_effect=AssertionError("serial")), \
             patch("cv2.VideoCapture", side_effect=AssertionError("camera")):
            for path in ROOT.glob("0*_*/*.py"):
                with self.subTest(script=path.name):
                    runpy.run_path(str(path), run_name="offline_check")

    def test_calibration_and_kinematics(self):
        c = load_calibration()
        kin = Kinematics(c)
        q = c.check_raw([429, 428, 559, 438, 895, 684])
        np.testing.assert_allclose(kin.fk(q), [.18738035, .00187246, .04508517], atol=1e-8)
        plan = kin.plan_line(q, np.array([0., 0., .1]))
        self.assertTrue(plan.complete)
        np.testing.assert_array_equal(plan.points[-1]["raw"], [429, 371, 477, 498, 895])

    def test_single_joint(self):
        self.assertEqual(goal_for(486, 15, "ccw", 300/1024, 41, 637), 435)
        self.assertEqual([quintic(x) for x in (0, .5, 1)], [0, .5, 1])

    def test_vision_files(self):
        with np.load(CAMERA_DIR / "camera_calibration.npz") as data:
            self.assertEqual(data["camera_matrix"].shape, (3, 3))
        result = json.loads((FIXED / "handeye_result.json").read_text(encoding="utf8"))
        self.assertEqual(np.shape(result["E_T_C_m"]), (4, 4))
        self.assertGreaterEqual(len(list(POSES.glob("*.json"))), 3)

    def test_other_working_directory(self):
        for script, args in [
            ("03_机械臂标定/舵机角度标定.py", ["inspect"]),
            ("05_手眼标定/solve.py", []),
            ("06_视觉控制/visual_servo_plan.py", []),
        ]:
            with self.subTest(script=script):
                subprocess.run([sys.executable, "-B", str(ROOT / script), *args],
                               cwd=ROOT / "tests", check=True, stdout=subprocess.DEVNULL)
