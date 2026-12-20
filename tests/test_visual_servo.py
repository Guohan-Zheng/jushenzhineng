"""视觉伺服规划回退与边界校验的离线测试，不连接硬件/摄像头。"""
import unittest
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

import numpy as np

from importlib import import_module

vs = import_module("06_视觉控制.visual_servo")


class VisualServoOfflineTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.array([435, 330, 534, 423, 893, 684], dtype=int)
        self.c = vs.load_calibration()

    def test_primary_up_unreachable_falls_back_to_left(self):
        plan = vs.plan_visual_action(self.raw, -0.1137, -0.1255, 0.04)
        self.assertEqual(plan["primary_action"], "up")
        self.assertEqual(plan["action"], "left")
        self.assertEqual(plan["step_mm"], 10.0)
        self.assertTrue(plan["fallback_used"])
        self.assertEqual(plan["attempts"][0]["action"], "up")
        self.assertEqual(plan["attempts"][0]["step_mm"], 10.0)
        self.assertIn("no accurate local solution", plan["attempts"][0]["error"])

    def test_only_vertical_error_shrinks_up_step(self):
        plan = vs.plan_visual_action(self.raw, -0.02, -0.12552, 0.04)
        self.assertEqual(plan["action"], "up")
        self.assertEqual(plan["step_mm"], 3.0)
        self.assertTrue(plan["fallback_used"])

    def test_gripper_boundary_jitter_is_tolerated_for_checks_only(self):
        pose = vs.safe_body_pose(self.c, [435, 330, 534, 423, 893, 682])
        self.assertEqual(int(pose[5]), 683)
        self.assertEqual([int(x) for x in pose[:5]], [435, 330, 534, 423, 893])
        with self.assertRaises(ValueError):
            vs.safe_body_pose(self.c, [435, 330, 534, 423, 893, 677])


    def run_cli(self, args, valid):
        with TemporaryDirectory() as tmp, patch.object(vs, "ROOT", Path(tmp)), \
             patch.object(sys, "argv", ["visual_servo.py", *args]), \
             patch.object(vs, "Controller") as controller, patch.object(vs, "Camera") as camera, \
             patch.object(vs, "checked_read", return_value=1), patch("builtins.print"), \
             patch.object(vs, "execute_visual_step") as step:
            ctl = controller.return_value
            ctl.read_raw.return_value = ctl.wait_stable.return_value = self.raw
            camera.return_value.detect.return_value = dict(valid=valid, reason="missing",
                center_px=[320,240], normalized_error=[0,0], max_error=0, side_px=40, ids=[0])
            result = vs.main()
            step.assert_not_called()
            return result, ctl

    def test_default_preview(self):
        result, ctl = self.run_cli([], True)
        self.assertEqual(result, 0)
        ctl.arm.assert_not_called()

    def test_missing_marker_before_arm(self):
        result, ctl = self.run_cli(["--execute"], False)
        self.assertEqual(result, 1)
        ctl.arm.assert_not_called()

    def test_aligned_stops_without_contact(self):
        result, ctl = self.run_cli(["--execute"], True)
        self.assertEqual(result, 0)
        ctl.arm.assert_called_once_with(preserve_hold=True)

    def test_stable_but_off_target(self):
        ctl = Mock(calibration=self.c)
        ctl.read_raw.return_value = self.raw
        goal = self.raw.copy()
        goal[2] -= 5
        def read(bus, sid, address, size):
            return {18:0, 40:1, 42:534, 56:534, 60:0}[address]
        with patch.object(vs, "checked_read", read), patch.object(vs.servo, "health"), \
             patch.object(vs.servo, "joint_limits", return_value=(41,637)), \
             patch.object(vs.servo, "packet_position"), patch.object(vs, "time") as clock:
            clock.monotonic.side_effect = (i/10 for i in range(200))
            with self.assertRaisesRegex(ValueError, "未到达目标"):
                vs.execute_visual_step(ctl, self.raw, goal, [0]*6, 10., {"action":"up"})


if __name__ == "__main__":
    unittest.main()
