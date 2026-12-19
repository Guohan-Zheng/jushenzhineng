"""视觉伺服规划回退与边界校验的离线测试，不连接硬件/摄像头。"""
import unittest

import numpy as np

import visual_servo as vs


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


if __name__ == "__main__":
    unittest.main()
