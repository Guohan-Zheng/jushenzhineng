"""仅用模拟反馈测试固定角度控制，不打开串口。"""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from so101_control import servo
from so101_control.calibration import load_calibration


class ServoTests(unittest.TestCase):
    def setUp(self):
        self.c = load_calibration()

    def simulate(self, sid, start, goal, bias=0, lag=0, stuck=False):
        raw = np.array([430, 408, 537, 400, 894, 684])
        raw[sid-1] = start
        move = servo.SmoothMove(self.c, raw, sid, goal, start+bias, 0, 1023, 5)
        ctl = Mock(calibration=self.c)
        ctl.read_raw.side_effect = lambda: raw.copy()
        commands = [start+bias]
        def send(controller, motor, target):
            self.assertEqual(motor, sid)
            if stuck and target == start+bias and len(commands)>1:
                # 异常保持撤销已发送的超前指令，实际位置没有变化。
                commands.append(target)
                return
            self.assertLessEqual(abs(target-commands[-1]), 1)
            commands.append(target)
            if not stuck:
                raw[sid-1] = min(start, target+lag) if lag else target
        def register(bus, motor, address, size):
            return {40:1, 62:70, 63:15, 56:int(raw[sid-1])}[address]
        with patch.object(servo, "time") as clock, patch.object(servo, "packet_position", send), \
                patch.object(servo, "checked_read", register):
            clock.monotonic.side_effect = iter(n*.125 for n in range(1000))
            record = {"samples":[]}
            if stuck:
                with self.assertRaisesRegex(ValueError, "持续无进展"):
                    servo.execute_move(ctl, move, record)
                self.assertEqual(record["stop_hold"], start+bias)
                self.assertEqual(commands[-1], start+bias)
                return commands
            servo.execute_move(ctl, move, record)
        self.assertLessEqual(abs(raw[sid-1]-goal), 2)
        return commands

    def test_rotary_axes(self):
        for sid, start in enumerate([430,408,537,400,894], 1):
            for delta in (-17,17):
                with self.subTest(sid=sid, delta=delta):
                    self.simulate(sid, start, start+delta)

    def test_shoulder(self):
        self.simulate(2, 324, 375)

    def test_loaded_elbow(self):
        commands = self.simulate(3, 557, 540, -5, 12)
        self.assertEqual(commands[0], 552)
        self.assertLess(commands[-1], 540)

    def test_stall(self):
        self.simulate(2, 324, 375, stuck=True)

    def test_invalid_goal(self):
        with self.assertRaises(ValueError):
            servo.goal_for(324, 15, "ccw", 300/1024, 323, 952)
        with self.assertRaises(ValueError):
            servo.SmoothMove(self.c, self.c.zeros, 6, 700, 690, 0, 1023, 5)

    def test_recovery(self):
        raw = np.array([447,332,638,439,860,685])
        def plan(goal, hw=(0,1023)):
            return servo.SmoothMove(self.c, raw, 3, goal, 637, 41, 637, 5, recovery_hw=hw)
        move = plan(570)
        self.assertLessEqual(move.step(.1,.1,638),637)
        raw[2] = 637
        plan(569).check_pose(self.c, np.array([447,332,638,439,860,685]))
        raw[2] = 638
        with self.assertRaises(ValueError):
            plan(640)
        with self.assertRaises(ValueError):
            plan(570,(0,637))
        raw[2] = 639
        with self.assertRaises(ValueError):
            plan(570)
        raw[2], raw[1] = 638,273
        with self.assertRaises(ValueError):
            plan(570)


class _FakeClock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class SynchronizedServoTests(unittest.TestCase):
    def setUp(self):
        self.c = load_calibration()
        self.targets = {2: 654, 4: 257, 3: 297}

    def simulate(self, stuck=None):
        start = self.c.zeros.astype(int).copy()
        raw = start.copy()
        moves = [servo.SmoothMove(self.c, start, sid, goal, start[sid-1], 0, 1023, 10.)
                 for sid, goal in self.targets.items()]
        clock = _FakeClock()
        sends = []

        def send(controller, motor, target):
            sends.append((round(clock.now, 3), motor, int(target)))
            if motor != stuck:
                raw[motor-1] = target

        def register(bus, motor, address, size):
            return {40: 1, 62: 70, 63: 15, 56: int(raw[motor-1])}[address]

        ctl = Mock(calibration=self.c)
        ctl.bus = object()
        ctl.read_raw.side_effect = lambda: raw.copy()
        record = {"samples": []}
        with patch.object(servo, "time", clock), \
             patch.object(servo, "packet_position", send), \
             patch.object(servo, "checked_read", register):
            if stuck is None:
                servo.execute_synchronized_move(ctl, moves, record, monitor_arm=True)
            else:
                with self.assertRaisesRegex(ValueError, f"{stuck}号持续无进展"):
                    servo.execute_synchronized_move(ctl, moves, record, monitor_arm=True)
        return raw, sends, record, moves

    def test_three_joints_move_together(self):
        raw, sends, record, moves = self.simulate()
        self.assertTrue(all(move.duration == 10. for move in moves))
        for sid, goal in self.targets.items():
            self.assertEqual(int(raw[sid-1]), goal)
        by_time = {}
        for when, sid, target in sends:
            by_time.setdefault(when, set()).add(sid)
        self.assertIn({2, 4, 3}, list(by_time.values()))
        intervals = {}
        for sid in self.targets:
            times = [when for when, motor, _ in sends if motor == sid]
            self.assertGreater(len(times), 10)
            intervals[sid] = (min(times), max(times))
        self.assertLess(max(first for first, _ in intervals.values()),
                        min(last for _, last in intervals.values()))
        self.assertTrue(all(set(sample["commands"]) == {"2", "4", "3"}
                            for sample in record["samples"]))

    def test_one_stuck_axis_stops_and_holds_all(self):
        raw, sends, record, moves = self.simulate(stuck=3)
        self.assertIn("stop_hold", record)
        self.assertEqual(set(record["stop_hold"]), {"2", "4", "3"})
        self.assertNotIn("hold_errors", record)
        self.assertEqual(int(raw[2]), moves[2].start)
