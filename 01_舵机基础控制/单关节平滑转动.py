"""1～5号旋转关节：五次曲线、重力前馈和位置PID。默认只读，--execute 才运动。"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime, timedelta, timezone
import math

import numpy as np

from so101_control.paths import SERVO_LOG as LOG_DIR
from so101_control.reference import checked_read, save_json, stamp
from so101_control.calibration import load_calibration
from so101_control.hardware import Controller
from so101_control.servo import SmoothMove, execute_move, goal_for, health, packet_position


def main(*, segmented=False):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--direction", choices=("cw", "ccw"), required=True)
    parser.add_argument("--degrees", type=float, required=True)
    parser.add_argument("--duration", type=float, default=5.0,
                        help="参考秒数，默认5秒，大角度自动延长")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pi", action="store_true", help="兼容旧参数，统一使用带载PID，要求已上力")
    args = parser.parse_args()
    if not math.isfinite(args.degrees) or not 0 < args.degrees <= (90 if segmented else 45):
        parser.error("角度须大于0，平滑入口最多45°，分段入口最多90°")
    if not math.isfinite(args.duration) or not 3 <= args.duration <= 15:
        parser.error("duration必须在3~15秒之间")

    sid = args.id
    i = sid-1
    c = load_calibration()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    prefix = "joint_motion_" if segmented else "smooth_motion_"
    path = LOG_DIR / (prefix + datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f") + ".json")
    record = dict(at=stamp(), id=sid, direction=args.direction, requested_degrees=args.degrees,
                  controller="quintic_gravity_pid", execute_requested=args.execute,
                  scale_degrees_per_unit=c.degrees_per_unit, status="checking", samples=[])
    ctl = Controller(c)
    try:
        samples = [ctl.read_raw() for _ in range(3)]
        if np.any(np.ptp(samples, axis=0)>3):
            raise ValueError("初始位置不稳定")
        raw = samples[-1]
        c.check_raw(raw)
        start = int(raw[i])
        if checked_read(ctl.bus, sid, 18, 1) != 0:
            raise ValueError("Phase非0，不能使用默认方向")
        angles = np.array([c.lower[i], c.upper[i]])
        endpoints = c.zeros[i] + np.rad2deg(angles)/c.degrees_per_unit/c.directions[i]
        low = max(checked_read(ctl.bus, sid, 9, 2), int(c.raw_low[i]), math.ceil(min(endpoints)-1e-8))
        high = min(checked_read(ctl.bus, sid, 11, 2), int(c.raw_high[i]), math.floor(max(endpoints)+1e-8))
        goal = goal_for(start, args.degrees, args.direction, c.degrees_per_unit, low, high)
        torque = checked_read(ctl.bus, sid, 40, 1)
        if torque not in (0, 1) or (args.execute and (segmented or args.pi) and not torque):
            raise ValueError("该模式要求关节已上力")
        previous = checked_read(ctl.bus, sid, 42, 2) if torque else start
        move = SmoothMove(c, raw, sid, goal, previous, low, high, args.duration)
        record.update(status="planned", initial_raw=raw.tolist(), start_raw=start, goal_raw=goal,
                      duration_s=move.duration, initial_command=previous, bias=move.bias,
                      nominal_delta_degrees=(goal-start)*c.degrees_per_unit, allowed_raw=[low,high])
        print(f"{sid}号 {start} → {goal}，保持偏置 {move.bias}，参考时长 {move.duration:.2f} 秒")
        if args.execute:
            health(ctl, sid)
            record.update(status="executing", torque_enabled_by_script=not torque)
            save_json(path, record)
            if not torque:
                packet_position(ctl, sid, start)
                ctl._write(sid, 40, 1, 1)
            execute_move(ctl, move, record)
            record["status"] = "reached"
    except (ValueError, OSError, KeyboardInterrupt) as exc:
        record.update(status="stopped", error=str(exc))
        print("已停止", exc)
    finally:
        try:
            actual = checked_read(ctl.bus, sid, 56, 2)
            record["final_raw"] = actual
            if "start_raw" in record:
                record["feedback_angle_delta_deg"] = (actual-start)*c.degrees_per_unit
            if record["status"] == "reached" and abs(actual-goal)>2:
                record.update(status="stopped", error="末次反馈超出容差")
            print("最终反馈", actual, record["status"])
        except (ValueError, OSError) as exc:
            record.update(status="stopped", final_read_error=str(exc))
        ctl.close()
        record["ended_at"] = stamp()
        save_json(path, record)
        print("记录", path)
    return 0 if record["status"] in ("planned","reached") else 1


if __name__ == "__main__":
    raise SystemExit(main())
