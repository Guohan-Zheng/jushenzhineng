"""SCS215单关节平滑位置轨迹。固件内部执行位置PID；本程序生成五次缓入缓出的目标位置轨迹。"""
import argparse
from datetime import datetime, timedelta, timezone
import math
import sys
import time

import numpy as np

from 舵机角度标定 import LOG_DIR, checked_read, save_json, stamp
from so101_control.calibration import load_calibration
from so101_control.hardware import Controller


CONTROL_PERIOD = 0.1
MAX_TRACKING_ERROR = 20
GOAL_TOLERANCE = 4


def quintic(u):
    """零起止速度、零起止加速度的平滑时间曲线。"""
    u = min(1.0, max(0.0, u))
    return 10*u**3 - 15*u**4 + 6*u**5


def check_measured_ranges(raw, calibration):
    """Use user-confirmed measured raw endpoints as the arm's active range limits."""
    values = np.asarray(raw, dtype=float)
    if values.shape != (6,) or not np.all(np.isfinite(values)):
        raise ValueError("必须读取到六个有效位置")
    bad = np.flatnonzero((values < calibration.raw_low) | (values > calibration.raw_high))
    if len(bad):
        details = "; ".join(
            f"{i+1}号={values[i]:g}，允许{calibration.raw_low[i]:g}~{calibration.raw_high[i]:g}"
            for i in bad)
        raise ValueError("当前位置超出用户确认的实测端点：" + details)
    return calibration.angles(values)


def packet_position(ctl, sid, position, duration_ms=150):
    payload = [42, *int(position).to_bytes(2, "big"),
               *int(duration_ms).to_bytes(2, "big"), 0, 0]
    ctl._packet(sid, 3, payload)
    time.sleep(0.02)
    actual = [checked_read(ctl.bus, sid, address, 2)
              for address in (42, 44, 46)]
    expected = [position, duration_ms, 0]
    if actual != expected:
        raise ValueError(f"目标/时间/速度读回不符：{actual} != {expected}")


def pi_step(reference, actual, integral, dt, previous, goal):
    """上抬方向的外环，单位为舵机刻度和秒。只补偿有限的跟踪滞后。"""
    error = reference - actual
    if not 0 < dt <= .5 or abs(previous-actual) > MAX_TRACKING_ERROR:
        raise ValueError("采样超时或跟踪误差过大")
    candidate = max(-10., min(0., integral + .45*error*dt))
    # 避免在输出受限时继续积累负误差。
    floor = max(goal-10, previous-4, actual-MAX_TRACKING_ERROR)
    if floor > previous:
        raise ValueError("无法保持单向运动")
    if reference + .2*error + candidate < floor and error < 0:
        candidate = integral
    correction = max(-10., min(0., .2*error + candidate))
    return min(previous, max(floor, round(reference+correction))), candidate


def run_pi(ctl, calibration, raw, goal, low, high, duration, record):
    start = int(raw[2])
    previous = checked_read(ctl.bus, 3, 42, 2)
    if not 0 <= start-previous <= 12 or previous <= goal:
        raise ValueError("初始保持目标不适合单向轨迹")
    integral = float(previous-start)
    record.update(initial_command=previous, kp=.2, ki=.45, compensation_limit=10)
    begin = last = progress_time = time.monotonic()
    best = start
    settled = 0
    while True:
        time.sleep(CONTROL_PERIOD)
        current = ctl.read_raw()
        calibration.check_raw(current)
        actual = int(current[2])
        if any(checked_read(ctl.bus, j, 40, 1) != 1 for j in range(1, 6)):
            raise ValueError("关节未保持上力")
        voltage = checked_read(ctl.bus, 3, 62, 1)
        temp = checked_read(ctl.bus, 3, 63, 1)
        load = checked_read(ctl.bus, 3, 60, 2)
        now = time.monotonic()
        elapsed = now-begin
        u = min(1., elapsed/duration)
        reference = start + (goal-start)*quintic(u)
        sample = dict(elapsed_s=round(elapsed, 3), reference=reference,
                      previous=previous, raw=current.tolist(), voltage=voltage/10,
                      temperature=temp, load_raw=load)
        record["samples"].append(sample)
        if not 60 <= voltage <= 84 or temp >= 40:
            raise ValueError("电压或温度超出测试范围")
        if max(abs((current-raw)[[0,1,3,4,5]])) > 5:
            raise ValueError("其他关节发生偏移")
        if not low <= actual <= high or actual > best+3 or actual < goal-3:
            raise ValueError("位置越界、回落或越过终点")
        if actual < best or actual-previous < 12:
            progress_time = now
        best = min(best, actual)
        if now-progress_time > 1.5 or elapsed > duration+3:
            raise ValueError("持续无进展或轨迹超时")
        command, integral = pi_step(reference, actual, integral, now-last, previous, goal)
        last = now
        if actual <= goal+1:
            command = previous
        sample.update(command=command, integral=integral)
        target = current.copy()
        target[2] = command
        calibration.check_raw(target)
        if not low <= command <= high:
            raise ValueError("补偿目标越界")
        if command != previous:
            ctl._write(3, 42, int(command), 2)
            previous = command
        settled = settled+1 if u >= 1 and abs(actual-goal) <= 2 and command == sample["previous"] else 0
        if settled >= 6:
            return


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--direction", choices=("cw", "ccw"), required=True)
    parser.add_argument("--degrees", type=float, required=True)
    parser.add_argument("--duration", type=float, default=5.0,
                        help="轨迹时长秒数，默认5秒")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pi", action="store_true", help="3号上抬，使用单向有界PI位置补偿")
    args = parser.parse_args()
    if not math.isfinite(args.degrees) or not 0 < args.degrees <= 45:
        parser.error("degrees必须在0~45之间")
    if not math.isfinite(args.duration) or not 3 <= args.duration <= 15:
        parser.error("duration必须在3~15秒之间")

    sid = args.id
    if args.pi and (sid != 3 or args.direction != "ccw" or
                    not 5 <= args.degrees <= 30 or args.duration < 10):
        parser.error("PI测试限3号ccw，5~30度，时长至少10秒")
    calibration = load_calibration()
    ctl = Controller(calibration)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / (
        "smooth_motion_" + datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f") + ".json")
    record = {"at": stamp(), "id": sid, "direction": args.direction,
              "requested_degrees": args.degrees, "duration_s": args.duration,
              "profile": "quintic_position_setpoints", "controller": "SCS215_firmware_position_PID",
              "scale_degrees_per_unit": calibration.degrees_per_unit,
              "execute_requested": args.execute, "status": "checking", "samples": []}
    start = goal = None
    enabled_here = False
    try:
        samples = [ctl.read_raw() for _ in range(3)]
        if np.any(np.ptp(np.array(samples), axis=0) > 3):
            raise ValueError("初始位置不稳定")
        raw = samples[-1]
        angles = check_measured_ranges(raw, calibration)
        if checked_read(ctl.bus, sid, 18, 1) != 0:
            raise ValueError("Phase不是0，无法使用SCS215默认方向约定")

        hardware_low = checked_read(ctl.bus, sid, 9, 2)
        hardware_high = checked_read(ctl.bus, sid, 11, 2)
        low = max(int(calibration.raw_low[sid-1]), hardware_low)
        high = min(int(calibration.raw_high[sid-1]), hardware_high)
        start = int(raw[sid-1])
        joint_index = sid - 1
        if not calibration.lower[joint_index] <= angles[joint_index] <= calibration.upper[joint_index]:
            raise ValueError(f"{sid}号当前角度超出URDF限位与实测范围的交集")
        ticks = int(round(args.degrees / calibration.degrees_per_unit))
        # SCS215 Phase=0: raw position rises clockwise, falls counterclockwise.
        sign = 1 if args.direction == "cw" else -1
        goal = start + sign*ticks
        if not low <= start <= high or not low <= goal <= high:
            raise ValueError(f"起点/目标超出{sid}号安全范围{low}~{high}：{start}->{goal}")
        target_angle = (goal-calibration.zeros[joint_index]) * calibration.directions[joint_index] * calibration.degrees_per_unit
        if not calibration.lower[joint_index] <= np.deg2rad(target_angle) <= calibration.upper[joint_index]:
            raise ValueError(f"{sid}号目标角度超出URDF限位与实测范围的交集")

        record.update(start_raw=start, goal_raw=goal, allowed_raw=[low, high],
                      nominal_delta_degrees=sign*ticks*calibration.degrees_per_unit,
                      status="planned")
        if args.pi:
            record.update(controller="quintic_outer_PI", initial_raw=raw.tolist())
            calibration.check_raw(raw)
            if goal-10 < low:
                raise ValueError("没有补偿余量")
            for pos in range(start, goal-11, -1):
                test = raw.copy()
                test[2] = pos
                calibration.check_raw(test)
        save_json(path, record)
        print(f"{sid}号：{start} → {goal}，标称变化{record['nominal_delta_degrees']:.2f}°，"
              f"五次曲线时长{args.duration:g}秒", flush=True)

        if args.execute and args.pi:
            record["status"] = "executing"
            run_pi(ctl, calibration, raw, goal, low, high, args.duration, record)
            record["status"] = "reached"
        elif args.execute:
            if checked_read(ctl.bus, sid, 40, 1) == 0:
                # Stage the current position before energizing this joint.
                packet_position(ctl, sid, start)
                ctl._write(sid, 40, 1, 1)
                enabled_here = True
            record["status"] = "executing"
            record["torque_enabled_by_script"] = enabled_here
            save_json(path, record)
            started = time.monotonic()
            previous_command = start
            while True:
                elapsed = time.monotonic() - started
                if elapsed > args.duration + 2.0:
                    raise ValueError("目标时间后2秒仍未到位，停止轨迹")
                u = min(1.0, elapsed / args.duration)
                command = int(round(start + (goal-start)*quintic(u)))
                if command != previous_command:
                    packet_position(ctl, sid, command)
                    previous_command = command
                time.sleep(CONTROL_PERIOD)
                current = ctl.read_raw()
                current_angles = check_measured_ranges(current, calibration)
                if checked_read(ctl.bus, sid, 40, 1) != 1:
                    raise ValueError(f"{sid}号扭矩意外关闭")
                actual = int(current[sid-1])
                direction = 1 if goal > start else -1
                if not low <= actual <= high:
                    raise ValueError(f"{sid}号反馈超出安全范围")
                if (actual-start)*direction < -3 or (actual-goal)*direction > 3:
                    raise ValueError(f"{sid}号反馈朝错方向移动或越过目标")
                if not calibration.lower[joint_index] <= current_angles[joint_index] <= calibration.upper[joint_index]:
                    raise ValueError(f"{sid}号反馈角度超出URDF限位与实测范围的交集")
                if abs(actual-command) > MAX_TRACKING_ERROR:
                    raise ValueError(f"反馈落后目标超过{MAX_TRACKING_ERROR}单位：{actual} vs {command}")
                record["samples"].append({"at": stamp(), "elapsed_s": round(elapsed, 3),
                                          "command": command, "raw": current.tolist()})
                if len(record["samples"]) % 5 == 0:
                    save_json(path, record)
                required_progress = max(1, math.ceil(abs(goal-start)*0.5))
                if (u >= 1 and abs(actual-goal) <= GOAL_TOLERANCE
                        and abs(actual-start) >= required_progress):
                    break
            record["status"] = "reached"
    except (ValueError, OSError, KeyboardInterrupt) as exc:
        record.update(status="stopped", error=str(exc))
        print("已停止：", exc, flush=True)
        if args.pi and record["samples"] and "initial_command" in record:
            # 异常停止时撤销过大的超前量，保留原有带载保持偏置。
            try:
                actual = checked_read(ctl.bus, 3, 56, 2)
                active = checked_read(ctl.bus, 3, 42, 2)
                hold = actual - (start-record["initial_command"])
                if low <= active < hold <= actual <= high and actual-active > 12:
                    ctl._write(3, 42, hold, 2)
                    record["stop_hold"] = hold
            except (ValueError, OSError) as hold_error:
                record["hold_error"] = str(hold_error)
        if record["execute_requested"] and record["samples"] and not args.pi:
            try:
                present = checked_read(ctl.bus, sid, 56, 2)
                if low <= present <= high:
                    packet_position(ctl, sid, present)
            except (ValueError, OSError) as hold_error:
                record["hold_error"] = str(hold_error)
    finally:
        try:
            record["final_raw"] = checked_read(ctl.bus, sid, 56, 2)
            if args.pi:
                if record["status"] == "reached" and abs(record["final_raw"]-goal)>2:
                    record.update(status="stopped", error="末次反馈超出容差")
                print("最终反馈", record["final_raw"], record["status"])
        except (ValueError, OSError) as exc:
            record["final_read_error"] = str(exc)
        ctl.close()
        record["ended_at"] = stamp()
        save_json(path, record)
        print("记录：", path, flush=True)
    return 0 if record["status"] in ("reached", "planned") else 1


if __name__ == "__main__":
    raise SystemExit(main())
