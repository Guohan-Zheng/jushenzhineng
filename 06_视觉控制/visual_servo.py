"""视觉伺服。默认只读预检，--execute 对中，加 --contact 才向前接近。"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
import numpy as np  # noqa: E402

for dependency in (str(ROOT), str(ROOT / "06_视觉控制")):
    if dependency not in sys.path:
        sys.path.insert(0, dependency)

import cv2  # noqa: E402
from so101_control.calibration import load_calibration  # noqa: E402
from so101_control.hardware import Controller  # noqa: E402
from so101_control import servo  # noqa: E402
from so101_control.reference import checked_read  # noqa: E402
import visual_servo_plan as planner  # noqa: E402


CONTROL_PERIOD = 0.1
MIN_STEP_SECONDS = 10.0
ALIGN_TOL = 0.04
CONTACT_CONSECUTIVE = 3
CONTACT_ABSOLUTE = 400
CONTACT_MIN_RISE_FROM_BASELINE = 120
CONTACT_JOINTS = {2, 3, 4}
STABLE_COUNT = 8
SETTLE_GRACE_SECONDS = 6.0
MAX_STEPS = 20
MAX_TOTAL_PATH_MM = 200.0
GRIPPER_JITTER_TOLERANCE = 5


def local_stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def save_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_loads(ctl):
    return [int(checked_read(ctl.bus, sid, 60, 2)) for sid in range(1, 7)]


def safe_body_pose(c, raw):
    """校验前5轴姿态；6号夹爪不参与IK和本程序控制，允许量程边界小抖动。

    实测6号在量程下界683附近空闲时会自然跳到682，若把整个check_raw用于
    含夹爪的读数会误中止。只对6号+/-5刻度的抖动做校验用钳位，不改写硬件值，
    也不放宽任何被控制关节的限位。
    """
    pose = np.array(raw, dtype=float).copy()
    lo, hi = float(c.raw_low[5]), float(c.raw_high[5])
    if pose[5] < lo - GRIPPER_JITTER_TOLERANCE or pose[5] > hi + GRIPPER_JITTER_TOLERANCE:
        raise ValueError(f"6号夹爪读数{pose[5]:g}超出允许抖动范围{lo:g}~{hi:g}±{GRIPPER_JITTER_TOLERANCE}")
    pose[5] = min(max(pose[5], lo), hi)
    c.check_raw(pose)
    return pose


def measure_baseline(ctl):
    samples = []
    for _ in range(7):
        samples.append(read_loads(ctl))
        time.sleep(0.1)
    return [float(statistics.median(s[i] for s in samples)) for i in range(6)], samples


def choose_action(x_error, y_error, tolerance=ALIGN_TOL):
    """返回 (动作, 是否已足够对中)。坐标系与原只读规划器一致。"""
    if max(abs(x_error), abs(y_error)) <= tolerance:
        return "forward", True
    if abs(x_error) >= abs(y_error):
        return ("left" if x_error < 0 else "right"), False
    return ("up" if y_error < 0 else "down"), False


FALLBACK_STEP_MM = (5.0, 3.0, 2.0, 1.0)
FALLBACK_FORWARD_MAX_ERROR = 0.15


def plan_step(raw, action, step_mm=10.0):
    """与下载仓库的 planner.plan 相同算法，但允许缩短单步位移用于回退。"""
    cal = planner.cal
    cv = planner.cv
    safe_raw = safe_body_pose(cal, raw)
    q0 = cal.check_raw(safe_raw)
    start = planner.pose(safe_raw) @ planner.X
    target = start[:3, 3] + (float(step_mm) / 1000.0) * (start[:3, :3] @ planner.directions[action])
    q = q0.copy()
    for _ in range(30):
        a = planner.camera(q)
        err = target - a[:3, 3]
        if np.linalg.norm(err) < 0.00002:
            break
        J = np.column_stack([(planner.camera(q + e)[:3, 3] - a[:3, 3]) / 1e-5 for e in np.eye(5) * 1e-5])
        W = np.column_stack([cv.Rodrigues(planner.camera(q + e)[:3, :3] @ a[:3, :3].T)[0].ravel() / 1e-4
                             for e in np.eye(5) * 1e-4])
        rot = cv.Rodrigues(start[:3, :3] @ a[:3, :3].T)[0].ravel()
        dq = np.linalg.solve(J.T @ J + .04 ** 2 * W.T @ W + .002 ** 2 * np.eye(5),
                             J.T @ err + .04 ** 2 * W.T @ rot)
        q = np.clip(q + np.clip(dq, -.02, .02), cal.lower, cal.upper)
    goal = cal.raw(np.r_[q, 0.])[:5]
    end = planner.pose(np.r_[goal, safe_raw[5]]) @ planner.X
    delta = np.linalg.inv(start) @ end
    pos_err_mm = float(np.linalg.norm(end[:3, 3] - target) * 1000)
    max_joint_deg = float(np.rad2deg(np.max(np.abs(q - q0))))
    if pos_err_mm > 2 or max_joint_deg > 8:
        raise ValueError(f"no accurate local solution at action={action}, step={step_mm:g}mm "
                         f"(pos_err={pos_err_mm:.2f}mm, max_joint_move={max_joint_deg:.2f}deg)")
    return goal, delta[:3, 3] * 1000, float(np.linalg.norm(cv.Rodrigues(delta[:3, :3])[0]) * 180 / np.pi)


def error_reducing_actions(x_error, y_error, tolerance):
    """按误差大小排序的、会把相应像素误差往中心方向修正的动作。"""
    actions = []
    if abs(x_error) > tolerance:
        actions.append((abs(x_error), "left" if x_error < 0 else "right"))
    if abs(y_error) > tolerance:
        actions.append((abs(y_error), "up" if y_error < 0 else "down"))
    actions.sort(key=lambda item: item[0], reverse=True)
    return [action for _, action in actions]


def plan_visual_action(raw, x_error, y_error, tolerance=ALIGN_TOL, *, allow_forward_fallback=False):
    """优先原主方向；无解时按误差回退其他方向/缩短步长，记录每次尝试。"""
    primary, aligned = choose_action(x_error, y_error, tolerance)
    if aligned:
        candidates = ["forward"]
    else:
        candidates = error_reducing_actions(x_error, y_error, tolerance)
    attempts = []
    for step_mm in (10.0, *FALLBACK_STEP_MM):
        for action in candidates:
            try:
                goal5, delta_mm, rot_deg = plan_step(raw, action, step_mm)
                return dict(action=action, primary_action=primary, aligned=aligned,
                            goal_raw5=[int(v) for v in goal5],
                            delta_mm=[float(v) for v in delta_mm], rot_deg=float(rot_deg),
                            step_mm=float(step_mm), fallback_used=(action != primary or step_mm != 10.0),
                            attempts=attempts)
            except (ValueError, np.linalg.LinAlgError) as exc:
                attempts.append(dict(action=action, step_mm=step_mm, error=str(exc)))
    # 姿态接近限位时，向上/横向对中可能全部不可达。若偏差不大且向前有解，
    # 则以前向接近作为最后回退路径；接触负载判定仍然启用。
    if (allow_forward_fallback and not aligned and "forward" not in candidates and
            max(abs(x_error), abs(y_error)) <= FALLBACK_FORWARD_MAX_ERROR):
        for step_mm in (10.0, *FALLBACK_STEP_MM):
            try:
                goal5, delta_mm, rot_deg = plan_step(raw, "forward", step_mm)
                return dict(action="forward", primary_action=primary, aligned=False,
                            goal_raw5=[int(v) for v in goal5],
                            delta_mm=[float(v) for v in delta_mm], rot_deg=float(rot_deg),
                            step_mm=float(step_mm), fallback_used=True,
                            fallback_reason="对中方向全部不可达，改用可行向前接近",
                            attempts=attempts)
            except (ValueError, np.linalg.LinAlgError) as exc:
                attempts.append(dict(action="forward", step_mm=step_mm, error=str(exc)))
    raise ValueError(f"所有候选方向/步长均无局部解：{attempts}")


class Camera:
    def __init__(self, index, marker_id):
        self.marker_id = marker_id
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"摄像头 {index} 无法打开")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        for _ in range(12):
            ok, _ = self.cap.read()
            if not ok:
                raise RuntimeError("摄像头初始取帧失败")

    def close(self):
        self.cap.release()

    def read_frame(self, flush=8, delay=0.0):
        if delay:
            time.sleep(delay)
        image = None
        for _ in range(flush):
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("摄像头取帧失败")
            image = frame
        if image is None or image.shape[:2] != (480, 640):
            raise RuntimeError(f"摄像头分辨率异常：{None if image is None else image.shape}")
        return image

    def detect(self, image):
        corners, ids, _ = planner.detector.detectMarkers(image)
        found = [] if ids is None else ids.ravel().tolist()
        if found.count(self.marker_id) != 1:
            return dict(valid=False, ids=found, reason=f"ArUco {self.marker_id} 检测数={found.count(self.marker_id)}")
        index = found.index(self.marker_id)
        points = corners[index].reshape(4, 2)
        center = points.mean(axis=0)
        h, w = image.shape[:2]
        xy = center / np.array([w, h]) - 0.5
        action, aligned = choose_action(float(xy[0]), float(xy[1]))
        return dict(valid=True, ids=found, center_px=center.tolist(),
                    normalized_error=xy.tolist(), max_error=float(max(abs(xy))),
                    action=action, aligned=aligned, corners_px=points.tolist(),
                    side_px=float(np.mean([np.linalg.norm(points[(k+1) % 4]-points[k]) for k in range(4)])))

    def save_annotated(self, image, detection, path):
        preview = image.copy()
        if detection.get("valid"):
            pts = np.array(detection["corners_px"], dtype=float).reshape(1, 4, 2)
            cv2.polylines(preview, [np.round(pts[0]).astype(np.int32)], True, (0, 200, 0), 2)
            c = tuple(np.round(detection["center_px"]).astype(int))
            cv2.circle(preview, c, 4, (0, 0, 255), -1)
            cv2.putText(preview, f"id={self.marker_id} {detection['action']} err={detection['max_error']:.3f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 200), 2)
        ok, encoded = cv2.imencode(".png", preview)
        if not ok:
            raise RuntimeError("无法编码预览图")
        Path(path).write_bytes(encoded.tobytes())


def hold_active(ctl, moves, raw):
    """停止推进：对所动关节写回实际位置+原保持偏置（若在允许范围内）。"""
    held, errors = {}, {}
    for move in moves:
        try:
            actual = int(checked_read(ctl.bus, move.sid, 56, 2))
            target = actual + int(move.bias)
            if not move.low <= target <= move.high:
                raise ValueError(f"保持目标 {target} 超出允许范围 {move.low}~{move.high}")
            servo.packet_position(ctl, move.sid, int(target))
            held[str(move.sid)] = int(target)
        except (OSError, ValueError) as exc:
            errors[str(move.sid)] = str(exc)
    return held, errors


def execute_visual_step(ctl, raw_start, goal, baseline_loads, min_seconds, step_record):
    """执行一个小的同步平滑视觉步；到负载条件、到时长并稳定或异常即停止/返回。"""
    c = ctl.calibration
    active = [sid for sid in range(1, 6) if int(goal[sid-1]) != int(raw_start[sid-1])]
    if not active:
        raise ValueError("规划目标与当前姿态相同，没有运动")
    duration = max([float(min_seconds)] + [
        abs(int(goal[sid-1]) - int(raw_start[sid-1])) * 15 / 51 for sid in active])
    moves = []
    for sid in active:
        servo.health(ctl, sid)
        if checked_read(ctl.bus, sid, 18, 1) != 0:
            raise ValueError(f"{sid}号方向配置异常")
        low, high = servo.joint_limits(ctl, sid)
        torque = checked_read(ctl.bus, sid, 40, 1)
        if torque != 1:
            raise ValueError(f"{sid}号未处于保持上力状态")
        previous = checked_read(ctl.bus, sid, 42, 2)
        move = servo.SmoothMove(c, safe_body_pose(c, raw_start), sid, int(goal[sid-1]), int(previous), low, high, duration)
        if abs(move.duration - duration) > 1e-9:
            raise ValueError("公共运动时长不一致")
        moves.append(move)
    step_record.update(mode="visual_guarded_sync", ids=active,
                       start_raw=[int(v) for v in raw_start], goal_raw=[int(v) for v in goal[:6]],
                       duration_s=duration, baseline_loads=baseline_loads, samples=[])
    consecutive = {sid: 0 for sid in active}
    best = {sid: 0 for sid in active}
    started = last = time.monotonic()
    sent_any = False
    contact = None
    last_progress = {sid: started for sid in active}
    contact_monitored = step_record.get("action") == "forward"
    try:
        while True:
            time.sleep(CONTROL_PERIOD)
            raw = ctl.read_raw()
            safe_body_pose(c, raw)
            for i in range(5):
                if i + 1 not in active and abs(int(raw[i]) - int(raw_start[i])) > 4:
                    raise ValueError(f"{i+1}号非运动关节发生偏移")
            for sid in range(1, 6):
                if checked_read(ctl.bus, sid, 40, 1) != 1:
                    raise ValueError(f"{sid}号关节意外卸力")
            for move in moves:
                servo.health(ctl, move.sid)
            loads = read_loads(ctl)
            now = time.monotonic()
            elapsed = now - started
            dt = now - last
            last = now

            settling = elapsed >= duration
            recent_raw = [s["raw"] for s in step_record["samples"][-(STABLE_COUNT-1):]] + [[int(v) for v in raw]]
            position_stable = (len(recent_raw) == STABLE_COUNT and all(
                np.ptp([row[m.sid-1] for row in recent_raw]) <= 1 for m in moves))
            near_goal = {m.sid: abs(int(raw[m.sid-1]) - m.goal) <= 3 for m in moves}
            for move in moves:
                sid = move.sid
                actual = int(raw[sid-1])
                advance = (actual - move.start) * move.direction
                if advance < best[sid] - 3 or (actual - move.goal) * move.direction > 3:
                    raise ValueError(f"{sid}号反向移动或越过目标")
                if advance > best[sid]:
                    last_progress[sid] = now
                best[sid] = max(best[sid], advance)
                load = loads[sid-1]
                baseline = baseline_loads[sid-1]
                relative = load - baseline
                # 负载寄存器反映的是电机驱动电流/力矩，不是纯外部接触力：
                # 正常抬腕也可瞬间达到约1084，1号底座正常转动也可约1000；
                # 静止持载时2/3号也可能保持在1084/255。所以必须同时满足：
                # 向前接近步 + 腕臂关节 + 高于本步基线 + 未到位 + 受阻停滞。
                stalled = now - last_progress[sid] >= 0.6
                if (settling and contact_monitored and sid in CONTACT_JOINTS and
                        load >= CONTACT_ABSOLUTE and
                        relative >= CONTACT_MIN_RISE_FROM_BASELINE and
                        not near_goal[sid] and stalled):
                    consecutive[sid] += 1
                else:
                    consecutive[sid] = 0
                if contact is None and consecutive[sid] >= CONTACT_CONSECUTIVE:
                    contact = dict(sid=sid, load=load, baseline=baseline, relative=relative,
                                   consecutive=consecutive[sid], elapsed_s=round(elapsed, 4),
                                   reason="settling_load_rise_and_stalled", near_goal=False,
                                   stalled_s=round(now-last_progress[sid], 3))

            commands = {str(m.sid): m.command for m in moves}
            sample = dict(elapsed_s=round(elapsed, 4), raw=[int(v) for v in raw],
                          loads=loads, relative_loads={str(m.sid): loads[m.sid-1]-baseline_loads[m.sid-1]
                                                       for m in moves},
                          consecutive=dict(consecutive), settling=settling,
                          position_stable=position_stable, near_goal={str(k): v for k, v in near_goal.items()},
                          stalled_s={str(m.sid): round(now-last_progress[m.sid], 3) for m in moves},
                          commands=commands)
            if contact is not None:
                sample["contact"] = contact
                step_record["samples"].append(sample)
                step_record["contact"] = contact
                step_record["status"] = "contact_stop"
                held, errors = hold_active(ctl, moves, raw)
                step_record["hold_targets"] = held
                if errors:
                    step_record["hold_errors"] = errors
                time.sleep(0.3)
                step_record["raw_after_hold_300ms"] = [int(v) for v in ctl.read_raw()]
                step_record["loads_after_hold_300ms"] = read_loads(ctl)
                print(f"  !! 接触阈值触发：{contact}；保持目标={held}", flush=True)
                return "contact", step_record

            if elapsed < duration:
                changed = False
                for move in moves:
                    command = move.step(elapsed, dt, int(raw[move.sid-1]))
                    commands[str(move.sid)] = int(command)
                    if command != move.command:
                        sent_any = True
                        servo.packet_position(ctl, move.sid, int(command))
                        move.command = int(command)
                        changed = True
                sample["commands"] = commands
                sample["integrals"] = {str(m.sid): float(m.integral) for m in moves}
                step_record["samples"].append(sample)
                continue

            # 参考时长已经走完：不再下发新目标，等反馈停稳；期间继续检查负载。
            step_record["samples"].append(sample)
            if position_stable and all(near_goal.values()):
                step_record["status"] = "step_done"
                return "done", step_record
            if elapsed > duration + SETTLE_GRACE_SECONDS:
                raise ValueError("运动结束后未稳定或未到达目标")
    except (Exception, KeyboardInterrupt) as exc:
        step_record["status"] = "stopped"
        step_record["error"] = str(exc)
        try:
            held, errors = hold_active(ctl, moves, ctl.read_raw())
            step_record["hold_targets"] = held
            if errors:
                step_record["hold_errors"] = errors
        except (OSError, ValueError) as hold_exc:
            step_record["hold_errors"] = {"all": str(hold_exc)}
        raise


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--marker-id", type=int, default=0)
    parser.add_argument("--min-step-seconds", type=float, default=MIN_STEP_SECONDS)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--max-total-path-mm", type=float, default=MAX_TOTAL_PATH_MM)
    parser.add_argument("--align-tol", type=float, default=ALIGN_TOL)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="执行真机对中")
    parser.add_argument("--contact", action="store_true", help="启用前进和实验性负载接触检测")
    mode.add_argument("--preview", action="store_true",
                        help="只读预检：只读取相机和机械臂并打印下一步规划，不写扭矩/目标、不运动")
    args = parser.parse_args()
    if not 10.0 <= args.min_step_seconds <= 30.0:
        parser.error("--min-step-seconds 必须在 10~30 秒")
    if not 1 <= args.max_steps <= MAX_STEPS:
        parser.error("--max-steps 必须在 1~20")
    if not 1 <= args.max_total_path_mm <= MAX_TOTAL_PATH_MM:
        parser.error("--max-total-path-mm 必须在 1~200 mm")
    if not 0.02 <= args.align_tol <= 0.1:
        parser.error("--align-tol 必须在 0.02~0.1")

    run_dir = ROOT / "logs" / "visual_servo" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    record = dict(started_at=local_stamp(), port=args.port, camera=args.camera,
                  marker_id=args.marker_id, script="visual_servo.py", status="starting", execute=args.execute, contact_enabled=args.contact,
                  limits=dict(min_step_seconds=args.min_step_seconds, align_tolerance=args.align_tol,
                              contact_mode="forward_settling_only_load_rise_and_stalled", contact_absolute=CONTACT_ABSOLUTE,
                              contact_min_rise_from_step_baseline=CONTACT_MIN_RISE_FROM_BASELINE,
                              contact_joints=sorted(CONTACT_JOINTS),
                              contact_stalled_seconds=0.6, contact_near_goal_raw_limit=3,
                              contact_absolute_consecutive=CONTACT_CONSECUTIVE,
                              gripper_jitter_tolerance=GRIPPER_JITTER_TOLERANCE,
                              max_steps=args.max_steps,
                              max_total_path_mm=args.max_total_path_mm),
                  steps=[])
    c = load_calibration()
    ctl = None
    cam = None
    try:
        ctl = Controller(c, args.port)
        if not args.execute:
            raw = ctl.read_raw()
            safe_body_pose(c, raw)
            loads = read_loads(ctl)
            record.update(preview=True, raw_start=[int(v) for v in raw], initial_loads=loads)
            print("只读预检：不写任何寄存器，不改变扭矩或目标。")
            print("raw=", raw.tolist(), "当前负载=", loads)
            cam = Camera(args.camera, args.marker_id)
            image = cam.read_frame(flush=10, delay=0.2)
            detection = cam.detect(image)
            cam.save_annotated(image, detection, run_dir / "preview.png")
            record["preview_detection"] = detection
            if not detection["valid"]:
                record["status"] = "preview_vision_invalid"
                print("预检未通过：", detection["reason"], "ids=", detection["ids"])
                return 1
            xe, ye = detection["normalized_error"]
            primary, aligned = choose_action(xe, ye, args.align_tol)
            print(f"ArUco {args.marker_id}: center_px={np.round(detection['center_px'],1).tolist()} "
                  f"err=({xe:+.4f},{ye:+.4f}) primary={primary} aligned={aligned}")
            try:
                planned = plan_visual_action(raw, xe, ye, args.align_tol, allow_forward_fallback=args.contact)
            except Exception as exc:
                record.update(status="preview_planning_failed", reason=str(exc))
                print("预检规划失败：", exc)
                return 1
            goal5, delta_mm, rot_deg = planned["goal_raw5"], np.asarray(planned["delta_mm"]), planned["rot_deg"]
            record["preview_plan"] = dict(planned, goal_raw=np.r_[np.asarray(goal5, dtype=int), int(raw[5])].tolist())
            if planned["fallback_used"]:
                reason = planned.get("fallback_reason", "主方向无解")
                print(f"{reason}，回退选择：{planned['action']} {planned['step_mm']:g}mm")
            for fail in planned["attempts"]:
                print(f"  （规划尝试失败 action={fail['action']} step={fail['step_mm']:g}mm：{fail['error']}）")
            print("下一步规划 raw目标=", record["preview_plan"]["goal_raw"][:5],
                  "预计相机位移mm=", np.round(delta_mm,3).tolist(), "旋转deg=", round(float(rot_deg),3))
            if not args.contact and planned["action"] == "forward":
                print("仅展示前进解，默认执行模式将在对中后停止。")
            print("接触模式判据：仅向前接近步，2/3/4号绝对负载>=400连续3次且该轴未到位并停滞>=0.6秒；"
                  "每步>=10秒；最大20步/累计200mm。")
            record["status"] = "preview_ok"
            return 0
        cam = Camera(args.camera, args.marker_id)
        initial = cam.detect(cam.read_frame(flush=10, delay=0.2))
        if not initial["valid"]:
            record.update(status="vision_invalid", reason=initial["reason"])
            return 1
        ctl.arm(preserve_hold=True)
        raw = ctl.wait_stable()
        record["raw_start"] = [int(v) for v in raw]
        record["initial_loads"] = read_loads(ctl)
        print("机械臂就绪 raw=", raw.tolist(), "初始负载=", record["initial_loads"], flush=True)
        total_path = 0.0
        history = []
        for step_index in range(1, args.max_steps + 1):
            image = cam.read_frame(flush=10, delay=0.35)
            detection = cam.detect(image)
            history.append(dict(step=step_index, at=local_stamp(), **detection))
            cam.save_annotated(image, detection, run_dir / f"step_{step_index:02d}_before.png")
            if not detection["valid"]:
                record.update(status="vision_invalid", reason=detection["reason"])
                print("停止：", detection["reason"], "ids=", detection["ids"], flush=True)
                break
            raw = ctl.read_raw()
            safe_body_pose(c, raw)
            xe, ye = detection["normalized_error"]
            primary, aligned = choose_action(xe, ye, args.align_tol)
            if aligned and not args.contact:
                record.update(status="aligned", total_path_mm=total_path)
                print("已对中，未启用接近模式。")
                break
            print(f"[步 {step_index}] ArUco id={args.marker_id} center_px={np.round(detection['center_px'],1).tolist()} "
                  f"err=({xe:+.4f},{ye:+.4f}) max={detection['max_error']:.4f} side={detection['side_px']:.1f}px "
                  f"primary={primary} aligned={aligned}", flush=True)
            try:
                planned = plan_visual_action(raw, xe, ye, args.align_tol, allow_forward_fallback=args.contact)
            except Exception as exc:
                record.update(status="planning_failed", reason=str(exc))
                print("规划失败：", exc, flush=True)
                break
            action = planned["action"]
            if planned["fallback_used"]:
                reason = planned.get("fallback_reason", "主方向无解")
                print(f"  {reason}，自动回退选择：{action}（{planned['step_mm']:g}mm）", flush=True)
                for fail in planned["attempts"]:
                    print(f"    × {fail['action']} {fail['step_mm']:g}mm：{fail['error']}", flush=True)
            goal5, delta_mm, rot_deg = planned["goal_raw5"], np.asarray(planned["delta_mm"]), planned["rot_deg"]
            goal = np.r_[np.asarray(goal5, dtype=int), int(raw[5])]
            path_mm = float(np.linalg.norm(delta_mm))
            if total_path + path_mm > args.max_total_path_mm + 1e-9:
                record.update(status="path_budget_exhausted", total_path_mm=total_path)
                print("停止：累计路径预算已用尽", total_path, "+", path_mm, flush=True)
                break
            planned_from = raw.copy()
            baseline, baseline_samples = measure_baseline(ctl)
            raw = ctl.read_raw()
            safe_body_pose(c, raw)
            if np.max(np.abs(raw[:5] - planned_from[:5])) > 4:
                raise ValueError("采集负载期间姿态发生变化，取消本步")
            record["baseline_history"] = record.get("baseline_history", []) + [baseline]
            record["baseline_samples_last"] = baseline_samples
            step_record = dict(index=step_index, at=local_stamp(), action=action, primary_action=primary,
                               aligned=aligned, fallback_used=planned["fallback_used"],
                               planner_step_mm=planned["step_mm"], planning_attempts=planned["attempts"],
                               center_px=detection["center_px"], normalized_error=[xe, ye],
                               side_px=detection["side_px"], raw=raw.tolist(),
                               planned_goal_raw=goal.tolist(), planned_camera_delta_mm=delta_mm.tolist() if hasattr(delta_mm,"tolist") else [float(v) for v in delta_mm],
                               planned_rotation_deg=float(rot_deg), planned_path_mm=path_mm,
                               cumulative_path_before_mm=total_path)
            record["steps"].append(step_record)
            print(f"  目标raw={goal[:5].tolist()} 预计相机位移mm={np.round(delta_mm,3).tolist()} 旋转={rot_deg:.3f}° "
                  f"累计={total_path:.1f}+{path_mm:.1f}mm 基线负载={baseline[:5]}", flush=True)
            result, step_record = execute_visual_step(ctl, raw, goal, baseline, args.min_step_seconds, step_record)
            total_path += path_mm
            step_record["total_path_after_mm"] = total_path
            after = ctl.read_raw()
            record["raw_after"] = after.tolist()
            record["loads_after"] = read_loads(ctl)
            save_json(run_dir / "record.json", record)
            print(f"  步结束: {result} status={step_record.get('status')} raw={after.tolist()} loads={record['loads_after']} "
                  f"duration={step_record['duration_s']:.2f}s samples={len(step_record['samples'])}", flush=True)
            if result == "contact":
                image2 = cam.read_frame(flush=4, delay=0.2)
                det2 = cam.detect(image2)
                cam.save_annotated(image2, det2, run_dir / "contact_stop.png")
                record["contact_detection_after"] = det2
                record["status"] = "contact_stop"
                record["contact"] = step_record["contact"]
                record["total_path_mm"] = total_path
                break
        else:
            record.update(status="max_steps_reached", total_path_mm=total_path)
            print("达到最大步数，未触发负载条件", flush=True)
        record["vision_history"] = history
    except KeyboardInterrupt:
        record.update(status="interrupted")
        print("用户中断", flush=True)
    except Exception as exc:
        record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        print("执行异常：", type(exc).__name__, exc, flush=True)
        traceback.print_exc()
    finally:
        if ctl is not None:
            try:
                record["final_raw"] = [int(v) for v in ctl.read_raw()]
                record["final_loads"] = read_loads(ctl)
                record["final_goal_registers"] = [int(checked_read(ctl.bus, sid, 42, 2)) for sid in range(1, 6)]
                record["final_torque"] = [int(checked_read(ctl.bus, sid, 40, 1)) for sid in range(1, 7)]
            except (OSError, ValueError) as exc:
                record["final_read_error"] = str(exc)
            ctl.close()
        if cam is not None:
            cam.close()
        record["ended_at"] = local_stamp()
        save_json(run_dir / "record.json", record)
        print("记录：", run_dir / "record.json", flush=True)
        print("最终状态：", record.get("status"), "raw=", record.get("final_raw"),
              "loads=", record.get("final_loads"), "torque=", record.get("final_torque"), flush=True)
    return 0 if record.get("status") in ("aligned", "contact_stop") else 1


if __name__ == "__main__":
    raise SystemExit(main())
