"""单次终点IK，多关节同步带载平滑运动。默认只读，--execute 才执行，尖端不保证严格直线。

默认所有运动关节共享同一五次时间曲线同时起步、同时到位；--sequential 可回退旧逐轴模式。
"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime,timedelta,timezone
from itertools import permutations
from functools import lru_cache
import numpy as np
from so101_control.paths import MOTION_LOG as LOG_DIR
from so101_control.reference import save_json, stamp, checked_read
from so101_control.calibration import load_calibration
from so101_control.kinematics import Kinematics
from so101_control.hardware import Controller,Stopped


from so101_control import servo


def plan_endpoint(kin, raw, target):
    """只对最终XYZ调用一次IK。用正运动学比较各顺序的中间落点。"""
    c = kin.calibration
    q = c.check_raw(raw)
    start = kin.fk(q)
    solution = kin.ik(target, q, iterations=500, neighborhood_deg=120)
    if solution is None:
        raise ValueError("未求得终点解，取消运动")
    goal = raw.copy()
    goal[:5] = c.raw(np.r_[solution, 0.])[:5]
    c.check_raw(goal)
    moving = (np.flatnonzero(goal[:5] != raw[:5])+1).tolist()
    delta = target-start
    length_sq = float(delta @ delta)

    @lru_cache(maxsize=None)
    def offset(done):
        pose = raw.copy()
        for sid in done:
            pose[sid-1] = goal[sid-1]
        return kin.fk(c.check_raw(pose))-start

    def deviation(order):
        worst = 0.
        for n in range(1, len(order)):
            p = offset(frozenset(order[:n]))
            u = np.clip(float(p @ delta)/length_sq, 0., 1.) if length_sq else 0.
            worst = max(worst, float(np.linalg.norm(p-u*delta)))
        return worst

    order = list(min(permutations(moving), key=deviation))
    offsets = [(1000*offset(frozenset(order[:n]))).tolist() for n in range(1, len(order)+1)]
    return goal, order, offsets


def prepare_joint(ctl, raw, sid, goal, execute, duration=5.):
    servo.health(ctl, sid)
    if checked_read(ctl.bus, sid, 18, 1) != 0:
        raise ValueError(f"{sid}号方向配置异常")
    low, high = servo.joint_limits(ctl, sid)
    torque = checked_read(ctl.bus, sid, 40, 1)
    if torque not in (0, 1) or (execute and not torque):
        raise ValueError(f"{sid}号未正常保持")
    previous = checked_read(ctl.bus, sid, 42, 2) if torque else int(raw[sid-1])
    return servo.SmoothMove(ctl.calibration, raw, sid, int(goal[sid-1]), previous, low, high, duration)


def synchronized_duration(raw, goal, ids):
    """所有运动轴共用的参考时长：不短于任一轴按原速度上限所需的时间。"""
    return max([5.0] + [abs(int(goal[sid-1]) - int(raw[sid-1])) * 15 / 51 for sid in ids])


def run(ctl, kin, args, record):
    if args.execute:
        ctl.arm(preserve_hold=True)
        raw = ctl.wait_stable()
        record["preparation"] = ctl.last_preparation
    else:
        raw = ctl.read_raw()
    c = ctl.calibration
    start = kin.fk(c.check_raw(raw))
    if args.target_mm is not None:
        target = np.array(args.target_mm)/1000
    else:
        target = start.copy()
        target["xyz".index(args.axis)] += args.mm/1000
    record.update(raw_start=raw.tolist(), start_fk_mm=(start*1000).tolist(),
                  target_fk_mm=(target*1000).tolist(), requested_delta_mm=((target-start)*1000).tolist())
    goal, order, offsets = plan_endpoint(kin, raw, target)
    active = sorted(int(sid) for sid in order)
    record.update(goal_raw=goal.tolist(), steps=[])
    duration = None
    if args.sequential:
        record.update(order=order, step_offsets_mm=offsets)
        print("逐关节运动，中途可能侧移或回落。起点", raw.tolist(), flush=True)
        for sid, offset in zip(order, offsets):
            prepare_joint(ctl, raw, sid, goal, args.execute)
            i = sid-1
            angle = (goal[i]-raw[i])*c.degrees_per_unit
            print(f"{sid}号 {raw[i]} → {goal[i]}，{'顺' if angle>0 else '逆'}时针{abs(angle):.2f}°，"
                  f"预计累计XYZ位移 {np.round(offset,2).tolist()} mm", flush=True)
    else:
        duration = synchronized_duration(raw, goal, active)
        record.update(order=active, simultaneous=True, duration_s=duration,
                      reference_order=order, reference_step_offsets_mm=offsets)
        moving = "、".join(f"{sid}号" for sid in active) or "无"
        print(f"同步终点模式：{moving}同时运动，共享五次曲线，参考时长{duration:.2f}秒；"
              "尖端不保证严格直线。", flush=True)
        for sid in active:
            i = sid-1
            angle = (goal[i]-raw[i])*c.degrees_per_unit
            print(f"{sid}号 {raw[i]} → {goal[i]}，{'顺' if angle>0 else '逆'}时针{abs(angle):.2f}°", flush=True)
    if not args.execute:
        record["status"] = "planned"
        return

    expected = raw.copy()
    if args.sequential:
        for sid in order:
            current = ctl.read_raw()
            if np.max(np.abs(current[:5]-expected[:5])) > 4:
                raise ValueError("实际姿态偏离计划，停止后续关节")
            i = sid-1
            # 前一个关节改变了力臂，以最新姿态重新计算前馈，不改变IK终点。
            move = prepare_joint(ctl, current, sid, goal, True)
            step = dict(id=sid, start=move.start, goal=move.goal, bias=move.bias,
                        duration_s=move.duration, samples=[])
            record["steps"].append(step)
            if move.start != move.goal:
                print(f"正在平滑移动{sid}号", flush=True)
                servo.execute_move(ctl, move, step, monitor_arm=True)
            expected[i] = goal[i]
            settled = ctl.wait_stable()
            step["settled_raw"] = settled.tolist()
            if abs(settled[i]-goal[i]) > 2 or np.max(np.abs(settled[:5]-expected[:5])) > 4:
                raise ValueError(f"{sid}号动作后姿态不稳定或超差，停止后续关节")
    else:
        moves = [prepare_joint(ctl, raw, sid, goal, True, duration=duration) for sid in active]
        if moves:
            step = dict(mode="synchronous", ids=[m.sid for m in moves],
                        start=[m.start for m in moves], goal=[m.goal for m in moves],
                        biases=[m.bias for m in moves], duration_s=duration, samples=[])
            record["steps"].append(step)
            print("正在同时平滑移动" + "、".join(f"{m.sid}号" for m in moves), flush=True)
            servo.execute_synchronized_move(ctl, moves, step, monitor_arm=True)
            settled = ctl.wait_stable()
            step["settled_raw"] = settled.tolist()
            bad = [m.sid for m in moves if abs(int(settled[m.sid-1])-m.goal) > 2]
            if bad:
                raise ValueError("、".join(f"{sid}号" for sid in bad) + "动作后姿态不稳定或超差")
            for move in moves:
                expected[move.sid-1] = move.goal
    actual = ctl.read_raw()
    final = kin.fk(c.check_raw(actual))
    error = float(np.linalg.norm(final-target)*1000)
    record.update(raw_after=actual.tolist(), final_error_mm=error,
                  feedback_fk_delta_mm=((final-start)*1000).tolist(),
                  status="executed" if error<=5 else "partial")
    print("反馈换算XYZ位移", np.round((final-start)*1000, 2).tolist(), f"mm，终点偏差 {error:.2f} mm")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=("x","y","z"), default="z")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--mm", type=float)
    dest.add_argument("--target-mm", type=float, nargs=3, help="绝对模型XYZ毫米坐标")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--sequential", action="store_true",
                        help="回退旧逐关节顺序模式；默认多关节同步运动")
    parser.add_argument("--final-only", action="store_true", help="兼容旧命令，默认已采用终点模式")
    parser.add_argument("--port", default="COM3")
    args = parser.parse_args()
    if args.mm is not None and not 0 < abs(args.mm) <= 200:
        parser.error("距离必须非零且绝对值不超过200mm")
    if args.target_mm is not None and not np.all(np.isfinite(args.target_mm)):
        parser.error("XYZ必须为有限值")
    c = load_calibration()
    kin = Kinematics(c)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    path = LOG_DIR/f"motion_{args.axis}_{name}.json"
    record = dict(started_at=stamp(), mode="sequential_smooth" if args.sequential else "synchronous_smooth",
                  execute_requested=args.execute,
                  calibration_sources=c.sources, external_distance_verified=False, status="preparing")
    ctl = Controller(c, args.port)
    try:
        run(ctl, kin, args, record)
    except (ValueError, OSError, Stopped, KeyboardInterrupt) as exc:
        record.update(status="stopped", error=str(exc))
        print("已停止", exc, flush=True)
    finally:
        ctl.close()
        record["ended_at"] = stamp()
        save_json(path, record)
        print("记录", path)
    return 0 if record["status"] in ("planned","executed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
