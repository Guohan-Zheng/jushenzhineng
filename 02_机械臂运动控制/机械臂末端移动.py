"""单次终点IK，默认逐关节，--sync 同步平滑运动。默认只读，--execute 才执行，尖端不保证直线。"""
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


def prepare_joint(ctl, raw, sid, goal, execute):
    servo.health(ctl, sid)
    if checked_read(ctl.bus, sid, 18, 1) != 0:
        raise ValueError(f"{sid}号方向配置异常")
    low, high = servo.joint_limits(ctl, sid)
    torque = checked_read(ctl.bus, sid, 40, 1)
    if torque not in (0, 1) or (execute and not torque):
        raise ValueError(f"{sid}号未正常保持")
    previous = checked_read(ctl.bus, sid, 42, 2) if torque else int(raw[sid-1])
    return servo.SmoothMove(ctl.calibration, raw, sid, int(goal[sid-1]), previous, low, high, 5.)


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
    record.update(goal_raw=goal.tolist(), order=order, step_offsets_mm=offsets, steps=[])
    moves = []
    if args.sync:
        record.pop("step_offsets_mm")
    print("同步运动" if args.sync else "逐关节运动", "中途可能侧移或回落。起点", raw.tolist(), flush=True)
    for sid, offset in zip(order, offsets):
        moves.append(prepare_joint(ctl, raw, sid, goal, args.execute))
        i = sid-1
        angle = (goal[i]-raw[i])*c.degrees_per_unit
        print(f"{sid}号 {raw[i]} → {goal[i]}，{'顺' if angle>0 else '逆'}时针{abs(angle):.2f}°，"
              + ("" if args.sync else f"预计累计XYZ位移 {np.round(offset,2).tolist()} mm"), flush=True)
    if args.sync and moves:
        duration = max(m.duration for m in moves)
        for move in moves:
            move.duration = duration
        record["duration_s"] = duration
        print(f"共用时长 {duration:.2f} 秒")
    if not args.execute:
        record["status"] = "planned"
        return

    if args.sync and moves:
        step = dict(ids=order, duration_s=duration, samples=[])
        record["steps"].append(step)
        servo.execute_synchronized_move(ctl, moves, step)
        settled = ctl.wait_stable()
        step["settled_raw"] = settled.tolist()
        if any(abs(settled[i]-goal[i]) > (2 if i+1 in order else 4) for i in range(5)):
            raise ValueError("同步运动后关节超差")
    expected = raw.copy()
    for sid in ([] if args.sync else order):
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
    parser.add_argument("--sync", action="store_true", help="多轴同步，共用运动时长")
    parser.add_argument("--execute", action="store_true")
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
    record = dict(started_at=stamp(), mode="synchronized_smooth" if args.sync else "sequential_smooth", execute_requested=args.execute,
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
