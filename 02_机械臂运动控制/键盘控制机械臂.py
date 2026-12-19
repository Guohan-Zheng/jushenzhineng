"""SO101/SCS215键盘末端直线控制，默认仿真。W/S前后，A/D左右，R/F上下。"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time
import numpy as np

from so101_control.paths import MOTION_LOG as LOG_DIR
from so101_control.reference import NAMES, save_json
from so101_control.console import Keys
from so101_control.calibration import load_calibration
from so101_control.kinematics import Kinematics
from so101_control.hardware import Stopped

DIRECTIONS = {"w":(1,0,0),"s":(-1,0,0),"a":(0,1,0),"d":(0,-1,0),"r":(0,0,1),"f":(0,0,-1)}
AXES = {"x":(1,0,0),"y":(0,1,0),"z":(0,0,1)}


def describe(c):
    print("角度比例：",c.degrees_per_unit,"度/读数单位（标称值）")
    print("坐标：base_link，W/S=±X，A/D=±Y，R/F=±Z。实际前/左方向需与底座安装对齐。")
    for i,name in enumerate(NAMES[:5]):
        print(f"{i+1}号 {name}: zero={c.zeros[i]}, direction={c.directions[i]:+}, "
              f"raw={c.raw_low[i]}~{c.raw_high[i]}, angle={np.rad2deg(c.lower[i]):.2f}~{np.rad2deg(c.upper[i]):.2f}度")
    print("绝对零位依据用户摆位；模型尺寸和标称比例尚未用外部测量复核。")


def report(plan):
    if not plan.complete:
        print(f"[IK 无解] {plan.reason}；保留原方向的当前连续可达路径，未跳过失败区段。")
    print(f"要求{plan.requested_m*1000:.2f}mm，模型预计沿轴完成{plan.completed_m*1000:.2f}mm，"
          f"量化轨迹采样最大横向偏差{plan.max_lateral_m*1000:.2f}mm，点数{len(plan.points)}")


def main():
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--real",action="store_true",help="连接真机；按H后才允许运动")
    p.add_argument("--read-only",action="store_true",help="只读取当前姿态和FK估计，随后退出")
    p.add_argument("--port",default="COM3")
    p.add_argument("--baud",type=int,default=1_000_000)
    p.add_argument("--step-mm",type=float,default=3,help="每个方向键移动距离，默认3mm")
    p.add_argument("--degrees-per-unit",type=float,default=300/1024)
    p.add_argument("--plan",nargs=2,metavar=("AXIS","MM"),help="离线规划，如 --plan z 50")
    p.add_argument("--from-raw",nargs=6,type=int,help="仿真初始六关节读数，默认保存零姿态")
    p.add_argument("--inspect",action="store_true",help="显示当前采用的标定与范围，退出")
    args = p.parse_args()
    if not np.isfinite(args.step_mm) or not 0 < args.step_mm <= 50:
        p.error("step-mm应在0~50之间")
    if args.plan and (args.real or args.read_only):
        p.error("--plan仅用于离线规划")
    c = load_calibration(args.degrees_per_unit)
    kin = Kinematics(c)
    describe(c)
    if args.inspect:
        return 0
    controller = None
    try:
        if args.real or args.read_only:
            from so101_control.hardware import Controller
            controller = Controller(c,args.port,args.baud)
            raw = controller.read_raw()
            print("当前六关节原始读数：",raw.tolist())
            if args.read_only:
                # Show the estimate even if parked outside the margin, but clearly refuse motion.
                print("当前模型估计XYZ(mm)：",np.round(kin.fk(c.angles(raw)[:5])*1000,2))
                c.check_raw(raw)
                return 0
        else:
            raw = np.array(args.from_raw if args.from_raw else c.zeros,dtype=int)
        q = c.check_raw(raw)
        print("模型估计起点XYZ(mm)：",np.round(kin.fk(q)*1000,2))
        if args.plan:
            axis, mm = args.plan[0].lower(),float(args.plan[1])
            if axis not in AXES or not np.isfinite(mm) or not 0 < abs(mm) <= 200:
                p.error("plan使用x/y/z和非零距离，绝对值不超过200mm")
            plan = kin.plan_line(q,np.array(AXES[axis])*mm/1000)
            report(plan)
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            destination = LOG_DIR/"last_ik_plan.json"
            save_json(destination,{"real_motion_executed":False,"calibration_sources":c.sources,
                "start_mm":(plan.start*1000).tolist(),"target_mm":(plan.target*1000).tolist(),
                "complete":plan.complete,"reason":plan.reason,
                "path_raw":[x["raw"].tolist() for x in plan.points],
                "path_mm":[(x["position"]*1000).tolist() for x in plan.points]})
            return 0
        keys = Keys()
        print("模式：", "真机（尚未上力）" if controller else "仿真（不连接串口）")
        print("W/S前后 A/D左右 R/F上下；P状态；H保持当前位置并启用运动；空格停止；Q退出。")
        print("真机退出会保留保持扭矩，防止重力下落；本程序不控制夹爪开合。")
        quit_requested = False
        def cancelled():
            nonlocal quit_requested
            key = keys.poll()
            if key in ("q","\x1b"):
                quit_requested = True
            return key in ("q","\x1b"," ")
        while not quit_requested:
            key = keys.poll()
            if key in ("q","\x1b"):
                break
            if key == "h" and controller:
                controller.arm()
                raw = controller.wait_stable(cancelled)
                q = c.check_raw(raw)
                print("1~5号已保持且反馈稳定；规划将使用保持后的实际位置。")
            elif key == "p":
                if controller:
                    raw = controller.read_raw()
                    q = c.check_raw(raw)
                print("raw=",raw.tolist(),"模型XYZ(mm)=",np.round(kin.fk(q)*1000,2))
            elif key == " " and controller:
                controller.hold()
                print("已请求保持当前位置。")
            elif key in DIRECTIONS:
                if controller:
                    if not controller.armed:
                        print("先托稳机械臂，按H保持当前姿态，再使用方向键。")
                        continue
                    plan,raw = controller.prepare_plan(kin,np.array(DIRECTIONS[key])*args.step_mm/1000,cancelled)
                    q = c.check_raw(raw)
                else:
                    plan = kin.plan_line(q,np.array(DIRECTIONS[key])*args.step_mm/1000,cancelled=cancelled)
                report(plan)
                if quit_requested:
                    break
                if plan.reason == "用户停止":
                    print("规划已取消，没有下发此路径。")
                    continue
                if controller:
                    from so101_control.hardware import Stopped
                    try:
                        actual = controller.execute(plan,cancelled)
                    except Stopped:
                        print("已停止并请求保持当前位置。")
                        actual = controller.read_raw()
                    raw = actual
                    q = c.check_raw(raw)
                    print("反馈换算XYZ(mm)：",np.round(kin.fk(q)*1000,2))
                elif plan.points:
                    raw[:5] = plan.points[-1]["raw"]
                    q = c.angles(raw)[:5]
                # Discard buffered direction repeats; each next action uses fresh feedback.
                while True:
                    pending = keys.poll()
                    if pending is None:
                        break
                    if pending in ("q","\x1b"):
                        quit_requested = True
            time.sleep(.02)
    finally:
        if controller:
            # execute() already stops on failure; retain its target rather than repeatedly
            # replacing it with the sagged feedback during cleanup.
            controller.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError,OSError,Stopped,KeyboardInterrupt) as exc:
        print("已停止：",exc)
        raise SystemExit(1)
