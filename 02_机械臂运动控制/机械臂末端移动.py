"""单次末端运动：默认只读规划；--execute 才保持、等待稳定、重新规划并执行。"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime,timedelta,timezone
import time
import numpy as np
from so101_control.paths import MOTION_LOG as LOG_DIR
from so101_control.reference import save_json,stamp
from so101_control.calibration import load_calibration
from so101_control.kinematics import Kinematics
from so101_control.hardware import Controller,Stopped


def main():
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis",choices=("x","y","z"),default="z")
    parser.add_argument("--mm",type=float)
    parser.add_argument("--target-mm",type=float,nargs=3,
                        help="终点控制使用绝对模型XYZ毫米坐标，继续修正之前记录的同一目标")
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--final-only",action="store_true",
                        help="只控制末端最终XYZ位置，基于反馈修正目标，不检查中途直线误差")
    parser.add_argument("--tolerant",action="store_true",
                        help="小的舵机跟踪误差不暂停；持续检查实测关节范围和末端10mm横向偏差")
    parser.add_argument("--port",default="COM3")
    args=parser.parse_args()
    if args.target_mm is None and (args.mm is None or not np.isfinite(args.mm) or not 0<abs(args.mm)<=200):
        parser.error("距离必须是非零有限数，绝对值不超过200mm")
    if args.target_mm is not None and (not args.final_only or not args.execute or
                                       not np.all(np.isfinite(args.target_mm))):
        parser.error("--target-mm仅支持--final-only --execute，且XYZ必须为有限值")
    if args.final_only and not args.execute:
        parser.error("--final-only需要同时指定--execute")
    c=load_calibration();kin=Kinematics(c)
    ctl=Controller(c,args.port)
    delta=np.eye(3)[("x","y","z").index(args.axis)]*(args.mm or 0)/1000
    name=datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path=LOG_DIR/f"motion_{args.axis}_{name}.json"
    record={"started_at":stamp(),"requested_delta_mm":(delta*1000).tolist(),
            "absolute_target_mm":args.target_mm,
            "execute_requested":args.execute,"tolerant":args.tolerant,
            "final_only":args.final_only,"calibration_sources":c.sources,
            "status":"preparing","external_distance_verified":False}
    p0=None
    try:
        if args.final_only:
            print("保持当前位置 -> 等反馈稳定 -> 读取实际起点 -> 求最终位置IK",flush=True)
            ctl.arm()
            raw=ctl.wait_stable()
            p0=kin.fk(c.check_raw(raw))
            target=np.array(args.target_mm)/1000 if args.target_mm is not None else p0+delta
            delta=target-p0
            record["requested_delta_mm"]=(delta*1000).tolist()
            record.update(preparation=ctl.last_preparation,raw_start=raw.tolist(),
                          start_fk_mm=(p0*1000).tolist(),target_fk_mm=(target*1000).tolist(),
                          status="executing")
            save_json(path,record)
            print("稳定后的实际起点raw：",raw.tolist(),flush=True)
            actual=ctl.execute_final(kin,target)
            time.sleep(.3)
            actual=ctl.read_raw()
            final_position=kin.fk(c.check_raw(actual))
            error_mm=float(np.linalg.norm(final_position-target)*1000)
            record.update(status="executed" if error_mm<=5 else "partial",
                          raw_after=actual.tolist(),
                          feedback_fk_delta_mm=((final_position-p0)*1000).tolist(),
                          final_error_mm=error_mm)
            print("反馈换算位移mm：",np.round(record["feedback_fk_delta_mm"],3).tolist(),flush=True)
            print(f"最终目标偏差：{error_mm:.3f}mm",flush=True)
            return 0 if record["status"]=="executed" else 1
        if args.execute:
            print("保持当前位置 -> 等反馈稳定 -> 读取实际起点 -> 规划",flush=True)
            plan,raw=ctl.prepare_plan(kin,delta)
            record["preparation"]=ctl.last_preparation
        else:
            raw=ctl.read_raw();q=c.check_raw(raw)
            plan=kin.plan_line(q,delta)
        p0=plan.start
        record.update(raw_start=raw.tolist(),start_fk_mm=(p0*1000).tolist(),
                      plan_complete=plan.complete,plan_reason=plan.reason,
                      waypoint_count=len(plan.points),planned_along_mm=plan.completed_m*1000,
                      planned_lateral_mm=plan.max_lateral_m*1000,status="planned")
        save_json(path,record)
        print("稳定后的实际起点raw：",raw.tolist(),flush=True)
        print(f"规划{len(plan.points)}点，完整={plan.complete}，预计沿轴{plan.completed_m*1000:.3f}mm",flush=True)
        if not args.execute:
            return 0
        if not plan.points:
            raise ValueError("IK 无解：没有可执行连续路径")
        if not plan.complete:
            print("[IK 无解] 只执行原方向连续可达部分：",plan.reason,flush=True)
        if args.tolerant:
            # The loaded arm may settle between the first plan and the first
            # command. Use the latest feedback as the motion origin.
            latest=ctl.read_raw();latest_q=c.check_raw(latest)
            if np.linalg.norm(kin.fk(latest_q)-plan.start)>.001:
                plan=kin.plan_line(latest_q,delta)
                if not plan.points:
                    raise ValueError("最新实际位置上的IK无解")
                p0=plan.start
                record.update(raw_start=latest.tolist(),start_fk_mm=(p0*1000).tolist(),
                              plan_complete=plan.complete,plan_reason=plan.reason,
                              waypoint_count=len(plan.points),planned_along_mm=plan.completed_m*1000,
                              planned_lateral_mm=plan.max_lateral_m*1000,
                              replanned_at_execution=True)
                print("起点有变化，已从最新实际位置重算路径：",latest.tolist(),flush=True)
        record["status"]="executing";save_json(path,record)
        print("执行路径（规划后不再重新保持或上力）。",flush=True)
        actual=ctl.execute(plan,tolerant=args.tolerant)
        time.sleep(.3)
        actual=ctl.read_raw();q=c.check_raw(actual)
        feedback=kin.fk(q)-p0
        direction=delta/np.linalg.norm(delta)
        along=float(feedback@direction)
        lateral=float(np.linalg.norm(feedback-direction*along))
        complete=plan.complete and along>=plan.requested_m-.002 and lateral<=.003
        record.update(status="executed" if complete else "partial",raw_after=actual.tolist(),
                      feedback_fk_delta_mm=(feedback*1000).tolist(),
                      feedback_along_mm=along*1000,feedback_lateral_mm=lateral*1000)
        if not complete:
            record["error"]="实际末端未达到完整路径终点或偏离直线超过3mm"
        print("反馈换算位移mm：",np.round(record["feedback_fk_delta_mm"],3).tolist(),flush=True)
        if not complete:
            print("实际位移未达到完整路径要求：",record["error"],flush=True)
    except (ValueError,OSError,Stopped,KeyboardInterrupt) as exc:
        record.update(status="stopped",error=str(exc))
        print("已停止：",exc,flush=True)
    finally:
        record["preparation"]=getattr(ctl,"last_preparation",None)
        record["execution"]=getattr(ctl,"last_execution",None)
        # No second hold write on cleanup: retain the goal from prepare/execute's stop handling.
        try:
            actual=ctl.read_raw();record["final_raw"]=actual.tolist()
            if p0 is not None:
                record["final_fk_delta_mm"]=((kin.fk(c.angles(actual)[:5])-p0)*1000).tolist()
                print("最终反馈换算位移mm：",np.round(record["final_fk_delta_mm"],3).tolist(),flush=True)
        except (ValueError,OSError) as exc:
            record["final_read_error"]=str(exc)
        ctl.close();record["ended_at"]=stamp();save_json(path,record)
        print("记录：",path,flush=True)
    return 0 if record["status"]=="executed" else 1


if __name__=="__main__":
    raise SystemExit(main())
