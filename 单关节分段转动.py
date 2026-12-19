"""单关节SCS215运动，默认只读计算；--execute才执行。

方向依据飞特SCS215规格书7-9：Clockwise(0->1024)，仅用于phase=0的当前型号。
仅对指定关节写Goal_Position、Running_Time和Running_Speed，
不改PID、扭矩上限、EEPROM或其他关节目标。
"""
import argparse
from datetime import datetime,timedelta,timezone
import math
import sys
import time
import numpy as np
from 舵机角度标定 import LOG_DIR,checked_read,save_json,stamp
from so101_control.calibration import load_calibration
from so101_control.hardware import Controller


def goal_for(start,degrees,direction,scale,low,high):
    if direction not in ('cw','ccw') or not math.isfinite(degrees) or not 0<degrees<=90:
        raise ValueError('方向使用cw/ccw，角度在0~90度之间')
    ticks=int(round(degrees/scale))
    goal=int(start)+(ticks if direction=='cw' else -ticks)
    if not low<=goal<=high:
        raise ValueError(f'目标{goal}超出允许范围{low}~{high}')
    return goal


def tracking_guard(actual,command,start,goal,low,high):
    if not low<=actual<=high:
        raise ValueError(f'实际位置{actual}越界')
    if abs(actual-command)>12:
        raise ValueError(f'单关节跟踪滞后超过12单位：目标{command}，实际{actual}')
    direction=1 if goal>start else -1
    if (actual-start)*direction < -12:
        raise ValueError('实际移动方向与目标相反')
    if (actual-goal)*direction > 3:
        raise ValueError('实际位置超过最终目标3个单位')


def main():
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--id',type=int,choices=range(1,6),required=True)
    ap.add_argument('--direction',choices=('cw','ccw'),required=True)
    ap.add_argument('--degrees',type=float,required=True)
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    c=load_calibration();ctl=Controller(c)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path=LOG_DIR/('joint_motion_'+datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')+'.json')
    r={'at':stamp(),'id':args.id,'direction':args.direction,'requested_degrees':args.degrees,
       'scale_degrees_per_unit':c.degrees_per_unit,'execute_requested':args.execute,
       'status':'checking','samples':[],'external_angle_verified':False}
    start=goal=None
    try:
        samples=[ctl.read_raw() for _ in range(3)]
        if np.any(np.ptp(np.array(samples),axis=0)>3):
            raise ValueError('初始位置尚未稳定')
        raw=samples[-1];c.check_raw(raw)
        sid=args.id;idx=sid-1
        if checked_read(ctl.bus,sid,18,1)!=0:
            raise ValueError('Phase非0，无法沿用默认方向约定')
        if checked_read(ctl.bus,sid,40,1)!=1:
            raise ValueError('所选关节未上力；此单关节工具不自动改变扭矩状态')
        hardware_low=checked_read(ctl.bus,sid,9,2)
        hardware_high=checked_read(ctl.bus,sid,11,2)
        low=max(c.raw_low[idx],hardware_low);high=min(c.raw_high[idx],hardware_high)
        start=int(raw[idx]);goal=goal_for(start,args.degrees,args.direction,c.degrees_per_unit,low,high)
        r.update(start_raw=start,goal_raw=goal,allowed_raw=[int(low),int(high)],status='planned')
        save_json(path,r)
        print(f'{sid}号：起点{start}，目标{goal}，标称角度变化{(goal-start)*c.degrees_per_unit:.3f}度',flush=True)
        if args.execute:
            r['status']='executing';save_json(path,r)
            # A two-tick target offset did not move this loaded joint. Give each
            # command up to 40 ticks of lead, then choose the next command from
            # measured position. Time=800ms, speed=0 follows SCSCL WritePos.
            actual=start
            for segment in range(12):
                if abs(actual-goal)<=3:
                    break
                direction=1 if goal>start else -1
                command=actual+direction*min(40,abs(goal-actual))
                payload=[42,*command.to_bytes(2,'big'),*int(800).to_bytes(2,'big'),0,0]
                ctl._packet(sid,3,payload)
                time.sleep(.03)
                if [checked_read(ctl.bus,sid,a,2) for a in (42,44,46)]!=[command,800,0]:
                    raise ValueError('位置/时间/速度未完整读回')
                segment_start=actual
                for _ in range(16):
                    time.sleep(.1)
                    current=ctl.read_raw();c.check_raw(current)
                    if checked_read(ctl.bus,sid,40,1)!=1:
                        raise ValueError('所选关节扭矩意外关闭')
                    actual=int(current[idx])
                    r['samples'].append({'at':stamp(),'segment':segment+1,
                                         'command':command,'raw':current.tolist()})
                    if not low<=actual<=high or (actual-start)*direction < -12:
                        raise ValueError('实际位置越界或朝反方向移动')
                    if (actual-goal)*direction>3:
                        raise ValueError('实际位置超过最终目标3个单位')
                    if abs(actual-goal)<=3:
                        break
                print(f'第{segment+1}段：发送{command}，实际{actual}',flush=True)
                save_json(path,r)
                if abs(actual-goal)<=3:
                    break
                if (actual-segment_start)*direction<3:
                    raise ValueError('目标已接收，但关节在1.6秒内前进不足3单位')
            r['status']='reached' if abs(actual-goal)<=3 else 'command_completed_with_error'
        else:
            r['status']='planned_only'
    except (ValueError,OSError,KeyboardInterrupt) as exc:
        r.update(status='stopped',error=str(exc))
        print('已停止：',exc,flush=True)
        if r.get('execute_requested') and r.get('samples'):
            try:
                value=checked_read(ctl.bus,args.id,56,2)
                if c.raw_low[args.id-1]<=value<=c.raw_high[args.id-1]:
                    ctl._write(args.id,42,value,2)
            except (ValueError,OSError) as hold_error:
                r['stop_hold_error']=str(hold_error)
    finally:
        try:
            actual=checked_read(ctl.bus,args.id,56,2)
            r['final_raw']=actual
            if start is not None:
                r['feedback_angle_delta_deg']=(actual-start)*c.degrees_per_unit
                print(f'最终位置{actual}，反馈换算转角{r["feedback_angle_delta_deg"]:.3f}度',flush=True)
        except (ValueError,OSError) as exc:r['final_read_error']=str(exc)
        ctl.close();r['ended_at']=stamp();save_json(path,r)
        print('记录：',path,flush=True)
    return 0 if r['status'] in ('reached','planned_only') else 1


if __name__=='__main__':
    raise SystemExit(main())
