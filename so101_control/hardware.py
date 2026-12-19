"""SCS215协议1位置控制。只写目标位置和1字节扭矩开关；不写EEPROM。"""
import time
import numpy as np
from .communication import Bus
from .reference import checked_read


class Stopped(Exception):
    pass


class Controller:
    def __init__(self, calibration, port="COM3", baud=1_000_000):
        self.calibration = calibration
        self.bus = Bus(port,baud)
        self.armed = False
        self.enabled_ids = []
        self.last_preparation = None
        self.last_execution = None

    def close(self):
        # Retain holding torque to avoid an uncommanded gravity drop on process exit.
        self.bus.close()

    def read_raw(self):
        values = []
        for sid in range(1,7):
            if checked_read(self.bus,sid,5,1) != sid or checked_read(self.bus,sid,3,2) != 1315:
                raise ValueError(f"{sid}号编号/型号不匹配")
            value = checked_read(self.bus,sid,56,2)
            if not 0 <= value <= 1023:
                raise ValueError(f"{sid}号位置越界")
            values.append(value)
        return np.array(values)

    def _packet(self, sid, instruction, params):
        body = [sid,len(params)+2,instruction,*params]
        self.bus.ser.reset_input_buffer()
        self.bus.ser.write(bytes([255,255,*body,(~sum(body))&255]))
        self.bus.ser.flush()

    def _write(self,sid,address,value,size):
        if not (1<=sid<=5 and ((address==40 and size==1 and value in (0,1)) or
                               (address==42 and size==2 and 0<=value<=1023))):
            raise ValueError("拒绝未允许的控制寄存器写入")
        self._packet(sid,3,[address,*int(value).to_bytes(size,"big")])
        # Read back the register: supports devices configured not to acknowledge writes.
        time.sleep(.01)
        actual = checked_read(self.bus,sid,address,size)
        if actual != value:
            raise ValueError(f"{sid}号写入地址{address}未读回确认：{actual} != {value}")

    def arm(self, *, preserve_hold=False):
        raw = self.read_raw()
        self.calibration.check_raw(raw)
        ids = list(range(1, 6))
        if preserve_hold:
            # 已上力的轴保留带载支撑偏置，不用反馈值覆盖其目标。
            states = {sid: checked_read(self.bus, sid, 40, 1) for sid in ids}
            if any(value not in (0, 1) for value in states.values()):
                raise ValueError("未知扭矩状态")
            ids = [sid for sid in ids if not states[sid]]
        # Stage present position before enabling any axis; never power into a stale target.
        for sid in ids:
            self._write(sid,42,int(raw[sid-1]),2)
        try:
            for sid in ids:
                self._write(sid,40,1,1)
                self.enabled_ids.append(sid)
        except (ValueError,OSError):
            self.armed = False
            raise
        self.armed = True

    def send(self,raw):
        if not self.armed:
            raise ValueError("尚未按H开始保持当前位置")
        raw = np.asarray(raw,dtype=int)
        if raw.shape != (5,) or np.any(raw<self.calibration.raw_low[:5]) or np.any(raw>self.calibration.raw_high[:5]):
            raise ValueError("拒绝越界目标")
        params = [42,2]
        for sid,value in enumerate(raw,1):
            params.extend([sid,*int(value).to_bytes(2,"big")])
        self._packet(254,0x83,params)

    def send_timed(self,raw,time_ms=800):
        """SCSCL six-byte position/time/speed sync write, with register readback."""
        if not self.armed:
            raise ValueError("关节未上力")
        raw = np.asarray(raw,dtype=int)
        if raw.shape != (5,) or not 100 <= time_ms <= 2000:
            raise ValueError("无效的五关节目标或运动时间")
        self.calibration.check_raw(np.r_[raw,self.calibration.zeros[5]])
        params = [42,6]
        for sid,value in enumerate(raw,1):
            lower = checked_read(self.bus,sid,9,2)
            upper = checked_read(self.bus,sid,11,2)
            if not lower <= value <= upper:
                raise ValueError(f"{sid}号目标{value}超出硬件角度范围{lower}~{upper}")
            params.extend([sid,*int(value).to_bytes(2,"big"),
                           *int(time_ms).to_bytes(2,"big"),0,0])
        self._packet(254,0x83,params)
        time.sleep(.03)
        for sid,value in enumerate(raw,1):
            if [checked_read(self.bus,sid,a,2) for a in (42,44,46)] != [int(value),time_ms,0]:
                raise ValueError(f"{sid}号位置/时间/速度未完整读回")

    def execute_final(self,kinematics,target,tolerance_m=.005,max_rounds=8):
        """Control only the Cartesian endpoint, correcting from measured pose."""
        target = np.asarray(target,dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("无效末端目标")
        self.last_execution={"mode":"final_only","target_mm":(target*1000).tolist(),
                             "rounds":[],"reached":False}
        try:
            for number in range(max_rounds):
                actual=self.read_raw()
                q=self.calibration.check_raw(actual)
                position=kinematics.fk(q)
                error=float(np.linalg.norm(target-position))
                if error<=tolerance_m:
                    time.sleep(.5)
                    settled=self.read_raw()
                    settled_error=float(np.linalg.norm(
                        target-kinematics.fk(self.calibration.check_raw(settled))))
                    if settled_error<=tolerance_m:
                        self.last_execution["reached"]=True
                        break
                    actual=settled
                    q=self.calibration.check_raw(actual)
                    position=kinematics.fk(q)
                    error=settled_error
                solution=kinematics.ik(target,q,iterations=500,neighborhood_deg=120)
                if solution is None:
                    raise ValueError("最终位置IK无解")
                goal=self.calibration.raw(np.r_[solution,0.])[:5]
                self.calibration.check_raw(np.r_[goal,actual[5]])
                delta_raw=goal-actual[:5]
                lead=min(number*6,18)
                command=actual[:5]+np.clip(delta_raw+np.sign(delta_raw)*lead,-40,40)
                if np.array_equal(command,actual[:5]):
                    raise ValueError("目标仍有偏差，但关节目标不再变化")
                entry={"round":number+1,"start_raw":actual.tolist(),
                       "start_fk_mm":(position*1000).tolist(),"error_mm":error*1000,
                       "ik_goal_raw":goal.tolist(),"command_raw":command.tolist(),
                       "lead_units":lead,
                       "feedback":[]}
                self.last_execution["rounds"].append(entry)
                self.send_timed(command)
                near_target=False
                for _ in range(12):
                    time.sleep(.1)
                    actual=self.read_raw()
                    q=self.calibration.check_raw(actual)
                    for sid in range(1,6):
                        if checked_read(self.bus,sid,40,1)!=1:
                            raise ValueError(f"{sid}号扭矩意外关闭")
                    position=kinematics.fk(q)
                    remaining=float(np.linalg.norm(target-position))
                    entry["feedback"].append({"raw":actual.tolist(),
                                              "fk_mm":(position*1000).tolist(),
                                              "error_mm":remaining*1000})
                    if remaining<=tolerance_m:
                        near_target=True
                        break
                if near_target:
                    # Keep the commanded goal active while checking whether
                    # the loaded arm settles at the endpoint.
                    time.sleep(.5)
                    settled=self.read_raw()
                    settled_error=float(np.linalg.norm(
                        target-kinematics.fk(self.calibration.check_raw(settled))))
                    entry["settled_error_mm"]=settled_error*1000
                    if settled_error<=tolerance_m:
                        self.last_execution["reached"]=True
                        break
            if not self.last_execution["reached"]:
                self.hold()
            final=self.read_raw()
            self.last_execution["final_raw"]=final.tolist()
            self.last_execution["final_error_mm"]=float(
                np.linalg.norm(target-kinematics.fk(self.calibration.check_raw(final)))*1000)
            return final
        except (ValueError,OSError,Stopped,KeyboardInterrupt):
            try:
                self.hold()
            except (ValueError,OSError):
                pass
            raise

    def hold(self):
        if not self.armed:
            return
        raw = self.read_raw()
        self.calibration.check_raw(raw)
        self.send(raw[:5])

    def wait_stable(self,cancelled=lambda:False,timeout=5.0):
        """观察实际位置稳定，不要求实际位置与目标完全重合，不反复重写保持目标。"""
        started = time.monotonic()
        samples = []
        self.last_preparation = {"stable":False,"samples":[]}
        while time.monotonic()-started < timeout:
            if cancelled():
                raise Stopped("用户停止")
            actual = self.read_raw()
            self.calibration.check_raw(actual)
            for sid in range(1,6):
                if checked_read(self.bus,sid,40,1) != 1:
                    raise ValueError(f"{sid}号未处于保持状态")
            samples.append(actual.copy())
            self.last_preparation["samples"].append(actual.tolist())
            if time.monotonic()-started >= .6 and len(samples)>=5:
                window = np.array(samples[-5:])
                if np.all(np.ptp(window[:,:5],axis=0)<=1):
                    self.last_preparation.update({"stable":True,"settled_raw":actual.tolist(),
                        "stable_samples":window.tolist(),"wait_seconds":time.monotonic()-started}
                    )
                    return actual
            time.sleep(.1)
        raise ValueError("保持后5秒内位置仍不稳定，未规划或下发路径")

    def prepare_plan(self,kinematics,delta,cancelled=lambda:False):
        """唯一真机规划入口：保持 -> 稳定 -> 实际起点 -> IK，不使用保持前的起点。"""
        if self.armed:
            self.hold()
        else:
            self.arm()
        raw = self.wait_stable(cancelled)
        q = self.calibration.check_raw(raw)
        plan = kinematics.plan_line(q,delta,cancelled=cancelled)
        return plan,raw

    def execute(self,plan,cancelled=lambda:False,rate=10,tolerant=False):
        from .kinematics import Kinematics
        kin = Kinematics(self.calibration)
        previous = self.read_raw()
        q = self.calibration.check_raw(previous)
        if np.linalg.norm(kin.fk(q)-plan.start) > (.010 if tolerant else .002):
            raise ValueError("当前末端位置与规划起点不一致，请重新规划")
        direction = (plan.target-plan.start)/plan.requested_m
        self.last_execution = {"completed_frames":0,"last_command":None,
                               "last_actual":previous.tolist(),"tolerant":tolerant,
                               "max_feedback_lateral_mm":0.,"max_feedback_along_mm":0.}
        try:
            for point in plan.points:
                target = point["raw"]
                origin = previous[:5].copy()
                if tolerant and np.max(np.abs(target-origin)) > 40:
                    raise ValueError("实际关节与后续IK目标相差超过40单位，停止追赶")
                count = 1 if tolerant else max(1,int(np.ceil(np.max(np.abs(target-origin))/2)))
                for i in range(1,count+1):
                    if cancelled():
                        raise Stopped("用户停止")
                    command = np.rint(origin+(target-origin)*i/count).astype(int)
                    self.last_execution["last_command"] = command.tolist()
                    self.send(command)
                    start = time.monotonic()
                    # Wait for actual position feedback, with a finite timeout and stop polling.
                    while True:
                        if cancelled():
                            raise Stopped("用户停止")
                        actual = self.read_raw()
                        self.last_execution["last_actual"] = actual.tolist()
                        q_actual = self.calibration.check_raw(actual)
                        relative = kin.fk(q_actual)-plan.start
                        lateral = np.linalg.norm(relative-direction*float(relative@direction))
                        along = float(relative@direction)
                        self.last_execution["max_feedback_lateral_mm"] = max(
                            self.last_execution["max_feedback_lateral_mm"],float(lateral)*1000)
                        self.last_execution["max_feedback_along_mm"] = max(
                            self.last_execution["max_feedback_along_mm"],along*1000)
                        lateral_limit = .010 if tolerant else .004
                        if lateral > lateral_limit:
                            raise ValueError(f"反馈换算轨迹偏离直线超过{lateral_limit*1000:g}mm，停止后续轨迹")
                        if tolerant and (along < -.010 or along > plan.requested_m+.010):
                            raise ValueError("反馈换算末端运动超出起点/终点10mm，停止后续轨迹")
                        for sid in range(1,6):
                            if checked_read(self.bus,sid,40,1) != 1:
                                raise ValueError(f"{sid}号扭矩意外关闭")
                        # Loaded SCS215 joints have shown a stable 3-5 tick
                        # offset. Cartesian path checks below remain active.
                        if tolerant or np.max(np.abs(actual[:5]-command)) <= 5:
                            break
                        if time.monotonic()-start > 1.5:
                            goals = [checked_read(self.bus,sid,42,2) for sid in range(1,6)]
                            self.last_execution["timeout_goal_registers"] = goals
                            raise ValueError("位置反馈未跟上目标，停止后续轨迹；"
                                             f"发送目标={command.tolist()}，"
                                             f"目标寄存器={goals}，实际位置={actual[:5].tolist()}")
                        time.sleep(.02)
                    while time.monotonic()-start < 1/rate:
                        if cancelled():
                            raise Stopped("用户停止")
                        time.sleep(.01)
                    previous = actual
                    self.last_execution["completed_frames"] += 1
                    if tolerant and along >= plan.requested_m-.002:
                        self.hold()
                        return self.read_raw()
            if tolerant:
                self.hold()
            return self.read_raw()
        except (ValueError,OSError,Stopped,KeyboardInterrupt):
            try:
                self.hold()
            except (ValueError,OSError):
                pass
            raise
