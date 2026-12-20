"""固定角度旋转的共享轨迹、重力前馈和位置 PID。"""
import xml.etree.ElementTree as ET
from .kinematics import Kinematics, rotation
from .paths import URDF
import math
import time
import numpy as np
from .reference import checked_read


CONTROL_PERIOD = 0.1


def quintic(u):
    """零起止速度、零起止加速度的平滑时间曲线。"""
    u = min(1.0, max(0.0, u))
    return 10*u**3 - 15*u**4 + 6*u**5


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


def goal_for(start,degrees,direction,scale,low,high):
    if direction not in ('cw','ccw') or not math.isfinite(degrees) or not 0<degrees<=90:
        raise ValueError('方向使用cw/ccw，角度在0~90度之间')
    ticks=int(round(degrees/scale))
    if ticks == 0:
        raise ValueError("角度小于可执行刻度")
    goal=int(start)+(ticks if direction=='cw' else -ticks)
    if not low<=goal<=high:
        raise ValueError(f'目标{goal}超出允许范围{low}~{high}')
    return goal


def joint_limits(ctl, sid):
    """硬件、实测与URDF限位的整数交集。"""
    c, i = ctl.calibration, sid-1
    angles = np.array([c.lower[i], c.upper[i]])
    endpoints = c.zeros[i] + np.rad2deg(angles)/c.degrees_per_unit/c.directions[i]
    low = max(checked_read(ctl.bus, sid, 9, 2), int(c.raw_low[i]), math.ceil(min(endpoints)-1e-8))
    high = min(checked_read(ctl.bus, sid, 11, 2), int(c.raw_high[i]), math.floor(max(endpoints)+1e-8))
    return low, high


def gravity_model(cal, raw, index, bias):
    """由保持偏置标定力矩比例。无可靠力矩基准时只保留原偏置。"""
    if not bias:
        return lambda x: 0.
    kin = Kinematics(cal)
    model = ET.parse(URDF)
    names = ("shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link")
    bodies = {}
    for i in range(index, 5):
        link = model.find(f"link[@name='{names[i]}']/inertial")
        mass = float(link.find("mass").get("value"))
        center = np.fromstring(link.find("origin").get("xyz"), sep=" ")
        bodies[i] = center, np.array([0., 0., -9.81 * mass])

    def torque(x):
        pose = np.array(raw, dtype=float)
        pose[index] = x
        q = cal.check_raw(pose)
        p, rot = np.zeros(3), np.eye(3)
        moment = 0.
        for xyz, r, axis, i in kin.chain:
            p = p + rot @ xyz
            rot = rot @ r
            if i == index:
                origin, direction = p, rot @ axis
            if i is not None:
                rot = rot @ rotation(axis, q[i])
            if i in bodies:
                center, force = bodies[i]
                moment += np.cross(p + rot @ center - origin, force) @ direction
        return float(moment)

    initial = torque(raw[index])
    if abs(initial) < .01:
        return lambda x: float(bias)
    return lambda x: float(bias * np.clip(torque(x) / initial, -1., 1.))


class SmoothMove:
    """固定物理终点，每次动作独立初始化速度、保持偏置和积分。"""
    def __init__(self, cal, raw, sid, goal, previous, low, high, duration, *, recovery_hw=None):
        if sid not in range(1, 6):
            raise ValueError("只支持1~5号旋转关节")
        self.recovery_hw = recovery_hw
        self.low, self.high = low, high
        self.sid = sid
        self.raw = np.array(raw, dtype=int)
        self.start = int(raw[sid-1])
        self.goal = goal
        self.check_pose(cal, raw)
        target = self.raw.copy()
        target[sid-1] = goal
        cal.check_raw(target)
        self.command = previous
        self.bias = previous - self.start
        self.direction = 1 if goal > self.start else -1
        self.limit = 10 if sid == 3 else 3
        self.max_lag = 20 if sid == 3 else 12
        if abs(self.bias) > self.max_lag:
            raise ValueError("原保持指令与当前位置偏差过大")
        if not all(low <= v <= high for v in (previous, goal)):
            raise ValueError("关节起点、保持指令或目标超出可用范围")
        self.low, self.high = low, high
        self.duration = max(duration, abs(goal-self.start)*15/51)
        model_raw = self.raw.copy()
        model_raw[sid-1] = np.clip(self.start, low, high)
        model = gravity_model(cal, model_raw, sid-1, self.bias)
        self.ff = lambda x: model(np.clip(x, low, high))
        self.velocity = self.integral = 0.
        self.last = self.start

    def check_pose(self, cal, raw):
        # 只允许当前轴从软件边界外一刻度向内恢复，保留真实反馈。
        i = self.sid-1
        x = raw[i]
        if self.low <= x <= self.high:
            cal.check_raw(raw)
            return
        edge = min(self.high, max(self.low, x))
        if (self.recovery_hw is None or abs(x-edge) > 1
                or not self.recovery_hw[0] <= x <= self.recovery_hw[1]
                or (self.goal-self.start)*(x-edge) >= 0):
            raise ValueError("关节越界，不满足向内恢复条件")
        pose = raw.copy()
        pose[i] = edge
        cal.check_raw(pose)

    def step(self, elapsed, dt, actual):
        if not 0 < dt < .5:
            raise ValueError("反馈采样超时")
        if abs(actual-self.command) > self.max_lag:
            raise ValueError("跟踪误差过大")
        ref = self.start + (self.goal-self.start)*quintic(elapsed/self.duration)
        self.velocity += dt/(.2+dt)*((actual-self.last)/dt-self.velocity)
        self.last = actual
        error = ref-actual
        ff = self.ff(ref)
        lag = abs(actual-self.command)
        if abs(error)>1 and lag<self.max_lag and (self.sid==3 or abs(self.velocity)<3):
            candidate = self.integral + .45*error*dt
            if self.sid == 3:
                self.integral = self.direction*float(np.clip(self.direction*candidate, 0, self.limit))
            else:
                self.integral = float(np.clip(candidate, -self.limit, self.limit))
        correction = .2*error + self.integral - .025*self.velocity
        u = ref + ff + np.clip(correction, -self.limit, self.limit)
        if elapsed >= self.duration and abs(actual-self.goal) <= 1:
            return self.command
        lower = max(self.low, self.command-1, actual-self.max_lag)
        upper = min(self.high, self.command+1, actual+self.max_lag)
        return int(np.clip(round(u), lower, upper))


def health(ctl, sid):
    voltage = checked_read(ctl.bus, sid, 62, 1)
    temp = checked_read(ctl.bus, sid, 63, 1)
    if not 60 <= voltage <= 84 or temp >= 40:
        raise ValueError(f"{sid}号电压或温度异常：{voltage/10}V，{temp}°C")


def execute_move(ctl, move, record, *, monitor_arm=False):
    """调用者负责上力。异常时仅对当前轴尝试恢复带载保持。"""
    sid = move.sid
    i = sid-1
    best = stable = 0
    sent = False
    start = last = progress = time.monotonic()
    try:
        while True:
            time.sleep(CONTROL_PERIOD)
            raw = ctl.read_raw()
            move.check_pose(ctl.calibration, raw)
            if np.max(np.abs(np.delete(raw-move.raw, i))) > 4:
                raise ValueError("其他关节发生偏移")
            for motor in (range(1, 6) if monitor_arm else (sid,)):
                if checked_read(ctl.bus, motor, 40, 1) != 1:
                    raise ValueError(f"{motor}号关节意外卸力")
            health(ctl, sid)
            now = time.monotonic()
            elapsed = now-start
            actual = int(raw[i])
            advance = (actual-move.start)*move.direction
            if not move.low <= actual <= move.high and (best > 0 or elapsed > 3):
                raise ValueError("再次越界或回程超时")
            if advance < best-3 or (actual-move.goal)*move.direction > 3:
                raise ValueError("反向移动或越过目标")
            if advance > best or abs(move.command-actual) <= (6 if sid==3 else 3):
                progress = now
            best = max(best, advance)
            if now-progress > 3 and abs(actual-move.goal)>2:
                raise ValueError("持续无进展")
            if elapsed > move.duration+6:
                raise ValueError("运动超时")
            command = move.step(elapsed, now-last, actual)
            last = now
            record["samples"].append(dict(elapsed_s=round(elapsed, 4), raw=raw.tolist(),
                                          command=command, integral=move.integral))
            if command != move.command:
                sent = True
                packet_position(ctl, sid, command)
                move.command = command
                stable = 0
            elif elapsed >= move.duration and abs(actual-move.goal)<=2 and advance>0:
                stable += 1
                if stable >= 12 and np.ptp([s["raw"][i] for s in record["samples"][-12:]])<=1:
                    return
            else:
                stable = 0
    except (Exception, KeyboardInterrupt):
        if sent:
            try:
                actual = checked_read(ctl.bus, sid, 56, 2)
                hold = actual + move.bias
                if not move.low <= hold <= move.high:
                    raise ValueError("保持位置超出限位")
                packet_position(ctl, sid, hold)
                record["stop_hold"] = hold
            except (OSError, ValueError) as exc:
                record["hold_error"] = str(exc)
                print("保持失败", exc)
        raise


def execute_synchronized_move(ctl, moves, record, *, monitor_arm=True):
    """同时执行同一时长的多个 SmoothMove，共用时间轴但各轴保留独立反馈闭环。

    多个轴使用同一个五次时间曲线起步、减速和停止。每个轴仍单独检查跟踪误差、
    方向、越界、扭矩、温度和进度；任一轴不安全时立即停止发送并尝试恢复各轴
    的带载保持。调用者负责事先上力并确认起始姿态。
    """
    if not moves:
        return
    ids = [move.sid for move in moves]
    if len(set(ids)) != len(ids) or any(sid not in range(1, 6) for sid in ids):
        raise ValueError("同步运动的关节编号重复或不受支持")
    duration = moves[0].duration
    if any(abs(move.duration - duration) > 1e-9 for move in moves):
        raise ValueError("同步运动的关节时长必须相同")
    raw0 = np.asarray(moves[0].raw, dtype=int)
    if any(not np.array_equal(np.asarray(move.raw, dtype=int), raw0) for move in moves):
        raise ValueError("同步运动的起始姿态不一致")

    active = set(ids)
    best = {sid: 0 for sid in ids}
    started = time.monotonic()
    # 有预载保持偏置的轴在起步前可能暂时离原保持目标较远，反馈抖动也会被
    # 误当成“已前进”。等到控制器真的发出不同于原保持目标的指令时，才开始
    # 该轴的“无进展”计时；总超时仍然从同步运动开始计。
    motion_started = {sid: False for sid in ids}
    progress = {sid: None for sid in ids}
    sent = False
    stable = 0
    start = last = started
    try:
        while True:
            time.sleep(CONTROL_PERIOD)
            raw = ctl.read_raw()
            ctl.calibration.check_raw(raw)
            for i in range(5):
                if i + 1 not in active and abs(int(raw[i]) - int(raw0[i])) > 4:
                    raise ValueError(f"{i+1}号非运动关节发生偏移")
            for motor in (range(1, 6) if monitor_arm else ids):
                if checked_read(ctl.bus, motor, 40, 1) != 1:
                    raise ValueError(f"{motor}号关节意外卸力")
            for move in moves:
                health(ctl, move.sid)

            now = time.monotonic()
            elapsed = now - start
            if elapsed > duration + 6:
                raise ValueError("同步运动超时")
            outputs = {}
            for move in moves:
                sid = move.sid
                actual = int(raw[sid - 1])
                advance = (actual - move.start) * move.direction
                if advance < best[sid] - 3 or (actual - move.goal) * move.direction > 3:
                    raise ValueError(f"{sid}号反向移动或越过目标")
                outputs[sid] = move.step(elapsed, now - last, actual)
                # 原保持偏置是已知的带载静差，不应被当成新增的跟踪落后。
                tolerance = max(6 if sid == 3 else 3, abs(move.bias))
                if not motion_started[sid] and outputs[sid] != move.command:
                    motion_started[sid] = True
                    progress[sid] = now
                if (advance > best[sid] or abs(move.command - actual) <= tolerance or
                        outputs[sid] != move.command):
                    progress[sid] = now
                best[sid] = max(best[sid], advance)
                if (motion_started[sid] and progress[sid] is not None and
                        now - progress[sid] > 3 and abs(actual - move.goal) > 2):
                    raise ValueError(f"{sid}号持续无进展")
            last = now
            record["samples"].append(dict(
                elapsed_s=round(elapsed, 4), raw=raw.tolist(),
                commands={str(sid): outputs[sid] for sid in ids},
                integrals={str(move.sid): move.integral for move in moves}))

            changed = False
            for move in moves:
                command = outputs[move.sid]
                if command != move.command:
                    sent = True
                    packet_position(ctl, move.sid, command)
                    move.command = command
                    changed = True
            if changed:
                stable = 0
            elif elapsed >= duration and all(
                    abs(int(raw[m.sid - 1]) - m.goal) <= 2 and
                    (int(raw[m.sid - 1]) - m.start) * m.direction > 0 for m in moves):
                stable += 1
                if stable >= 12 and all(
                        np.ptp([sample["raw"][m.sid - 1]
                                for sample in record["samples"][-12:]]) <= 1 for m in moves):
                    return
            else:
                stable = 0
    except (Exception, KeyboardInterrupt):
        holds = {}
        if sent:
            for move in moves:
                try:
                    actual = checked_read(ctl.bus, move.sid, 56, 2)
                    hold = actual + move.bias
                    if not move.low <= hold <= move.high:
                        raise ValueError("保持位置超出限位")
                    packet_position(ctl, move.sid, hold)
                    holds[str(move.sid)] = hold
                except (OSError, ValueError) as exc:
                    record.setdefault("hold_errors", {})[str(move.sid)] = str(exc)
                    print("保持失败", exc)
        if holds:
            record["stop_hold"] = holds
        raise
