import math
import time
import numpy as np
from .reference import checked_read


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
