from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import xml.etree.ElementTree as ET

from .paths import CALIBRATION_DIR, URDF

DATA = CALIBRATION_DIR / "measurements.json"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def model():
    return {j.attrib["name"]: j for j in ET.parse(URDF).getroot().findall("joint")}


def limits(name):
    el = model()[name].find("limit")
    return tuple(math.degrees(float(el.attrib[k])) for k in ("lower", "upper"))


def load_data():
    digest = hashlib.sha256(URDF.read_bytes()).hexdigest()
    if DATA.exists():
        data = json.loads(DATA.read_text(encoding="utf-8"))
        if data["urdf_sha256"] != digest:
            raise ValueError("URDF 已改变，请归档旧 measurements.json 后重新采集")
        return data
    return {"format": "scs215_measurements_v1", "model": "SCS215",
            "urdf_sha256": digest, "points": [], "ranges": []}


def save_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def checked_read(bus, sid, addr, size):
    result = bus.read_register(sid, addr, size)
    if result is None:
        raise ValueError(f"{sid}号地址0x{addr:02X}无有效回包，原始字节={bus.last_raw.hex(' ')}")
    value, alarm = result
    if alarm:
        raise ValueError(f"{sid}号报警字节0x{alarm:02X}，停止采集")
    return value


def read_position(bus, sid, require_unpowered=True):
    if checked_read(bus, sid, 0x05, 1) != sid:
        raise ValueError("ID 寄存器与应答编号不一致")
    if require_unpowered and checked_read(bus, sid, 0x28, 1) != 0:
        raise ValueError("所选关节扭矩尚未关闭；此工具不切换扭矩，请先托住并按设备流程卸力")
    value = checked_read(bus, sid, 0x38, 2)
    if not 0 <= value <= 1023:
        raise ValueError(f"位置{value}超出0~1023，不自动取模或修正")
    return value


def stable_position(bus, sid):
    samples = []
    for _ in range(9):
        samples.append(read_position(bus, sid))
        time.sleep(.03)
    if max(samples) - min(samples) > 3:
        raise ValueError("位置未稳定或跨编码边界，请停稳后重试")
    return statistics.median(samples), samples


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
            [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]]


def inspect_model():
    joints = model()
    poses = {"base_link": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0])}
    pending = list(joints.values())
    print("全零模型姿态：各关节q=0，轴向和坐标均表达在base_link中。")
    while pending:
        progressed = False
        for j in pending[:]:
            parent = j.find("parent").attrib["link"]
            if parent not in poses:
                continue
            rp, pp = poses[parent]
            origin = j.find("origin")
            xyz = [float(v) for v in origin.attrib.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in origin.attrib.get("rpy", "0 0 0").split()]
            rot = matmul(rp, rpy_matrix(*rpy))
            pos = [a+b for a, b in zip(pp, matvec(rp, xyz))]
            poses[j.find("child").attrib["link"]] = (rot, pos)
            if j.attrib["name"] in NAMES:
                name = j.attrib["name"]
                axis = matvec(rot, [float(v) for v in j.find("axis").attrib["xyz"].split()])
                print(f"ID{NAMES.index(name)+1} {name}: 限位{limits(name)}, "
                      f"正轴={[round(v, 4) for v in axis]}, "
                      f"关节中心mm={[round(v*1000, 2) for v in pos]}")
            pending.remove(j)
            progressed = True
        if not progressed:
            raise ValueError("URDF 存在未连接关节")
    print("正向遵循绕正轴的右手定则；姿态改变后，轴在基座中的方向也会改变。")
    print("这些是模型基准，不是当前实物位置。URDF网格assets未包含在此目录。")


def fit_joint(data, sid, margin=5.0, tolerance=2.0):
    points = [p for p in data["points"] if p["id"] == sid]
    train = [p for p in points if p["role"] == "fit"]
    test = [p for p in points if p["role"] == "validation"]
    if len(train) < 2 or not test:
        raise ValueError("至少需要两个fit测量点和一个独立validation测量点")
    if any(any(abs(p["angle_deg"]-t["angle_deg"]) < 1 for t in train) for p in test):
        raise ValueError("独立验证点须使用不同于拟合点的角度（至少相差1度）")
    xs, ys = [p["raw"] for p in train], [p["angle_deg"] for p in train]
    if max(xs)-min(xs) < 30 or max(ys)-min(ys) < 10:
        raise ValueError("拟合点跨度太小：至少30读数单位且至少10度")
    xm, ym = statistics.mean(xs), statistics.mean(ys)
    a = sum((x-xm)*(y-ym) for x, y in zip(xs, ys))/sum((x-xm)**2 for x in xs)
    if not math.isfinite(a) or abs(a) < 1e-9:
        raise ValueError("角度比例无效")
    b = ym-a*xm
    errors = [abs(a*p["raw"]+b-p["angle_deg"]) for p in points]
    if max(errors) > tolerance:
        raise ValueError(f"拟合/独立验证误差{max(errors):.3f}度超过阈值{tolerance}度")
    runs = [r for r in data["ranges"] if r["id"] == sid]
    if not runs or not runs[-1]["valid"]:
        raise ValueError("缺少最近一次有效活动范围采集")
    run = runs[-1]
    values = [s["raw"] for s in run["samples"]]
    lo, hi = min(values), max(values)
    if any(p["raw"] < lo or p["raw"] > hi for p in points):
        raise ValueError("测量点不在已采集范围内，请重新采集完整的可用范围")
    measured = sorted((a*lo+b, a*hi+b))
    urdf_lo, urdf_hi = limits(NAMES[sid-1])
    safe_lo, safe_hi = max(measured[0]+margin, urdf_lo), min(measured[1]-margin, urdf_hi)
    if safe_lo >= safe_hi:
        raise ValueError("保留余量后与URDF限位无有效交集")
    return {"servo_id": sid, "angle_formula": "q_deg = slope_deg_per_unit * raw + intercept_deg",
            "slope_deg_per_unit": a, "intercept_deg": b, "direction": 1 if a > 0 else -1,
            "degrees_per_step": abs(a), "zero_raw": -b/a,
            "zero_within_measured_range": lo <= -b/a <= hi,
            "raw_observed_range": [lo, hi], "safe_angle_range_deg": [safe_lo, safe_hi],
            "max_sample_error_deg": max(errors), "validation_point_count": len(test),
            "data_consistency_passed": True, "physical_pose_verified": False,
            "collision_checked": False, "motion_validated": False}
