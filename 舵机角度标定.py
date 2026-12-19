"""SCS215 只读标定采集：URDF 参考、已知角度采样、活动范围、离线拟合。

角度必须由操作者依据 URDF 和实物测量给出，不从行程中点猜零位。
输出为独立候选标定，不修改舵机或旧标定，不表示已通过真机运动验证。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "日志和缓存" / "运行日志"
URDF = ROOT / "so101_calibration" / "so101_new_calib.urdf"
DATA = ROOT / "so101_calibration" / "measurements.json"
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


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--baud", type=int, default=1_000_000)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="离线显示URDF限位、零姿态轴向和关节中心")
    sub.add_parser("check", help="只读检查六个ID、硬件型号和位置")
    point = sub.add_parser("point", help="采集一个实测URDF关节角对应的稳定读数")
    point.add_argument("--id", type=int, choices=range(1, 7), required=True)
    point.add_argument("--angle", type=float, required=True, help="实测URDF关节角，单位度")
    point.add_argument("--role", choices=("fit", "validation"), default="fit")
    point.add_argument("--note", required=True, help="说明如何对齐模型并测得该角度")
    ranges = sub.add_parser("range", help="手动往返移动所选关节，记录连续原始读数")
    ranges.add_argument("--id", type=int, choices=range(1, 7), required=True)
    ranges.add_argument("--seconds", type=float, default=30)
    ranges.add_argument("--note", required=True, help="说明已覆盖两侧可用边界、往返次数和干涉情况")
    fit = sub.add_parser("fit", help="离线拟合、独立验证并输出候选标定")
    fit.add_argument("--margin", type=float, default=5, help="实测角度范围两端各留余量，度")
    fit.add_argument("--tolerance", type=float, default=2, help="测量点最大允许误差，度")
    args = ap.parse_args()
    if args.command == "inspect":
        inspect_model()
        return 0
    if args.command == "fit":
        if not math.isfinite(args.margin) or args.margin <= 0 or not math.isfinite(args.tolerance) or args.tolerance <= 0:
            ap.error("margin和tolerance必须为有限正数")
        data = load_data()
        result = {"format": "scs215_urdf_candidate_v1", "created_at": stamp(),
                  "urdf_sha256": data["urdf_sha256"], "model": "SCS215",
                  "ready_for_motion": False, "joints": {}, "incomplete": {}}
        for sid, name in enumerate(NAMES, 1):
            try:
                result["joints"][name] = fit_joint(data, sid, args.margin, args.tolerance)
            except ValueError as exc:
                result["incomplete"][name] = str(exc)
        dest = ROOT / "so101_calibration" / "candidate_calibration.json"
        save_json(dest, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print("候选标定已保存：", dest)
        return 1 if result["incomplete"] else 0
    if args.command == "point":
        lo, hi = limits(NAMES[args.id-1])
        if not math.isfinite(args.angle) or not lo <= args.angle <= hi:
            ap.error("实测角度必须在URDF范围内且为有限数值")
    if args.command == "range" and (not math.isfinite(args.seconds) or not 1 <= args.seconds <= 300):
        ap.error("采集时长必须在1~300秒之间")
    if hasattr(args, "note") and not args.note.strip():
        ap.error("请记录测量依据")
    from 舵机通信检测 import Bus
    bus = Bus(args.port, args.baud)
    try:
        time.sleep(.15)
        if args.command == "check":
            ok = True
            for sid in range(1, 7):
                try:
                    hardware = checked_read(bus, sid, 0x03, 2)
                    pos = read_position(bus, sid, require_unpowered=False)
                    print(f"ID{sid}: model={hardware}, position={pos}")
                    if hardware != 1315:
                        ok = False
                        print("  与参考仓库的SCS215型号编号1315不一致，请确认型号")
                except ValueError as exc:
                    ok = False
                    print(exc)
            return 0 if ok else 1
        data = load_data()
        hardware = checked_read(bus, args.id, 0x03, 2)
        if hardware != 1315:
            raise ValueError(f"硬件型号编号{hardware}不等于参考值1315，请确认型号后再采集")
        if args.command == "point":
            raw, samples = stable_position(bus, args.id)
            data["points"].append({"id": args.id, "raw": raw, "samples": samples,
                                   "angle_deg": args.angle, "role": args.role, "note": args.note,
                                   "port": args.port, "baud": args.baud, "at": stamp()})
            save_json(DATA, data)
            print(f"已记录ID{args.id}: raw={raw}, q={args.angle}度，role={args.role}")
            return 0
        record = {"id": args.id, "samples": [], "valid": False, "note": args.note,
                  "port": args.port, "baud": args.baud, "at": stamp(), "issue": None}
        start = time.monotonic()
        try:
            while time.monotonic()-start < args.seconds:
                value = read_position(bus, args.id)
                record["samples"].append({"time_s": round(time.monotonic()-start, 4), "raw": value})
                if len(record["samples"]) > 1 and abs(value-record["samples"][-2]["raw"]) > 512:
                    raise ValueError("相邻读数出现大跳变/可能跨编码边界；不自动展开")
                vals = [p["raw"] for p in record["samples"]]
                print(f"ID{args.id}: raw={value}, min={min(vals)}, max={max(vals)}", flush=True)
                time.sleep(.1)
            values = [s["raw"] for s in record["samples"]]
            if len(values) < 5 or max(values)-min(values) < 30:
                raise ValueError("样本或活动跨度不足")
            record["valid"] = True
        except (ValueError, OSError, KeyboardInterrupt) as exc:
            record["issue"] = str(exc) or "操作者中止"
        data["ranges"].append(record)
        save_json(DATA, data)
        print("范围记录已保存；有效：", record["valid"], "问题：", record["issue"])
        return 0 if record["valid"] else 1
    finally:
        bus.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print("未完成：", exc)
        raise SystemExit(1)
