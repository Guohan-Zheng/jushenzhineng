"""SCS215 只读标定采集：URDF 参考、已知角度采样、活动范围、离线拟合。

角度必须由操作者依据 URDF 和实物测量给出，不从行程中点猜零位。
输出为独立候选标定，不修改舵机或旧标定，不表示已通过真机运动验证。
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import math
import time
import json
from so101_control.paths import CALIBRATION_DIR
from so101_control.reference import (
    DATA, NAMES, checked_read, fit_joint, inspect_model, limits, load_data,
    read_position, save_json, stable_position, stamp,
)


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
        dest = CALIBRATION_DIR / "candidate_calibration.json"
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
    from so101_control.communication import Bus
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
