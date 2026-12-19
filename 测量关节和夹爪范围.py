r"""六关节交互式只读行程测量。PowerShell: .\lerobot_env\Scripts\python.exe .\测量关节和夹爪范围.py"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

from 舵机角度标定 import (NAMES, ROOT, URDF, checked_read,
                             read_position, save_json, stable_position, stamp)

LABELS = ("底座左右转", "大臂", "小臂", "腕部俯仰", "腕部自转", "夹爪开合")
FOLDER = ROOT / "so101_calibration"


class StopMeasurement(Exception):
    pass


class SkipJoint(Exception):
    pass


class RedoJoint(Exception):
    pass


class Keys:
    """Windows 终端单键输入；不启动后台读取线程。"""
    def __init__(self):
        if sys.platform != "win32" or not sys.stdin.isatty():
            raise ValueError("请在本机 PowerShell/Windows终端交互运行，不要通过管道输入")
        import msvcrt
        self.keyboard = msvcrt

    def poll(self):
        if not self.keyboard.kbhit():
            return None
        key = self.keyboard.getwch()
        if key in ("\x00", "\xe0"):
            self.keyboard.getwch()
            return None
        if key == "\x03":
            raise StopMeasurement()
        return key.lower()


def summarize(attempt, margin):
    """用一次A/B往返的端点估算保守范围；途中越界、通信失败不在此处修正。"""
    ends = attempt["endpoints"]
    if len(ends) != 2:
        raise ValueError("尚未完成A、B两侧端点采样")
    a, b = [p["raw"] for p in ends]
    if abs(b-a) < 30:
        raise ValueError("两侧端点跨度不足30个读数单位")
    low, high = min(a,b)+margin, max(a,b)-margin
    if low >= high:
        raise ValueError("应用余量后无可用范围，请核对端点或余量")
    trace = attempt["samples"]
    return {"raw_observed_min": min(p["raw"] for p in trace),
            "raw_observed_max": max(p["raw"] for p in trace),
            "endpoint_A": a, "endpoint_B": b,
            "round_trips": 1, "repeat_endpoint_check": False,
            "margin_raw_units": margin, "safe_raw_min": low, "safe_raw_max": high,
            "sampling_checks_passed": True, "collision_checked": False,
            "angle_mapping_verified": False}


class Wizard:
    def __init__(self, bus, keys, session, path, args):
        self.bus, self.keys, self.session, self.path, self.args = bus, keys, session, path, args

    def save(self):
        self.session["updated_at"] = stamp()
        save_json(self.path, self.session)

    def action(self):
        key = self.keys.poll()
        if key in ("q", "\x1b"):
            raise StopMeasurement()
        if key == "s":
            raise SkipJoint()
        if key == "r":
            raise RedoJoint()
        return key

    def capture(self, sid, attempt, label):
        print(f"\n{label}。停稳后按 Enter 采样。R=重测本关节，S=跳过，Q=保存退出。", flush=True)
        last = attempt["samples"][-1]["raw"] if attempt["samples"] else None
        last_save = time.monotonic()
        while True:
            key = self.action()
            raw = read_position(self.bus, sid)
            now = time.monotonic()
            attempt["samples"].append({"time_s": round(now-attempt["start_monotonic"], 4), "raw": raw})
            if last is not None and abs(raw-last) > self.args.max_jump:
                raise ValueError("读数跳变过大，可能移动过快、跨编码边界或通信异常；本次不自动展开")
            last = raw
            print(f"\r  {sid}号当前位置 {raw:4d}    已记录{len(attempt['samples']):5d}个读数", end="", flush=True)
            if key in ("\r", "\n"):
                value, samples = stable_position(self.bus, sid)
                if max(abs(v-raw) for v in samples) > self.args.max_jump:
                    raise ValueError("端点采样发生大跳变")
                endpoint = {"label": label, "raw": value, "samples": samples, "at": stamp()}
                attempt["endpoints"].append(endpoint)
                for sample in samples:
                    attempt["samples"].append({"time_s": round(time.monotonic()-attempt['start_monotonic'], 4), "raw": sample})
                self.save()
                print(f"\n  已记录：{value}（9次读数 {min(samples)}~{max(samples)}）", flush=True)
                return
            if now-last_save >= 2:
                self.save()
                last_save = now
            time.sleep(.08)

    def measure_joint(self, sid):
        key = str(sid)
        joint = self.session["joints"].setdefault(key, {"name": NAMES[sid-1], "attempts": [], "complete": False})
        while True:
            attempt = {"started_at": stamp(), "start_monotonic": time.monotonic(),
                       "samples": [], "endpoints": [], "valid": False, "issue": None}
            joint["attempts"].append(attempt)
            self.save()
            try:
                print(f"\n{'='*48}\n测量 {sid}/6：{LABELS[sid-1]}（{NAMES[sid-1]}）")
                print("托住机械臂，只改变当前关节的相对夹角。A、B是相反两侧的可用边界。")
                print("不需要碰到硬止挡；线缆拉紧、结构干涉或阻力明显前就停。")
                if checked_read(self.bus, sid, 3, 2) != 1315:
                    raise ValueError("型号编号不是参考值1315，请先核对型号")
                # Each endpoint stage streams position continuously, including the transition between sides.
                labels = ("轻轻闭合夹爪到可用边界", "慢慢张开夹爪到可用边界") if sid == 6 else (
                    "慢慢移动到A侧可用边界", "慢慢移动到相反的B侧可用边界")
                for label in labels:
                    self.capture(sid, attempt, label)
                result = summarize(attempt, self.args.margin)
                if sid == 6:
                    result.update(closed_raw=result["endpoint_A"], open_raw=result["endpoint_B"])
                    print(f"闭合 {result['closed_raw']}，张开 {result['open_raw']}，可用范围 {result['safe_raw_min']}～{result['safe_raw_max']}")
                print("\n一次往返采样完成。请核对：确实覆盖了两侧可用边界，过程中没有硬顶、拉扯线缆。")
                print("按 Y 保存并进入下一关节；R 重测；S 跳过；Q 退出。", flush=True)
                while True:
                    if self.action() == "y":
                        break
                    time.sleep(.05)
                result["user_confirmed_boundaries"] = True
                attempt["valid"] = True
                joint.update(complete=True, result=result)
                self.save()
                print(f"{sid}号完成：可用原始范围 {result['safe_raw_min']}~{result['safe_raw_max']}")
                return
            except RedoJoint:
                attempt["issue"] = "操作者选择重测"
                self.save()
            except SkipJoint:
                attempt["issue"] = "操作者跳过"
                self.save()
                return
            except (StopMeasurement, KeyboardInterrupt):
                attempt["issue"] = "操作者中止，可恢复后重新测量本关节"
                self.save()
                raise StopMeasurement()
            except (ValueError, OSError) as exc:
                attempt["issue"] = str(exc)
                self.save()
                print(f"\n本次未通过：{exc}\n停稳/排查后按 R 重测；S 跳过；Q 保存退出。", flush=True)
                try:
                    while True:
                        self.action()
                        time.sleep(.05)
                except RedoJoint:
                    continue
                except SkipJoint:
                    return

    def export(self):
        """独立导出原始范围，不冒充已验证的角度标定，不覆盖 measurements.json。"""
        result = {"format": "scs215_raw_ranges_v1", "session_file": str(self.path),
                  "urdf_sha256": self.session["urdf_sha256"], "model": "SCS215",
                  "ready_for_motion": False, "joints": {}, "incomplete_ids": []}
        for sid in self.session["selected_ids"]:
            joint = self.session["joints"].get(str(sid), {})
            if joint.get("complete"):
                result["joints"][NAMES[sid-1]] = {"id": sid, **joint["result"]}
            else:
                result["incomplete_ids"].append(sid)
        out = self.path.with_name(self.path.stem+"_result.json")
        if "base_ranges" in self.session:
            if result["incomplete_ids"]:
                print("夹爪未确认，保留原标定。进度文件", self.path)
                return result
            result["base_ranges"] = self.session["base_ranges"]
        save_json(out, result)
        print("\n原始采样与进度：", self.path)
        print("范围汇总：", out)
        print("尚未完成的编号：", result["incomplete_ids"])
        print("结果仅为原始位置范围；没有改写零位、方向或角度比例。")
        return result


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gripper-only", action="store_true", help="只重测6号，沿用已有1～5号范围")
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--resume", type=Path, help="恢复指定 ranges_session_*.json，已完成关节自动跳过")
    parser.add_argument("--margin", type=int, default=0, help="两侧各缩减的原始读数余量，默认0，非角度")
    parser.add_argument("--max-jump", type=int, default=128, help="相邻读数最大允许变化，默认128")
    args = parser.parse_args()
    if args.gripper_only and args.resume:
        parser.error("恢复时仅使用 --resume")
    if args.margin < 0 or not 1 <= args.max_jump <= 512 or args.baud <= 0:
        parser.error("margin不能为负数，baud必须为正数，max-jump在1~512之间")
    keys = Keys()
    digest = hashlib.sha256(URDF.read_bytes()).hexdigest()
    if args.resume:
        path = args.resume.resolve()
        session = json.loads(path.read_text(encoding="utf-8"))
        if session.get("format") != "scs215_range_session_v1" or session.get("urdf_sha256") != digest:
            raise ValueError("恢复文件格式不符或URDF已经变化")
        previous_settings = session["settings"]
        if previous_settings.get("margin") != args.margin or previous_settings.get("max_jump") != args.max_jump:
            raise ValueError("恢复时必须使用原来的margin和max-jump参数")
    else:
        now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
        path = FOLDER / f"ranges_session_{now}.json"
        session = {"format": "scs215_range_session_v1", "created_at": stamp(),
                   "port": args.port, "baud": args.baud, "urdf_sha256": digest,
                   "selected_ids": list(range(1,7)), "joints": {},
                   "settings": {"margin": args.margin, "max_jump": args.max_jump,
                                "round_trips": 1}}
        if args.gripper_only:
            source = max(FOLDER.glob("ranges_session_*_result.json"), default=None)
            if not source:
                raise ValueError("未找到已有范围汇总")
            base = json.loads(source.read_text(encoding="utf-8"))
            if base.get("urdf_sha256") != digest or base.get("model") != "SCS215":
                raise ValueError("已有范围与当前机械臂模型不匹配")
            session["base_ranges"] = source.name
            for sid, name in enumerate(NAMES[:5], 1):
                data = base["joints"].get(name, {})
                if data.get("id") != sid or not data.get("sampling_checks_passed") or not data.get("user_confirmed_boundaries"):
                    raise ValueError(f"{sid}号缺少有效标定")
                session["joints"][str(sid)] = dict(name=name, complete=True, attempts=[], result=data)
    if "base_ranges" in session:
        print("仅重测6号夹爪，沿用1～5号范围。闭合 Enter → 张开 Enter → Y 保存。")
    print("六关节行程测量：只读，不改号、不上力、不卸力、不发送运动指令。")
    print("先托住机械臂，按设备流程使关节可手动活动。程序检测到扭矩未关闭会停止该次测量。")
    print("每个关节：A侧 Enter → B侧 Enter → Y确认（一次往返，不重复复核）。")
    print("按 Enter 开始；Q退出。", flush=True)
    while True:
        k = keys.poll()
        if k in ("q", "\x1b"):
            return 0
        if k in ("\r", "\n"):
            break
        time.sleep(.05)
    from 舵机通信检测 import Bus
    bus = Bus(args.port, args.baud)
    wizard = Wizard(bus, keys, session, path, args)
    try:
        wizard.save()
        time.sleep(.15)
        for sid in session["selected_ids"]:
            if session["joints"].get(str(sid), {}).get("complete"):
                print(f"{sid}号已有结果，跳过。")
                continue
            wizard.measure_joint(sid)
    except (StopMeasurement, KeyboardInterrupt):
        print("\n已停止，保存当前进度。")
    finally:
        bus.close()
        result = wizard.export()
    return 1 if result["incomplete_ids"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print("无法继续：", exc)
        raise SystemExit(1)
