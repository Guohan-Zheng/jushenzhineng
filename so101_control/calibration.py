from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

from 舵机角度标定 import ROOT, URDF, NAMES, limits


@dataclass
class Calibration:
    zeros: np.ndarray
    directions: np.ndarray
    degrees_per_unit: float
    raw_low: np.ndarray
    raw_high: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    sources: dict

    def angles(self, raw):
        return np.deg2rad((np.asarray(raw, dtype=float)-self.zeros)*self.directions*self.degrees_per_unit)

    def raw(self, angles):
        values = np.asarray(angles, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("关节角含非有限值")
        return np.rint(self.zeros + np.rad2deg(values)/self.degrees_per_unit/self.directions).astype(int)

    def check_raw(self, raw):
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (6,) or not np.all(np.isfinite(raw)):
            raise ValueError("必须提供六个有效位置读数")
        bad = np.flatnonzero((raw < self.raw_low) | (raw > self.raw_high))
        if len(bad):
            raise ValueError("当前姿态超出实测范围：" + "; ".join(
                f"{i+1}号={raw[i]:g}，允许{self.raw_low[i]:g}~{self.raw_high[i]:g}" for i in bad))
        q = self.angles(raw)[:5]
        if np.any(q < self.lower-1e-8) or np.any(q > self.upper+1e-8):
            raise ValueError("当前角度超出实测范围与URDF限位的交集")
        return q


def load_calibration(degrees_per_unit=300/1024):
    folder = ROOT/"so101_calibration"
    zero_files = sorted(folder.glob("zero_reference_*.json"))
    range_files = sorted(folder.glob("ranges_session_*_result.json"))
    if not zero_files or not range_files:
        raise ValueError("缺少零位或范围测量文件")
    zp, rp = zero_files[-1], range_files[-1]
    zero, ranges = (json.loads(p.read_text(encoding="utf-8")) for p in (zp,rp))
    digest = hashlib.sha256(URDF.read_bytes()).hexdigest()
    if ranges.get("incomplete_ids") or any(d.get("urdf_sha256") != digest for d in (zero,ranges)):
        raise ValueError("范围未测完或测量文件与当前URDF不匹配")
    if not np.isfinite(degrees_per_unit) or degrees_per_unit <= 0:
        raise ValueError("角度比例必须为有限正数")
    if not zero.get("all_stable"):
        raise ValueError("零位采样未通过稳定性检查")
    zeros, directions, low, high = [], [], [], []
    direction_sources = []
    for sid,name in enumerate(NAMES,1):
        z, r = zero["joints"][name], ranges["joints"][name]
        if z["id"] != sid or r["id"] != sid or not r.get("sampling_checks_passed") or not r.get("user_confirmed_boundaries"):
            raise ValueError(f"{name}编号或范围检查不符")
        zeros.append(z["raw_median"])
        low.append(r["safe_raw_min"])
        high.append(r["safe_raw_max"])
        if sid == 6 and "closed_raw" in r and "open_raw" in r:
            # Gripper is excluded from IK. Use the nearest usable closed position.
            closed, opened = r["closed_raw"], r["open_raw"]
            if closed == opened or not min(closed, opened) <= low[-1] < high[-1] <= max(closed, opened):
                raise ValueError("夹爪端点与范围不一致")
            direction = 1 if opened > closed else -1
            zeros[-1] = low[-1] if direction == 1 else high[-1]
            path = rp
        elif sid == 1:
            path = sorted(folder.glob("direction_id1_*.json"))[-1]
            d = json.loads(path.read_text(encoding="utf-8"))
            direction = d["direction"] if d.get("direction_valid") else None
        elif sid == 3:
            path = sorted(folder.glob("direction_id3_*.json"))[-1]
            d = json.loads(path.read_text(encoding="utf-8"))
            direction = d.get("urdf_direction_candidate")
        else:
            path = sorted(folder.glob("direction_batch_after_*.json"))[-1]
            d = json.loads(path.read_text(encoding="utf-8"))["joints"][name]
            # Gripper angle is not used by the position IK; retain opening sign only.
            direction = (1 if d.get("opening_increases_raw") else -1) if sid == 6 and d.get("opening_increases_raw") is not None else d.get("urdf_direction_candidate")
        if direction not in (-1,1):
            raise ValueError(f"{sid}号缺少有效方向记录")
        directions.append(direction)
        direction_sources.append(str(path))
    c = Calibration(np.array(zeros), np.array(directions), degrees_per_unit,
                    np.array(low), np.array(high), None, None,
                    {"zero":str(zp),"ranges":str(rp),"directions":direction_sources,
                     "urdf_sha256":digest,"scale_basis":"SCS215标称300/1024，未经独立实测复核",
                     "absolute_zero_basis":"用户声明零姿态，未经独立几何复核"})
    a,b = c.angles(low)[:5],c.angles(high)[:5]
    urdf = np.deg2rad([limits(n) for n in NAMES[:5]])
    c.lower = np.maximum(np.minimum(a,b),urdf[:,0])
    c.upper = np.minimum(np.maximum(a,b),urdf[:,1])
    if np.any(c.lower >= c.upper):
        raise ValueError("角度限位无有效交集")
    c.check_raw(c.zeros)
    return c
