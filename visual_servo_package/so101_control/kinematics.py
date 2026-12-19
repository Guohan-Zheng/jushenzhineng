"""URDF FK、几何雅可比、阻尼最小二乘和保留原方向的连续直线规划。

长度：米；角度：弧度。只解前5个关节，夹爪开合不参与末端位置IK。
"""
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET
import numpy as np
from .paths import URDF
from .reference import NAMES, rpy_matrix


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x,y,z = axis
    k = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+math.sin(angle)*k+(1-math.cos(angle))*(k@k)


@dataclass
class Plan:
    points: list
    start: np.ndarray
    target: np.ndarray
    reached: np.ndarray
    requested_m: float
    completed_m: float
    complete: bool
    reason: str
    max_lateral_m: float


class Kinematics:
    def __init__(self, calibration):
        self.calibration = calibration
        joints = ET.parse(URDF).getroot().findall("joint")
        by_child = {j.find("child").attrib["link"]:j for j in joints}
        chain, link = [], "gripper_frame_link"
        while link != "base_link":
            j = by_child[link]
            origin = j.find("origin")
            xyz = np.array([float(v) for v in origin.attrib.get("xyz","0 0 0").split()])
            rot = np.array(rpy_matrix(*[float(v) for v in origin.attrib.get("rpy","0 0 0").split()]))
            name = j.attrib["name"]
            idx = NAMES[:5].index(name) if name in NAMES[:5] else None
            axis = np.array([float(v) for v in j.find("axis").attrib["xyz"].split()]) if idx is not None else None
            chain.append((xyz,rot,axis,idx))
            link = j.find("parent").attrib["link"]
        self.chain = list(reversed(chain))

    def fk_jacobian(self, q):
        q = np.asarray(q,dtype=float)
        if q.shape != (5,) or not np.all(np.isfinite(q)):
            raise ValueError("FK需要5个有限关节角")
        r,p = np.eye(3),np.zeros(3)
        axes = []
        for xyz,rot,axis,idx in self.chain:
            p = p+r@xyz
            r = r@rot
            if idx is not None:
                axes.append((idx,p.copy(),r@axis))
                r = r@rotation(axis,q[idx])
        jac = np.zeros((3,5))
        for idx,origin,axis in axes:
            jac[:,idx] = np.cross(axis,p-origin)
        return p,jac

    def fk(self,q):
        return self.fk_jacobian(q)[0]

    def ik(self, target, seed, tol=.00012, iterations=160, neighborhood_deg=3):
        c = self.calibration
        q = np.asarray(seed,dtype=float).copy()
        target = np.asarray(target,dtype=float)
        if not np.all(np.isfinite(target)):
            return None
        # Restrict each local solve to the current branch and a small joint neighbourhood.
        lower = np.maximum(c.lower,q-np.deg2rad(neighborhood_deg))
        upper = np.minimum(c.upper,q+np.deg2rad(neighborhood_deg))
        q = np.clip(q,lower,upper)
        weights = np.array([1.,1.,1.,1.,.25])
        for _ in range(iterations):
            p,j = self.fk_jacobian(q)
            e = target-p
            error = np.linalg.norm(e)
            if error <= tol:
                return q
            improved = False
            for damping in (.002,.008,.025):
                dq = weights*(j.T@np.linalg.solve((j*weights)@j.T+damping**2*np.eye(3),e))
                dq *= min(1.,np.deg2rad(1.5)/max(np.max(np.abs(dq)),1e-12))
                for alpha in (1.,.5,.25,.1):
                    trial = np.clip(q+alpha*dq,lower,upper)
                    if np.linalg.norm(target-self.fk(trial)) < error-1e-10:
                        q = trial
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                return None
        return q if np.linalg.norm(target-self.fk(q)) <= tol else None

    def plan_line(self, q, delta, step=.001, corridor=.002, cancelled=lambda:False):
        q = np.asarray(q,dtype=float).copy()
        delta = np.asarray(delta,dtype=float)
        distance = float(np.linalg.norm(delta))
        if not np.isfinite(distance) or distance <= 0 or not 0 < step <= .005:
            raise ValueError("位移必须为有限非零向量，路径步长在0~5mm之间")
        start = self.fk(q)
        direction = delta/distance
        points,progress,max_lateral = [],0.,0.
        quantized_previous = q.copy()
        reason = ""
        while progress < distance-1e-9:
            if cancelled():
                reason = "用户停止"
                break
            trial_progress = min(distance,progress+step)
            accepted = None
            # Refine towards the last reachable point on this same line, never skip a failed segment.
            for _ in range(8):
                if trial_progress-progress < .00005:
                    break
                solution = self.ik(start+direction*trial_progress,q)
                if solution is not None:
                    raw = self.calibration.raw(np.r_[solution,0.])[:5]
                    quantized = self.calibration.angles(np.r_[raw,self.calibration.zeros[5]])[:5]
                    c = self.calibration
                    valid = np.all(raw>=c.raw_low[:5]) and np.all(raw<=c.raw_high[:5]) and np.all(quantized>=c.lower-1e-9) and np.all(quantized<=c.upper+1e-9)
                    lateral = 0.
                    # Validate the sampled joint interpolation as well as the integer targets.
                    for fraction in np.linspace(0,1,5):
                        p = self.fk(quantized_previous+(quantized-quantized_previous)*fraction)
                        relative = p-start
                        along = float(relative@direction)
                        lateral = max(lateral,float(np.linalg.norm(relative-direction*along)))
                        valid = valid and -.001 <= along <= distance+.002
                    if valid and lateral <= corridor:
                        accepted = solution,raw,quantized,lateral
                        break
                trial_progress = (progress+trial_progress)/2
            if accepted is None:
                reason = "IK 无解/局部未收敛，或量化后的连续轨迹不满足限位/直线误差约束"
                break
            q,raw,quantized_previous,lateral = accepted
            points.append({"q":q.copy(),"raw":raw.copy(),"position":self.fk(quantized_previous)})
            max_lateral = max(max_lateral,lateral)
            progress = trial_progress
        reached = self.fk(quantized_previous)
        along = float((reached-start)@direction)
        return Plan(points,start,start+delta,reached,distance,along,progress>=distance-1e-9,reason,max_lateral)
