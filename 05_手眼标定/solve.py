"""使用 OpenCV 4.x 离线求解，不连接机械臂。"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import cv2
import numpy as np

from so101_control.paths import POSES

def main():
    files = sorted(POSES.glob('*.json'))
    rows = [json.loads(f.read_text(encoding='utf-8')) for f in files]
    A = np.array([row['B_T_E'] for row in rows])
    B = np.array([row['C_T_M'] for row in rows])
    R, t = cv2.calibrateHandEye(A[:,:3,:3], A[:,:3,3:], B[:,:3,:3], B[:,:3,3:],
                               method=cv2.CALIB_HAND_EYE_PARK)
    X = np.eye(4)
    X[:3,:3], X[:3,3] = R, t.ravel()
    pos = (A @ X @ B)[:,:3,3]*1000
    print(f'SO-101   |   Eye-in-Hand   |   OpenCV {cv2.__version__}')
    print(f'calibrateHandEye / PARK     Paired poses: {len(rows)}')
    print()
    print('E_T_C    camera -> gripper_frame_link    (translation: m)')
    print(np.array2string(X, precision=8, floatmode='fixed', sign=' '))
    print()
    print('Camera origin in E (mm)    ', np.round(t.ravel()*1000,2))
    print('Camera distance (mm)       ', round(np.linalg.norm(t)*1000,2))
    print('Optical axis in E          ', np.round(R[:,2],5))
    print('Board origin in base (mm)  ', np.round(np.median(pos,axis=0),2))
    print('Board position std (mm)    ', np.round(pos.std(axis=0),2))

if __name__ == "__main__":
    main()
