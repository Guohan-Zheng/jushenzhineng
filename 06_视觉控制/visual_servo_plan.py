"""Read-only ArUco servo planner. Run with lerobot_env."""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from so101_control.paths import FIXED
from so101_control.vision import cv, np, pose, cal, kin, T, rotation
from so101_control.hardware import Controller
import argparse

X = np.array(json.loads((FIXED/'handeye_result.json').read_text())['E_T_C_m'])
dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
detector = cv.aruco.ArucoDetector(dictionary)
directions = dict(left=(-1,0,0), right=(1,0,0), up=(0,-1,0),
                  down=(0,1,0), forward=(0,0,1))

def decide(image, marker=0):
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None or np.sum(ids == marker) != 1:
        return 'stop', None
    points = corners[ids.ravel().tolist().index(marker)].reshape(4,2)
    center = points.mean(axis=0)
    h,w = image.shape[:2]
    x,y = center/[w,h] - .5
    if max(abs(x),abs(y)) <= .10000001:
        action = 'forward'
    elif abs(x) >= abs(y):
        action = 'left' if x < 0 else 'right'
    else:
        action = 'up' if y < 0 else 'down'
    return action,center

def camera(q):
    a = np.eye(4)
    for xyz,r,axis,i in kin.chain:
        a = a @ T(r if i is None else r @ rotation(axis,q[i]),xyz)
    return a @ X

def plan(raw, action):
    # Solve for the camera origin, including the lever arm from gripper to camera.
    q0 = cal.check_raw(raw)
    start = pose(raw) @ X
    target = start[:3,3] + .01 * (start[:3,:3] @ directions[action])
    q = q0.copy()
    for _ in range(30):
        a = camera(q)
        err = target-a[:3,3]
        if np.linalg.norm(err)<.00002:
            break
        J = np.column_stack([(camera(q+e)[:3,3]-a[:3,3])/1e-5 for e in np.eye(5)*1e-5])
        W = np.column_stack([cv.Rodrigues(camera(q+e)[:3,:3]@a[:3,:3].T)[0].ravel()/1e-4 for e in np.eye(5)*1e-4])
        rot = cv.Rodrigues(start[:3,:3]@a[:3,:3].T)[0].ravel()
        dq = np.linalg.solve(J.T@J+.04**2*W.T@W+.002**2*np.eye(5), J.T@err+.04**2*W.T@rot)
        q = np.clip(q+np.clip(dq,-.02,.02),cal.lower,cal.upper)
    goal = cal.raw(np.r_[q,0.])[:5]
    end = pose(np.r_[goal,raw[5]]) @ X
    delta = np.linalg.inv(start) @ end
    if np.linalg.norm(end[:3,3]-target)>.002 or max(abs(q-q0))>np.deg2rad(8):
        raise ValueError('Stop: no accurate local solution')
    return goal,delta[:3,3]*1000,np.linalg.norm(cv.Rodrigues(delta[:3,:3])[0])*180/np.pi

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--live',action='store_true')
    p.add_argument('--id',type=int,default=0,choices=range(50))
    args=p.parse_args()
    if args.live:
        cam=cv.VideoCapture(1,cv.CAP_DSHOW)
        try:
            cam.set(3,640);cam.set(4,480)
            for _ in range(12):
                ok,img=cam.read()
            if not ok or img.shape[:2]!=(480,640):
                raise RuntimeError('Camera unavailable or wrong resolution')
            action,center=decide(img,args.id)
            print('READ ONLY',action,center)
            if center is not None:
                ctl=Controller(cal)
                try:
                    raw=ctl.read_raw()
                finally:
                    ctl.close()
                print('raw target, camera delta mm, rotation deg:',plan(raw,action))
        finally:
            cam.release()
    else:
        raw=np.array(json.loads(sorted(FIXED.glob('[0-9]*.json'))[-1].read_text())['raw'])
        code=cv.aruco.generateImageMarker(dictionary,args.id,100)
        img=np.full((480,640),255,np.uint8)
        assert decide(img,args.id)[0]=='stop'
        for name,(dx,dy,_) in directions.items():
            img.fill(255)
            x,y=320+dx*160,240+dy*120
            img[y-50:y+50,x-50:x+50]=code
            assert decide(img,args.id)[0]==name
            print(name,plan(raw,name))
