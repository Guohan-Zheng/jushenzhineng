import os
os.environ['OPENCV_OPENCL_RUNTIME']='disabled'
import cv2 as cv
import numpy as np
from .paths import CAMERA_DIR
from .calibration import load_calibration
from .kinematics import Kinematics, rotation

cv.ocl.setUseOpenCL(False)
data = np.load(CAMERA_DIR/'camera_calibration.npz')
K,D = data['camera_matrix'],data['dist_coeffs']
size = tuple(map(int,data['pattern_size'].ravel()))
obj = np.zeros((np.prod(size),3),float)
obj[:,:2] = np.mgrid[:size[0],:size[1]].T.reshape(-1,2)*data['square_size'].item()
cal = load_calibration()
kin = Kinematics(cal)

def T(r,t):
    a=np.eye(4)
    a[:3,:3],a[:3,3]=r,np.ravel(t)
    return a

def pose(raw):
    q=cal.check_raw(np.array(raw))
    a=np.eye(4)
    for xyz,r,axis,i in kin.chain:
        a=a@T(r if i is None else r@rotation(axis,q[i]),xyz)
    np.testing.assert_allclose(a[:3,3],kin.fk(q),atol=1e-9)
    return a

def detect(img,flip=False):
    if img.shape[:2]!=(480,640):
        raise ValueError('Expected 640x480')
    ok,pts=cv.findChessboardCornersSB(cv.cvtColor(img,cv.COLOR_BGR2GRAY),size)
    if not ok:
        raise ValueError('No complete board')
    if flip:
        pts=pts[::-1].copy()
    ok,r,t=cv.solvePnP(obj,pts,K,D)
    if not ok or t[2,0]<=0:
        raise ValueError('PnP failed')
    err=np.sqrt(np.mean(np.sum((cv.projectPoints(obj,r,t,K,D)[0]-pts)**2,axis=2)))
    return T(cv.Rodrigues(r)[0],t),float(err),pts
