"""Eye-in-hand. Use lerobot_env. No motor writes."""
import argparse, json, time
from pathlib import Path
import os
os.environ['OPENCV_OPENCL_RUNTIME']='disabled'
import cv2 as cv
import numpy as np
from so101_control.calibration import load_calibration
from so101_control.kinematics import Kinematics, rotation
from so101_control.hardware import Controller

cv.ocl.setUseOpenCL(False)
root = Path(__file__).resolve().parent
data = np.load(root/'camera_calibration.npz')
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

def capture(args):
    cam=cv.VideoCapture(args.camera)
    try:
        cam.set(3,640); cam.set(4,480)
        for _ in range(8):
            ok,img=cam.read()
        if not ok:
            raise RuntimeError('Camera unavailable')
        ctl=Controller(cal,args.port)
        try:
            before=ctl.read_raw()
            for _ in range(4):
                ok,img=cam.read()
            after=ctl.read_raw()
        finally:
            ctl.close()
    finally:
        cam.release()
    if not ok or max(abs(before-after))>2:
        raise ValueError('Unstable or missing image')
    a=pose(after)
    b,err,pts=detect(img,args.flip)
    preview=img.copy()
    cv.drawChessboardCorners(preview,size,pts,True)
    for i,label in [(0,'O'),(size[0]-1,'X'),(-size[0],'Y')]:
        cv.putText(preview,label,tuple(pts[i,0].astype(int)),0,.8,(0,0,255),2)
    folder=args.folder
    folder.mkdir(exist_ok=True,parents=True)
    stem=folder/str(time.time_ns())
    for path,frame in [(stem.with_suffix('.png'),img),(stem.with_suffix('.preview.png'),preview)]:
        cv.imencode('.png',frame)[1].tofile(path)
    stem.with_suffix('.json').write_text(json.dumps(dict(before=before.tolist(),raw=after.tolist(),
        B_T_E=a.tolist(),C_T_M=b.tolist(),rms_px=err,flip=args.flip),indent=2))
    print(stem,'RMS px',err,'Check O/X/Y before solving')

def solve(A,B):
    if len(A)<12:
        raise ValueError('Need at least 12 paired poses')
    rv=np.array([cv.Rodrigues(a[:3,:3]@A[0][:3,:3].T)[0].ravel() for a in A])
    if np.linalg.svd(rv,compute_uv=False)[1]<.1:
        raise ValueError('Need rotations about different axes')
    r,t=cv.calibrateHandEye(A[:,:3,:3],A[:,:3,3:],B[:,:3,:3],B[:,:3,3:],
                            method=cv.CALIB_HAND_EYE_PARK)
    X=T(r,t)
    if not np.isfinite(X).all() or abs(np.linalg.det(r)-1)>.001:
        raise ValueError('Degenerate calibration')
    return X

def report(args):
    files=sorted(args.folder.glob('[0-9]*.json'))
    rows=[json.loads(f.read_text()) for f in files]
    A=np.array([s['B_T_E'] for s in rows])
    B=np.array([s['C_T_M'] for s in rows])
    X=solve(A,B)
    boards=A@X@B
    pos=boards[:,:3,3]*1000
    center=np.median(pos,axis=0)
    result=dict(E_T_C_m=X.tolist(),camera_in_gripper_mm=(1000*X[:3,3]).tolist(),
        camera_forward_in_gripper=X[:3,2].tolist(),board_in_base_mm=center.tolist(),
        board_std_mm=pos.std(axis=0).tolist(),board_samples_mm=pos.tolist(),
        files=[f.name for f in files],rms_px=[s['rms_px'] for s in rows])
    if args.truth_mm:
        error=abs(center-args.truth_mm)
        result.update(truth_mm=args.truth_mm,abs_error_mm=error.tolist(),within_50mm=bool(all(error<=50)))
    out=args.folder/'handeye_result.json'
    out.write_text(json.dumps(result,indent=2))
    print('E_T_C (m)\n',X)
    for key,val in result.items():
        if key not in ('files','board_samples_mm','E_T_C_m'):
            print(key,val)
    print(out)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['capture','solve'])
    p.add_argument('--folder',type=Path,default=root/'handeye_samples')
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--port',default='COM3')
    p.add_argument('--flip',action='store_true')
    p.add_argument('--truth-mm',type=float,nargs=3)
    args=p.parse_args()
    (capture if args.mode=='capture' else report)(args)

if __name__=='__main__':
    main()


