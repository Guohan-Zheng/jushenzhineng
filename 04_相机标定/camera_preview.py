import os
os.environ['OPENCV_OPENCL_RUNTIME']='disabled'
import cv2 as cv

def main():
    cam=cv.VideoCapture(1,cv.CAP_DSHOW)
    cam.set(3,640)
    cam.set(4,480)
    title='SO101 Live - Camera 1'
    try:
        cv.namedWindow(title,cv.WINDOW_NORMAL)
        cv.resizeWindow(title,960,720)
        cv.setWindowProperty(title,cv.WND_PROP_TOPMOST,1)
        i=0
        while True:
            ok,img=cam.read()
            if not ok: raise RuntimeError('No camera frame')
            if i%5==0:
                found,pts=cv.findChessboardCornersSB(cv.cvtColor(img,cv.COLOR_BGR2GRAY),(8,6))
            i+=1
            if found: cv.drawChessboardCorners(img,(8,6),pts,True)
            cv.rectangle(img,(0,0),(640,30),(28,28,28),-1)
            cv.putText(img,('48/48 FOUND' if found else 'Board incomplete')+'    |    ESC to close',(10,21),0,.58,(80,240,110) if found else (40,180,255),2)
            cv.imshow(title,img)
            if cv.waitKey(1) in (27,113) or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:break
    finally:
        cam.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()
