import cv2

from ultralytics import YOLO

import config
import detector
import pnp_solver

MODEL = "D:/python_demo/runs/armor/weights/best.pt"
ROI_PAD = 30

def main():
    model = YOLO(MODEL)

    cap = cv2.VideoCapture(config.VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES,config.DEFAULT_FRAME)
    ret,frame = cap.read()
    cap.release()
    if not ret:
        print("读帧失败")
        return
    H,W = frame.shape[:2]

    boxes = model(frame,imgsz=640,device="cpu",verbose=False)[0].boxes
    print(f"YOLO检出{len(boxes)}个框")
    if len(boxes) == 0:
        return

    i = int(boxes.conf.argmax())
    x0,y0,x1,y1 = [float(v) for v in boxes.xyxy[i]]
    print(f"最高分conf={float(boxes.conf[i]):.4f} xyxy=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f})")

    rx0,ry0 = max(0,int(x0 - ROI_PAD)),max(0,int(y0 - ROI_PAD))
    rx1,ry1 = min(W,int(x1 + ROI_PAD)),min(H,int(y1 + ROI_PAD))
    roi = frame[ry0:ry1,rx0:rx1]

    lights = detector.find_lights(roi)
    lights = [[(p[0] + rx0,p[1] + ry0) for p in c] for c in lights]
    print(f"ROI 内灯条 {len(lights)}根")

    armor = detector.pair_lights(lights,frame,"auto")
    if armor is None:
        print("ROI 内没配到装甲板")
        return
    print(f"精修 4 角 {armor}")

    ok,rvec,tvec,rms = pnp_solver.solve(armor)
    print(f"解算成功 {ok} 距离 Z ={tvec[2][0]:.3f}m")
    print(f"重投影 RMS={rms:.3f}px")


main()

