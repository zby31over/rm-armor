import cv2
from ultralytics import YOLO

import detector

MODEL = "D:/python_demo/runs/armor/weights/best.pt"
ROI_PAD = 30

_model = None


def get_model():
    global _model
    if _model is None:
        _model = YOLO(MODEL)
    return _model

def find_armor(frame):
    """返回(lights,armor),lights 已换算回全图绝对坐标"""
    H,W = frame.shape[:2]
    boxes =get_model()(frame,imgsz=640,device="cpu",verbose=False)[0].boxes
    print(f"YOLO检出{len(boxes)}个框")
    if len(boxes) == 0:
        return [],None

    i = int(boxes.conf.argmax())
    x0,y0,x1,y1 = [float(v) for v in boxes.xyxy[i]]
    print(f"最高分conf={float(boxes.conf[i]):.4f}xyxy=({x0:1f},{y0:.1f},{x1:.1f},{y1:.1f})")

    rx0,ry0 = max(0,int(x0 - ROI_PAD)),max(0,int(y0 - ROI_PAD))
    rx1,ry1 = min(W,int(x1 + ROI_PAD)),min(H,int(y1 + ROI_PAD))
    roi = frame[ry0:ry1,rx0:rx1]

    lights = detector.find_lights(roi)
    lights = [[(p[0] + rx0, p[1] + ry0) for p in c] for c in lights]
    print(f"ROI 内灯条 {len(lights)}根")

    armor = detector.pair_lights(lights,frame,"auto")
    return lights,armor