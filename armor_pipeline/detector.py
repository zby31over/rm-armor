from pydoc_data.topics import topics

import cv2
import numpy as np
import config

def find_lights(frame):
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)
    _,binary = cv2.threshold(blur,config.BINARY_THRESHOLD,255,cv2.THRESH_BINARY)

    contours,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

    lights = []
    for c in contours:
        area = cv2.contourArea(c)
        x,y,w,h = cv2.boundingRect(c)
        if area > config.MIN_AREA and h / w > config.MIN_HW_RATIO:
            rect = cv2.minAreaRect(c)
            pts = cv2.boxPoints(rect)
            tl = tr = br = bl = pts[0]
            for p in pts:
                if p[0] + p[1] < tl[0] + tl[1]:tl = p
                if p[0] - p[1] > tr[0] - tr[1]:tr = p
                if p[0] + p[1] > br[0] + br[1]:br = p
                if p[0] - p[1] < bl[0] - bl[1]:bl = p
            corners = []
            for p in [tl,tr,br,bl]:
                corners.append((int(round(p[0])),int(round(p[1]))))
            lights.append(corners)
    return lights

def pair_lights(lights,frame,mode):
    if len(lights) < 2:
        return None

    def center(p):
        sx = sy = 0
        for q in p:
            sx += q[0]
            sy += q[1]
        return sx / 4,sy / 4

    def height(p):
        top = bottom = p[0][1]
        for q in p:
            if q[1] < top:top = q[1]
            if q[1] > bottom:bottom:bottom = q[1]
        return bottom - top
    colors = [light_color(frame,c) for c in lights]
    best,best_score = None,1e9
    for i in range(len(lights)):
        if mode != "auto" and colors[i] !=mode:
            continue
        for j in range(i + 1,len(lights)):
            if mode != "auto" and colors[j] !=mode:
                continue
            # auto 模式只配同色灯条（红配红、蓝配蓝），且不能是 unknown
            # 一块装甲板两条灯条必同色，跨色配对必错
            if colors[i] != colors[j] or colors[i] == "unknown":
                continue
            a,b = lights[i],lights[j]
            ax,_ = center(a)
            bx,_ = center(b)
            L,R = (a,b) if ax < bx else (b,a)
            _,ly = center(L)
            _,ry = center(R)
            hL,hR = height(L),height(R)
            # 间距约束：两灯条中心水平距离 / 较高灯条的高度
            # 真实装甲板此比值≈2.45，超出范围必是错误配对，直接跳过
            gap = abs(ax - bx)
            ratio = gap / max(hL, hR, 1)
            if ratio < config.PAIR_GAP_RATIO_MIN or ratio > config.PAIR_GAP_RATIO_MAX:
                continue
            score = (abs(hL - hR) / max(hL,hR) * 100
                     + abs(ly - ry) * 0.5
                     + abs(ratio - config.PAIR_GAP_RATIO_IDEAL) * 10)
            if score < best_score:
                best_score, best = score,(L,R,i,j)
    if best is None:
        return None
    L,R,i,j = best
    return [L[0],R[1],R[2],L[3]]
def light_color(frame,corners):
    pts = np.array(corners,dtype=np.int32)
    x,y,w,h = cv2.boundingRect(pts)
    roi = frame[y:y+h,x:x+w]
    bright = roi.max(axis=2) > config.COLOR_BRIGHT
    if bright.sum() == 0:
        return "unknown"
    r = roi[:,:,2][bright].mean()   #BGR 第二通道 = R
    b = roi[:,:,0][bright].mean()   #BGR第0通道 = B
    gap = r - b
    if gap > config.COLOR_RB_GAP:
        return "red"
    if gap < -config.COLOR_RB_GAP:
        return "blue"
    return "unknown"
def colors_of(frame,lights):
    return [light_color(frame,c) for c in lights]