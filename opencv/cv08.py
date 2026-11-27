from idlelib import outwin

import cv2
import numpy as np

K = np.array([[3571.1890927935297, 0, 683.5999418028833],
              [0, 3569.0234714126823, 565.5838917436471],
              [0, 0, 1]], dtype=np.float64)
D = np.array([-0.029757126887136703, 0.371503828585697,
              0.0011898367108863406, -0.0025516396408119418, 0.0], dtype=np.float64)
w, h = 0.135, 0.055
obj = np.array([[-w/2, h/2, 0], [w/2, h/2, 0], [w/2, -h/2, 0], [-w/2, -h/2, 0]], dtype=np.float64)


def center(p):               # 你 reference.py 里的，照抄
    sx = sy = 0
    for q in p:
        sx += q[0]
        sy += q[1]
    return sx / 4, sy / 4


def height(p):               # 你 reference.py 里的，照抄
    top = bottom = p[0][1]
    for q in p:
        if q[1] < top:
            top = q[1]
        if q[1] > bottom:
            bottom = q[1]
    return bottom - top

def get_z(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    t, binary = cv2.threshold(blur, 190, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lights = []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)
        if area > 100 and bh / bw > 2:
            lights.append(c)
    all_corners = []
    for c in lights:
        rect = cv2.minAreaRect(c)
        pts = cv2.boxPoints(rect)
        tl = tr = br = bl = pts[0]
        for p in pts:
            if p[0] + p[1] < tl[0] + tl[1]:
                tl = p
            if p[0] - p[1] > tr[0] - tr[1]:
                tr = p
            if p[0] + p[1] > br[0] + br[1]:
                br = p
            if p[0] - p[1] < bl[0] - bl[1]:
                bl = p
        ordered = [tl, tr, br, bl]
        corners = [(int(round(p[0])), int(round(p[1]))) for p in ordered]
        all_corners.append(corners)
    best, best_score = None, 1e9
    for i in range(len(all_corners)):
        for j in range(i + 1, len(all_corners)):
            a, b = all_corners[i], all_corners[j]
            ax, _ = center(a)
            bx, _ = center(b)
            L, R = (a, b) if ax < bx else (b, a)
            _, ly = center(L)
            _, ry = center(R)
            hL, hR = height(L), height(R)
            score = abs(hL - hR) / max(hL, hR) * 100 + abs(ly - ry) * 0.5
            if score < best_score:
                best_score, best = score, (L, R, i, j)
    L, R, i, j = best
    armor = [L[0], R[1], R[2], L[3]]
    img = np.array(armor, dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D)
    return tvec[2][0]

def moving_average(data,k):
    out = []
    for i in range(len(data)):
        start = max(0,i - k + 1)
        s = 0
        for j in range(start,i + 1):
            s += data[j]
        out.append(s / (i - start + 1))
    return out

cap = cv2.VideoCapture("C:/Users/ZBY/Videos/original_video.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES,1500)
zs = []
for n in range(10):
    ret,frame = cap.read()
    if not ret:
        break
    zs.append(get_z(frame))
cap.release()

smooth = moving_average(zs,3)

print("帧号    滤波前Z  滤波后Z")
for n in range(len(zs)):
    print(f"{1500+n}   {zs[n]:.4f}   {smooth[n]:.4f}")
print(f"滤波前波动范围 {max(zs)-min(zs):.4f}m")
print(f"滤波后波动范围{max(smooth)-min(smooth):.4f}m")


