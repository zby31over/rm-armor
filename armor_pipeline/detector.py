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
            if q[1] > bottom: bottom = q[1]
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

def pair_all(lights,frame,mode="auto"):
    """返回画面里所有装甲板对（每根灯条最多用一次）。
    与 pair_lights 的区别：pair_lights 只返回打分最优的一对（供 main.py 解算基准），
    pair_all 返回全部合格对（供 preview.py 把每辆车的装甲板都框出来）。
    约束同 pair_lights：同色配对 + 间距/高度比在 [MIN,MAX] 内。
    每对格式 [L角0,R角1,R角2,L角3]，按打分从优到劣排序。"""
    if len(lights) < 2:
        return []
    colors = colors_of(frame, lights)
    def center(p):
        return (sum(q[0] for q in p)/4, sum(q[1] for q in p)/4)
    def height(p):
        return max(q[1] for q in p) - min(q[1] for q in p)
    cands = []
    for i in range(len(lights)):
        for j in range(i+1, len(lights)):
            if mode != "auto" and (colors[i] != mode or colors[j] != mode):
                continue
            if colors[i] != colors[j] or colors[i] == "unknown":
                continue
            ax = center(lights[i])[0]
            bx = center(lights[j])[0]
            L, R = (lights[i], lights[j]) if ax < bx else (lights[j], lights[i])
            hL, hR = height(L), height(R)
            ratio = abs(ax - bx) / max(hL, hR, 1)
            if ratio < config.PAIR_GAP_RATIO_MIN or ratio > config.PAIR_GAP_RATIO_MAX:
                continue
            score = (abs(hL-hR)/max(hL,hR)*100
                     + abs(center(L)[1]-center(R)[1])*0.5
                     + abs(ratio-config.PAIR_GAP_RATIO_IDEAL)*10)
            cands.append((score, i, j, L, R))
    cands.sort()                       # 打分优的优先占用灯条
    used = set()
    out = []
    for score, i, j, L, R in cands:
        if i in used or j in used:     # 一根灯条不能同时属于两块装甲板
            continue
        used.add(i); used.add(j)
        out.append([L[0], R[1], R[2], L[3]])
    return out

def pair_by_car(lights,frame,mode="auto"):
    """按车分组配对——把每台车的灯条分开，各自用自己的条件配，不跨车混配。

    思路（与 pair_all 的全局贪心根本不同）：
    1) 所有灯条按 x 坐标排序；
    2) 相邻的左右两根判为"同一辆车的两块灯条"，必须同时满足：
       同色 + 高度相近 + y 对齐 + 间距比合理，才配成一块装甲板；
    3) 配过的灯条标记用掉，不再参与后续配对 —— 每根灯条只属于一辆车。
    这样画面里 N 台车就沿 x 方向被切成 N 组，从结构上杜绝"左车右灯条↔右车左灯条"的跨车错配。
    参数在 config.py 的 PAIR_STRICT_*（高度比、y容差）。
    仅用于 preview.py 对比演示，不进交付链 main.py。"""
    if len(lights) < 2:
        return []
    colors = colors_of(frame, lights)
    def center(p):
        return (sum(q[0] for q in p)/4, sum(q[1] for q in p)/4)
    def height(p):
        return max(q[1] for q in p) - min(q[1] for q in p)
    order = sorted(range(len(lights)), key=lambda i: center(lights[i])[0])
    used = set()
    out = []
    for k in range(len(order)-1):
        i,j = order[k],order[k+1]
        if i in used or j in used:
            continue
        if colors[i] != colors[j] or colors[i] == "unknown":
            continue
        if mode != "auto" and colors[i] != mode:
            continue
        ax,_ = center(lights[i]); bx,_ = center(lights[j])
        L,R = (lights[i],lights[j]) if ax < bx else (lights[j],lights[i])
        ly,ry = center(L)[1],center(R)[1]
        hL,hR = height(L),height(R)
        ratio = abs(ax-bx)/max(hL,hR,1)
        if ratio < config.PAIR_GAP_RATIO_MIN or ratio > config.PAIR_GAP_RATIO_MAX:
            continue
        hr = hL/max(hR,1)
        if hr < config.PAIR_STRICT_HR_MIN or hr > config.PAIR_STRICT_HR_MAX:
            continue
        if abs(ly-ry) > config.PAIR_STRICT_YTOL:
            continue
        used.add(i); used.add(j)
        out.append([L[0],R[1],R[2],L[3]])
    return out