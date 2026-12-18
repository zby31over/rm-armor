import cv2
import numpy as np
import config


def y_overlap(a, b):
    """两根灯条 y 区间的重叠长度(px)。取各自 top/bottom 的中点，
    重叠 = 较低的上边界 - 较高的上边界... 即 min(bottom) - max(top)。
    <=0 表示两根一高一低、完全不重叠，是错配。"""
    def top(c):
        return (c[0][1] + c[1][1]) / 2.0
    def bottom(c):
        return (c[2][1] + c[3][1]) / 2.0
    return min(bottom(a), bottom(b)) - max(top(a), top(b))


def digit_brightness(frame, L, R, frame_mean):
    """两根灯条之间夹着的区域相对全帧平均亮度的倍数。
    真装甲板 = 灯条 + 白色数字 + 灯条，中间有亮数字(实测约0.65倍)；
    错配(两块板之间的车身/轮子/空地)中间是暗的(约0.28倍)。
    这就是区分"同一块板"和"跨板错配"最本质的判据。"""
    x0 = int(max(q[0] for q in L) + 2)
    x1 = int(min(q[0] for q in R) - 2)
    y0 = int(min(min(q[1] for q in L), min(q[1] for q in R))) + 2
    y1 = int(max(max(q[1] for q in L), max(q[1] for q in R))) - 2
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0.0
    roi = frame[max(y0, 0):y1, max(x0, 0):x1]
    if roi.size == 0:
        return 0.0
    return float(roi.mean()) / max(frame_mean, 1.0)


def find_lights(frame):
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)
    _,binary = cv2.threshold(blur,config.BINARY_THRESHOLD,255,cv2.THRESH_BINARY)
    # 橙色灯条补检：橙灯条转灰度常<160被漏检，但R通道高(R>150且R-B>60)。
    # 用R通道单独做一份掩码，和灰度二值化取"或"，两路都算灯条。
    # 用 uint8 的 cv2 比较/相减(不再 astype(np.int16))：快 3 倍，播放不卡。
    b,g,r = cv2.split(frame)
    diff = cv2.subtract(r, b)   # 饱和相减：R<B 结果为0，等价于 R-B>0
    orange = cv2.bitwise_and(cv2.compare(r, config.ORANGE_R_MIN, cv2.CMP_GT),
                             cv2.compare(diff, config.ORANGE_RB_GAP, cv2.CMP_GT))
    orange = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    binary = cv2.bitwise_or(binary,orange)

    contours,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

    lights = []
    for c in contours:
        area = cv2.contourArea(c)
        x,y,w,h = cv2.boundingRect(c)
        if h / max(w, 1) <= config.MIN_HW_RATIO:
            continue
        # 面积门槛：常规灯条 > MIN_AREA(100)；小尺寸橙灯条走复审（面积 50~100、
        # 橙色掩码占其 bbox 一半以上、对比度要求提高到 ORANGE_SMALL_CONTRAST）。
        small = area <= config.MIN_AREA
        if small:
            if area <= config.ORANGE_MIN_AREA:
                continue
            if cv2.countNonZero(orange[y:y+h, x:x+w]) < 0.5 * w * h:
                continue
        # 反光过滤：局部对比度 = 灯条峰值 - 周围背景。
        # 真LED直射对比度>=150；地上泛光漫反射只有85~116，直接丢掉。
        H,W = gray.shape
        px0 = max(x - 12, 0); px1 = min(x + w + 12, W)
        patch = gray[max(y,0):y+h, px0:px1]
        if patch.size == 0:
            continue
        peak = float(np.percentile(patch.max(axis=1), 90))
        base = float(np.percentile(patch, 15))
        contrast = peak - base
        if contrast < config.MIN_LIGHT_CONTRAST:
            continue
        if small and contrast < config.ORANGE_SMALL_CONTRAST:
            continue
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
            # 注意：这里(交付链 main.py)不加 y 重叠硬约束——斜视角真板也会一高一低，
            # 加了会把成功率从74%砍到60%。y 对齐约束只加在 preview 的 pair_all/byCar。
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
    frame_mean = frame.mean()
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
            # 按颜色收紧间距比上限：橙车4.0(错配多)、蓝车4.3(错配少)
            if ratio < config.PAIR_GAP_RATIO_MIN or ratio > config.gap_ratio_max(colors[i]):
                continue
            # 判据1：两灯条中心点 y 坐标必须接近（错对>=111px，正确对<=42px）
            dy = abs(center(L)[1] - center(R)[1])
            if dy > config.PAIR_STRICT_YTOL:
                continue
            # 判据2：中心距离不能太大（横跨两台车的错框会超300px）
            dist = ((center(L)[0]-center(R)[0])**2 + dy**2) ** 0.5
            if dist > config.PAIR_CENTER_DIST_MAX:
                continue
            if y_overlap(L, R) <= config.PAIR_Y_OVERLAP_MIN:
                continue
            # 判据3：两灯条中间必须夹着亮数字（真板）而不是黑车身（跨板错配）
            dg = digit_brightness(frame, L, R, frame_mean)
            if dg < config.PAIR_DIGIT_MIN:
                continue
            score = (abs(hL-hR)/max(hL,hR)*100
                     + dy*0.5
                     + abs(ratio-config.PAIR_GAP_RATIO_IDEAL)*10
                     - dg*40)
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
    """优质配对：枚举所有灯条对，过完整约束后按"对齐质量"择优，每根灯条只用一次。

    ⚠️ 不再用"按 x 排序取相邻两根"的旧假设——两辆车灯条在 x 上交错时，
    相邻两根未必是同一块板，会配错组合(第870帧实测：错配 x=893↔1202，
    正确应是 x=1202↔1374 那对)。改为枚举所有候选，全部满足才算：
      同色 + 间距比 + 高度比 + 中心y差 + y区间重叠>0；
    打分时 y重叠越大(越水平对齐)越优先，其次高度相近、间距接近理想。
    这样谁最像同一块装甲板就配谁，不依赖空间相邻假设。
    参数在 config.py 的 PAIR_STRICT_* 和 PAIR_Y_OVERLAP_MIN。
    仅用于 preview.py 演示对比，不进交付链 main.py。"""
    if len(lights) < 2:
        return []
    colors = colors_of(frame, lights)
    frame_mean = frame.mean()
    def center(p):
        return (sum(q[0] for q in p)/4, sum(q[1] for q in p)/4)
    def height(p):
        return max(q[1] for q in p) - min(q[1] for q in p)
    cands = []
    for i in range(len(lights)):
        for j in range(i+1, len(lights)):
            if colors[i] != colors[j] or colors[i] == "unknown":
                continue
            if mode != "auto" and colors[i] != mode:
                continue
            ax,_ = center(lights[i]); bx,_ = center(lights[j])
            L,R = (lights[i],lights[j]) if ax < bx else (lights[j],lights[i])
            ly,ry = center(L)[1],center(R)[1]
            hL,hR = height(L),height(R)
            ratio = abs(ax-bx)/max(hL,hR,1)
            # 按颜色收紧间距比上限：橙车4.0(错配多)、蓝车4.3(错配少)
            if ratio < config.PAIR_GAP_RATIO_MIN or ratio > config.gap_ratio_max(colors[i]):
                continue
            hr = hL/max(hR,1)
            if hr < config.PAIR_STRICT_HR_MIN or hr > config.PAIR_STRICT_HR_MAX:
                continue
            if abs(ly-ry) > config.PAIR_STRICT_YTOL:
                continue
            # 判据2：中心距离不能太大
            dist = ((center(L)[0]-center(R)[0])**2 + (ly-ry)**2) ** 0.5
            if dist > config.PAIR_CENTER_DIST_MAX:
                continue
            ov = y_overlap(L, R)
            if ov <= config.PAIR_Y_OVERLAP_MIN:
                continue
            # 判据3：两灯条中间必须夹着亮数字（真板）而不是黑车身（跨板错配）
            dg = digit_brightness(frame, L, R, frame_mean)
            if dg < config.PAIR_DIGIT_MIN:
                continue
            # 打分：y重叠越大越优(乘-2)，高度差、中心y差、间距偏差越小越优，中间数字越亮越优
            score = (-ov*2 + abs(hL-hR) + abs(ly-ry)*0.5
                     + abs(ratio-config.PAIR_GAP_RATIO_IDEAL)*10
                     - dg*40)
            cands.append((score, i, j, L, R))
    cands.sort()
    used = set()
    out = []
    for score, i, j, L, R in cands:
        if i in used or j in used:
            continue
        used.add(i); used.add(j)
        out.append([L[0],R[1],R[2],L[3]])
    return out