import cv2
import numpy as np
# 1 读回上一课导出的角点
all_corners = []
with open("corners.csv","r") as f:
    f.readline()
    for line in f:
        n = line.strip().split(",")
        all_corners.append([(int(n[1]),int(n[2])),(int(n[3]),int(n[4])),
                            (int(n[5]),int(n[6])),(int(n[7]),int(n[8]))])
print(f"读回{len(all_corners)}组角点")

# 2 两个小工具（W1 的累加器/打擂台）
def center(p):
    sx = sy = 0
    for q in p:
        sx +=q[0]
        sy +=q[1]
    return sx/4,sy/4
def height(p):
    top = bottom = p[0][1]
    for q in p:
        if q[1] < top: top = q[1]
        if q[1] > bottom:bottom = q[1]
    return bottom - top
# 3 打擂台：找最像一对的两根灯条
best,best_score = None,1e9
for i in range(len(all_corners)):
    for j in range(i+1,len(all_corners)):
        a,b = all_corners[i],all_corners[j]
        ax,_ = center(a)
        bx,_ = center(b)
        L,R = (a,b) if ax < bx else (b,a)
        _, ly = center(L)
        _, ry = center(R)
        hL, hR = height(L), height(R)
        score = abs(hL-hR)/max(hL,hR)*100 + abs(ly-ry)*0.5
        if score < best_score:
            best_score,best = score,(L,R,i,j)
L,R,i,j = best
print(f"选中 灯条{i+1}+灯条{j+1} 打分{best_score:.2f}")
# 4 组合成装甲板4角
armor = [L[0],R[1],R[2],L[3]]
print(f"装甲板4角{armor}")

# 5 solvePnP:6mm 内参 + 135*55mm
K = np.array([[3571.1890927935297,0,683.5999418028833],
                    [0,3569.0234714126823,565.5838917436471],
                    [0,0,1]],dtype=np.float64)
D = np.array([-0.029757126887136703,0.371503828585697,
               0.0011898367108863406,-0.0025516396408119418,0.0],dtype=np.float64)
w,h = 0.135,0.055
obj = np.array([[-w/2,h/2,0],[w/2,h/2,0],[w/2,-h/2,0],[-w/2,-h/2,0]],dtype=np.float64)
img = np.array(armor,dtype=np.float64)
ok,rvec,tvec = cv2.solvePnP(obj,img,K,D)
print(f"解算成功 {ok} 距离 Z={tvec[2][0]:.3f}m")

# 6 重投影 + RMS 验收
proj, _ = cv2.projectPoints(obj,rvec,tvec,K,D)
proj = proj.reshape(-1,2)
total = 0
for k in range(4):
    dx = proj[k][0] - img[k][0]
    dy = proj[k][1] - img[k][1]
    total += dx*dx + dy*dy
rms = (total/4) ** 0.5
print(f"重投影 RMS={rms:.3f}px")
