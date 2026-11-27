import cv2
import numpy as np
path = "C:/Users/ZBY/Videos/original_video.mp4"
cap = cv2.VideoCapture(path)
print(f"打开成功:{cap.isOpened()}")
if not cap.isOpened():
    raise SystemExit()
cap.set(cv2.CAP_PROP_POS_FRAMES,1500)
ret,frame = cap.read()
gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray,(5,5),0)
t,binary = cv2.threshold(blur,190,255,cv2.THRESH_BINARY)

contours,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
print(f"找到轮廓 {len(contours)}个")

lights = []
for c in contours:
    area = cv2.contourArea(c)
    x,y,w,h = cv2.boundingRect(c)
    if area > 100 and h/w > 2:
        lights.append(c)
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        print(f"灯条 面积{area:.0f} 框({x},{y},{w},{h}) 高宽比{h/w:.2f}")
print(f"筛出灯条 {len(lights)}根")

all_corners = []
for c in lights:
    rect = cv2.minAreaRect(c)
    pts = cv2.boxPoints(rect)
    tl = tr = br = bl = pts[0]
    for p in pts:
        if p[0]+p[1] < tl[0]+tl[1]: tl = p
        if p[0]-p[1] > tr[0]-tr[1]: tr = p
        if p[0]+p[1] > br[0]+br[1]: br = p
        if p[0]-p[1] < bl[0]-bl[1]: bl = p
    ordered = [tl,tr,br,bl]
    corners = []
    for p  in ordered:
        xy = (int(round(p[0])),int(round(p[1])))
        corners.append(xy)
    all_corners.append(corners)
    for n,xy in enumerate(corners):
        cv2.circle(frame,xy,4,(0,0,255),-1)
        cv2.putText(frame,str(n+1),(xy[0]+6,xy[1]-6),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
    print(f"灯条 四角 {corners}")
print(f"共导出 {len(all_corners)}组角点")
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
cv2.imwrite("result_vis.png",frame)
# 7 导出GT：契约的一行 CSV
with open("result.csv","w") as f:
    f.write("frame,x0,y0,x1,y1,x2,y2,x3,y3,rx,ry,rz,tx,ty,tz,rms\n")
    line = "1500"
    for xy in armor:
        line += f",{xy[0]},{xy[1]}"
    for v in rvec.reshape(3):
        line += f",{v:.6f}"
    for v in tvec.reshape(3):
        line += f",{v:.6f}"
    line += f",{rms:.3f}"
    f.write(line + "\n")
print("已导出 result.csv")
cap.release()
