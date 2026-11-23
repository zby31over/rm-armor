import cv2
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
with open("corners.csv","w") as f:
    f.write("light_id,x1,y1,x2,y2,x3,y3,x4,y4\n")
    for i in range(len(all_corners)):
        line = f"{i+1}"
        for xy in all_corners[i]:
            line += f",{xy[0]},{xy[1]}"
        f.write(line + "\n")
print(f"已导出 corners.csv,共{len(all_corners)}行")
cv2.imshow("lights",frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
cap.release()