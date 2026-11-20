import cv2
path = "C:/Users/ZBY/Videos/original_video.mp4"
cap = cv2.VideoCapture(path)
print(f"打开成功：{cap.isOpened()}")
if not cap.isOpened():
    raise SystemExit("视频打不开，检查路径")
cap.set(cv2.CAP_PROP_POS_FRAMES, 1500)
ret,frame = cap.read()
gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray,(5,5),0)
print(f"整图{gray.shape}")
print(f"彩色像素 frame[1050,1000] = {frame[1050,1000]}")
print(f"灰色像素 gray[1050,1000] = {gray[1050,1000]}")
print(f"灯条间背景 gray[1050,1100] ={gray[1050,1100]}")
print(f"另一根灯条 gray[1050,1230] ={gray[1050,1230]}")

roi = blur[960:1140,950:1270]
print(f"切片 {roi.shape}")
cv2.imshow("roi",roi)
cv2.waitKey(0)
cv2.destroyAllWindows()
cap.release()
