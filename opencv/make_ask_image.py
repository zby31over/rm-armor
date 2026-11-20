import cv2

cap = cv2.VideoCapture("C:/Users/ZBY/Videos/original_video.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 1500)
ret, frame = cap.read()
cap.release()

if not ret:
    raise SystemExit("没读到第 1500 帧，检查视频路径")

# A：近处、画面里最大的那块装甲板（蓝色灯条），就是算 2.00m 用的那块
cv2.rectangle(frame, (940, 950), (1280, 1150), (0, 255, 0), 3)
cv2.putText(frame, "A  NEAREST  ~2m ?", (940, 935),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

# B：远处那块（红/橙灯条），明显更小，不是要问的那块
cv2.rectangle(frame, (575, 635), (735, 735), (0, 255, 255), 2)
cv2.putText(frame, "B  FAR", (575, 625),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

out = "D:/python_demo/opencv/ask_senior.png"
cv2.imwrite(out, frame)
print("已生成:", out)
