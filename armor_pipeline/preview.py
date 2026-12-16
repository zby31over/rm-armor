import cv2
import numpy as np
import config
import detector

# 从头顺序读每一帧，像播放器一样连续播放
cap = cv2.VideoCapture(config.VIDEO_PATH)

th = 160          # 当前二值化阈值；按 o 在 160 / 190 之间切换对比（160能检出细暗灯条）
base_threshold = config.BINARY_THRESHOLD

strict = False    # 配对模式：False=全局配对(pair_all)，True=严格配对(pair_strict)；按 k 切换

while True:
    ret, frame = cap.read()
    if not ret:          # 读到视频结尾就退出
        break

    config.BINARY_THRESHOLD = th
    lights = detector.find_lights(frame)
    # 关键：先配对再画框。pair_all 内部要按灯条原始像素判色，
    # 一旦画上绿框红点，判色就被污染（红会变 unknown），所以必须在画框之前调用。
    armors = (detector.pair_strict(lights, frame, "auto") if strict
              else detector.pair_all(lights, frame, "auto"))

    for corners in lights:
        pts = np.array(corners, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
        for n, xy in enumerate(corners):
            cv2.circle(frame, xy, 4, (0, 0, 255), -1)
            cv2.putText(frame, str(n + 1), (xy[0] + 6, xy[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # 把画面里所有装甲板的 4 个角点各连成一个粗框（品红色）
    # 用 pair_all 而不是 pair_lights：一次框出每辆车，不漏蓝色那辆
    for armor in armors:
        box = np.array(armor, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [box], True, (255, 0, 255), 3)

    # 左上角显示当前阈值和操作提示
    mode_name = "strict(高+对齐)" if strict else "global(全局)"
    cv2.putText(frame, "th=%d 灯条=%d | pair:%s | o:160/190 k:配对 q:quit" %
                (th, len(lights), mode_name),
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("preview", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):          # q 退出
        break
    elif key == ord("o"):        # o 切换阈值，直观对比细暗灯条检出效果
        th = 190 if th == 160 else 160
    elif key == ord("k"):        # k 切换配对模式：全局 vs 严格(高度相近+y对齐)
        strict = not strict

config.BINARY_THRESHOLD = base_threshold   # 退出时还原，不影响别的程序
cap.release()
cv2.destroyAllWindows()
