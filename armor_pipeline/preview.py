import cv2
import numpy as np
import config
import detector
import pnp_solver

# 从头顺序读每一帧，像播放器一样连续播放
cap = cv2.VideoCapture(config.VIDEO_PATH)

th = 160          # 当前二值化阈值；按 o 在 160 / 190 之间切换对比（160能检出细暗灯条）
base_threshold = config.BINARY_THRESHOLD

strict = True     # 配对模式：默认 True=按车分开(pair_by_car)，结构上杜绝跨车错配；按 k 切到全局(pair_all)对比

zs = []           # 逐帧 Z 序列，给滑动平均用（窗口 config.FILTER_K，与 main.py --filter 同口径）

# 画轴的位姿历史：只平滑"画面上的坐标轴"，HUD 的 T/R 仍是每帧 PnP 原始输出
pose_hist = []

_K = np.array(config.K, dtype=np.float64)   # 投影用，把 tvec 投到像素判断"换目标"
_D = np.array(config.D, dtype=np.float64)


def _to_pixel(tvec):
    """把相机系三维点投影到像素坐标，用于判断板中心在画面上的跳变。"""
    p, _ = cv2.projectPoints(tvec.reshape(1, 3).astype(np.float64),
                             np.zeros(3), np.zeros(3), _K, _D)
    return p.reshape(2)


def smooth_pose(rvec, tvec):
    """只平滑朝向 rvec；位置 tvec 始终用当前帧原始值，轴心永远钉在当前装甲板上。

    换目标检测两条：Z 突变超 FILTER_Z_RATIO，或画面中心跳变超 POSE_JUMP_PX。
    同一辆车转到侧面时两块板 Z 几乎相同（躲过 Z 判据），必须靠画面位置识别，
    否则两板位姿被平均 → 轴飞到两板中间空中（第2368帧实例）。
    """
    if pose_hist:
        prev_r, prev_t = pose_hist[-1]
        dz = abs(tvec[2][0] - prev_t[2][0])
        jump_px = float(np.linalg.norm(_to_pixel(tvec) - _to_pixel(prev_t)))
        if (dz > config.FILTER_Z_RATIO * max(abs(prev_t[2][0]), 1e-6)
                or jump_px > config.POSE_JUMP_PX):
            pose_hist.clear()
    pose_hist.append((rvec.copy(), tvec.copy()))
    if len(pose_hist) > config.FILTER_K:
        pose_hist.pop(0)

    # 只平滑朝向：旋转向量先转矩阵逐元素平均，再 SVD 投影回 SO(3)，避免 ±2π 等价表示互相抵消
    Rs = [cv2.Rodrigues(r)[0] for r, _ in pose_hist]
    R_s = np.mean(Rs, axis=0)
    U, _, Vt = np.linalg.svd(R_s)
    if np.linalg.det(U @ Vt) < 0:
        U[:, 2] *= -1
    r_s, _ = cv2.Rodrigues(U @ Vt)
    return r_s, tvec                                            # 位置原样返回：轴心钉在当前板上，不再飞


while True:
    ret, frame = cap.read()
    if not ret:          # 读到视频结尾就退出
        break

    config.BINARY_THRESHOLD = th
    lights = detector.find_lights(frame)
    # 关键：先配对再画框。pair_all 内部要按灯条原始像素判色，
    # 一旦画上绿框红点，判色就被污染（红会变 unknown），所以必须在画框之前调用。
    armors = (detector.pair_by_car(lights, frame, "auto") if strict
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
    mode_name = "byCar(按车分开)" if strict else "global(全局)"
    cv2.putText(frame, "th=%d 灯条=%d | pair:%s | o:160/190 k:配对 q:quit" %
                (th, len(lights), mode_name),
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # PnP 三个输出放一起：R 旋转向量 / T 平移向量 / RMS 重投影误差，外加 Z 原始 vs 滤波值。
    # armors 已按打分排好，取第一块=最优。
    if armors:
        ok, rvec, tvec, rms = pnp_solver.solve(armors[0])
        z_raw = tvec[2][0]
        zs.append(z_raw)
        win = zs[-config.FILTER_K:]                  # 当前帧 + 前 k-1 帧
        z_smooth = sum(win) / len(win)
        z_text = "Z raw=%.4fm  Z smooth=%.4fm" % (z_raw, z_smooth)

        r_draw, t_draw = smooth_pose(rvec, tvec)                 # 平滑后的位姿，只用于画轴
        cv2.drawFrameAxes(frame, np.array(config.K, dtype=np.float64),
                          np.array(config.D, dtype=np.float64), r_draw, t_draw, 0.06, 3)
        t_text = "T=(%.3f, %.3f, %.3f)m  RMS=%.3fpx" % (tvec[0][0], tvec[1][0], tvec[2][0], rms)
        r_text = "R=(%.3f, %.3f, %.3f)  axis X=red Y=green Z=blue" % (rvec[0][0], rvec[1][0], rvec[2][0])
    else:
        pose_hist.clear()        # 没配到板时清空位姿历史，避免隔很多帧后拿旧位姿平均
        z_text = "Z raw=--      Z smooth=--"
        t_text = "T=--  RMS=--"
        r_text = "R=--"
    cv2.putText(frame, z_text, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, t_text, (20, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, r_text, (20, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("preview", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):          # q 退出
        break
    elif key == ord("o"):        # o 切换阈值，直观对比细暗灯条检出效果
        th = 190 if th == 160 else 160
    elif key == ord("k"):        # k 切换配对模式：全局池子 vs 按车分开
        strict = not strict

config.BINARY_THRESHOLD = base_threshold   # 退出时还原，不影响别的程序
cap.release()
cv2.destroyAllWindows()
