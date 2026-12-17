import argparse
import cv2
import numpy as np

import config
import detector
import pnp_solver
import yolo_detector


def detect_and_solve(frame, detector_name, mode):
    """主链一步：一帧图 -> 灯条/装甲板 -> PnP 位姿 -> 重投影 RMS。
    返回 (armor, lights, colors, ok, rvec, tvec, rms)；没配到装甲板时 armor 为 None。
    单帧基准和滤波都调用它，保证滤波吃的是同一条链算出的 Z。"""
    if detector_name == "cv":
        lights = detector.find_lights(frame)
        colors = detector.colors_of(frame, lights)
        armor = detector.pair_lights(lights, frame, mode)
    else:
        colors = None
        lights, armor = yolo_detector.find_armor(frame)

    if armor is None:
        return None, lights, colors, None, None, None, None
    ok, rvec, tvec, rms = pnp_solver.solve(armor)
    return armor, lights, colors, ok, rvec, tvec, rms


def moving_average(data, k):
    """滑动平均：第 i 个值取它和前面 k-1 个值的算术平均，窗口不足按实际个数。
    纯循环，不引入额外库，与 opencv/cv08.py 口径一致。"""
    out = []
    for i in range(len(data)):
        start = max(0, i - k + 1)
        s = 0.0
        for j in range(start, i + 1):
            s += data[j]
        out.append(s / (i - start + 1))
    return out


def run_filter(video, frame_no, detector_name, mode):
    """主链末端滤波：从 frame_no 起连续取 config.FILTER_FRAMES 帧，
    每帧都走 detect_and_solve 拿 Z，再对 Z 序列滑动平均并导出对比表。"""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print("滤波：视频打开失败")
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)

    frame_nos, zs = [], []          # 通过距离合理性检查、进入平滑序列的帧
    dropped = []                    # (帧号, Z, 原因)：被挡掉的帧，留证据
    anchor = None                   # 锚 = 第一帧有效 Z，即 --frame 那一帧
    for n in range(config.FILTER_FRAMES):
        ret, frame = cap.read()
        if not ret:
            break
        no = frame_no + n
        armor, _, _, _, _, tvec, _ = detect_and_solve(frame, detector_name, mode)
        if armor is None:
            print(f"滤波：第 {no} 帧没配到装甲板，跳过")
            dropped.append((no, "", "没配到装甲板"))
            continue
        z = tvec[2][0]
        if anchor is None:
            anchor = z
        # 距离合理性检查：偏离锚太多 = 主链锁到了另一块板/另一辆车，
        # 是系统性换目标，不是随机抖动，不能交给滑动平均去"摊平"。
        if config.FILTER_Z_RATIO > 0 and abs(z - anchor) > anchor * config.FILTER_Z_RATIO:
            print(f"滤波：第 {no} 帧 Z={z:.3f}m 偏离锚{anchor:.3f}m 超{config.FILTER_Z_RATIO:.0%}，判为目标切换，剔除")
            dropped.append((no, z, "距离不合理"))
            continue
        frame_nos.append(no)
        zs.append(z)
    cap.release()

    if not zs:
        print("滤波：没有可用的 Z")
        return

    smooth = moving_average(zs, config.FILTER_K)
    print("帧号    滤波前Z  滤波后Z")
    for n in range(len(zs)):
        print(f"{frame_nos[n]}   {zs[n]:.4f}   {smooth[n]:.4f}")
    print(f"滤波前波动范围 {max(zs)-min(zs):.4f}m")
    print(f"滤波后波动范围 {max(smooth)-min(smooth):.4f}m")

    with open("filter_result.csv", "w") as f:
        f.write("frame,z_raw,z_filtered,status\n")
        for n in range(len(zs)):
            f.write(f"{frame_nos[n]},{zs[n]:.6f},{smooth[n]:.6f},kept\n")
        for no, z, why in dropped:
            if z == "":
                f.write(f"{no},,,dropped:{why}\n")
            else:
                f.write(f"{no},{z:.6f},,dropped:{why}\n")
    print("已导出 filter_result.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video",default=config.VIDEO_PATH)
    ap.add_argument("--frame",type=int,default=config.DEFAULT_FRAME)
    ap.add_argument("--mode",default=config.DEFAULT_MODE,choices=["auto","red","blue"])
    ap.add_argument("--detector",default="cv",choices=["cv","yolo"])
    ap.add_argument("--filter",action="store_true",
                    help="主链末端对连续帧的 Z 做滑动平均（参数在 config.py 的 FILTER_*）")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    print(f"打开成功：{cap.isOpened()}")
    if not cap.isOpened():
        raise SystemExit()
    cap.set(cv2.CAP_PROP_POS_FRAMES,args.frame)
    ret,frame = cap.read()
    cap.release()
    if not ret:
        print("读帧失败")
        return

    armor, lights, colors, ok, rvec, tvec, rms = detect_and_solve(frame, args.detector, args.mode)
    if args.detector == "cv":
        print(f"模式{args.mode} | 各灯条的颜色{colors}")
    if armor is None:
        print("没配到装甲板")
        return
    print(f"装甲板4角{armor}")
    print(f"解算成功{ok}距离 Z={tvec[2][0]:.3f}m")
    print(f"重投影 RMS={rms:.3f}px")

    for corners in lights:
        pts = np.array(corners,dtype=np.int32).reshape(-1,1,2)
        cv2.polylines(frame,[pts],True,(0,255,0),2)
        for n, xy in enumerate(corners):
            cv2.circle(frame,xy,4,(0,0,255),-1)
            cv2.putText(frame,str(n + 1),(xy[0] + 6,xy[1]-6),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
    cv2.imwrite("result_vis.png",frame)

    with open("result.csv","w") as f:
        f.write("frame,x0,y0,x1,y1,x2,y2,x3,y3,rx,ry,rz,tx,ty,tz,rms\n")
        line = str(args.frame)
        for xy in armor:
            line +=f",{xy[0]},{xy[1]}"
        for v in rvec.reshape(3):
                line += f",{v:.6f}"
        for v in tvec.reshape(3):
                line += f",{v:.6f}"
        line += f",{rms:.3f}"
        f.write(line + "\n")
    print("已导出 result.csv / result_vis.png")

    if args.filter:
        print("--- 主链滤波（滑动平均）---")
        run_filter(args.video, args.frame, args.detector, args.mode)

if __name__ == "__main__":
    main()
