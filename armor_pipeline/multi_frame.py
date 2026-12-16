import cv2
import numpy as np

import config
import detector
import pnp_solver

STEP = 60   #每60帧抽1帧（6181/60 ~= 103帧）
OUT  = "multi_result.csv"

def main():
    cap = cv2.VideoCapture(config.VIDEO_PATH)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = list(range(0,total,STEP))
    print(f"视频{total}帧，抽{len(frames)}帧（每{STEP}帧）")

    rows = []
    worst = None
    worst_frame = None
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES,f)
        ret,frame = cap.read()
        if not ret:
            rows.append((f,"读帧失败",0,0))
            continue
        lights = detector.find_lights(frame)
        armor = detector.pair_lights(lights,frame,"auto")
        if armor is None:
            rows.append((f,"没配到",0,0))
            continue
        ok,rvec,tvec,rms = pnp_solver.solve(armor)
        z = tvec[2][0]
        rows.append((f,"成功",z,rms))
        if worst is None or rms > worst[2]:
            worst = (f,z,rms,armor)
            worst_frame = frame.copy()
    cap.release()

    with open(OUT,"w") as fp:
        fp.write("frame,status,z_m,rms_px\n")
        for f, st, z, rms in rows:
            fp.write(f"{f},{st},{z:.6f},{rms:.6f}\n")

    ok_rows = [r for r in rows if r[1] == "成功"]
    print(f"\n成功 {len(ok_rows)} / {len(rows)} 帧（{len(ok_rows)/len(rows)*100:.1f}%）")
    if ok_rows:
        zs = np.array([r[2] for r in ok_rows])
        rs = np.array([r[3] for r in ok_rows])
        print(f"Z   : 中位 {np.median(zs):.3f}m  范围 [{zs.min():.3f}, {zs.max():.3f}]m")
        print(f"RMS : 中位 {np.median(rs):.3f}px  范围 [{rs.min():.3f}, {rs.max():.3f}]px")
        print(f"RMS < 1px 的帧：{(rs < 1).sum()} / {len(rs)}（{(rs<1).sum()/len(rs)*100:.1f}%）")
        if worst:
            print(f"最差帧：第 {worst[0]} 帧  RMS={worst[2]:.3f}px  Z={worst[1]:.3f}m")
            pts = np.array(worst[3], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(worst_frame, [pts], True, (0, 0, 255), 2)
            cv2.imwrite("worst_frame.png", worst_frame)
            print(f"已导出 worst_frame.png（最差帧定位图）")


main()
