import argparse
import cv2
import numpy as np

import config
import detector
import pnp_solver
import yolo_detector

def main():
    ap =argparse.ArgumentParser()
    ap.add_argument("--video",default=config.VIDEO_PATH)
    ap.add_argument("--frame",type=int,default=config.DEFAULT_FRAME)
    ap.add_argument("--mode",default=config.DEFAULT_MODE,choices=["auto","red","blue"])
    ap.add_argument("--detector",default="cv",choices=["cv","yolo"])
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

    if args.detector == "cv":
        lights = detector.find_lights(frame)
        colors = detector.colors_of(frame,lights)
        print(f"模式{args.mode} | 各灯条的颜色{colors}")
        armor = detector.pair_lights(lights,frame,args.mode)
    else:
        lights,armor = yolo_detector.find_armor(frame)



    if armor is None:
        print("没配到装甲板")
        return
    print(f"装甲板4角{armor}")

    ok,rvec,tvec,rms = pnp_solver.solve(armor)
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
if __name__ == "__main__":
    main()


