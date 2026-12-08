import cv2
import numpy as np
import config

def solve(armor_corners):
    K = np.array(config.K,dtype=np.float64)
    D = np.array(config.D,dtype=np.float64)

    w,h = config.ARMOR_W,config.ARMOR_H
    obj = np.array([
        [-w / 2, h / 2,0],
        [ w / 2, h / 2,0],
        [ w / 2,-h / 2,0],
        [-w / 2,-h / 2,0],
    ],dtype=np.float64)

    img = np.array(armor_corners,dtype=np.float64)
    ok,rvec,tvec = cv2.solvePnP(obj,img,K,D)

    proj,_ = cv2.projectPoints(obj,rvec,tvec,K,D)
    proj = proj.reshape(-1,2)
    total = 0.0
    for k in range(4):
        dx = proj[k][0] - img[k][0]
        dy = proj[k][1] - img[k][1]
        total += dx * dx + dy * dy
    rms = (total / 4) ** 0.5
    return ok,rvec,tvec,rms

