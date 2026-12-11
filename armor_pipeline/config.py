#相机内参（6mm镜头）
K = [
    [3571.1890927935297,0.0,683.5999418028833],
    [0.0,3569.0234714126823,565.5838917436471],
    [0.0,0.0,1.0],
]

# 相机畸变参数【k1,k2,p1,p2,k3]
D = [-0.029757126887136703,0.371503828585697,
     0.0011898367108863406,-0.0025516396408119418,0.0]

# 装甲板真实尺寸（米）：小装甲板 135 * 55 mm
ARMOR_W = 0.135
ARMOR_H = 0.055

# 图像处理参数
BINARY_THRESHOLD = 190
MIN_AREA =100
MIN_HW_RATIO = 2.0

#默认输入
VIDEO_PATH = "C:/Users/ZBY/Videos/original_video.mp4"
DEFAULT_FRAME = 1500

#红蓝模式参数
DEFAULT_MODE = "auto"  #auot/red/blue
COLOR_BRIGHT = 150   #只看比它亮的像素（灯条本身）
COLOR_RB_GAP = 60    #|R-B|超过它才判色，否则unknown