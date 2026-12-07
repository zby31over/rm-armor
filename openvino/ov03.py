import cv2
import numpy as np
import openvino as ov

# 1 读基准帧（跟reference.py同一帧）
cap = cv2.VideoCapture("C:/Users/ZBY/Videos/original_video.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES,1500)
ok,frame = cap.read()
cap.release()
H,W = frame.shape[:2]
print("原图W,H =",W,H,"读取成功 =",ok)

# 2 前处理：一帧→ (1,3,640,640)
rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
small = cv2.resize(rgb,(640,640))
blob = small.astype(np.float32)/255.0
blob = blob.transpose(2,0,1)
blob = blob[np.newaxis,...]
print("喂进去：",blob.shape,"范围",float(blob.min()),"~",float(blob.max()))

# 3 推理（ov02的三行，一模一样）
core = ov.Core()
model = core.read_model("yolov8n_openvino_model/yolov8n.xml")
compiled = core.compile_model(model,"CPU")
out = compiled([blob])[compiled.output(0)]
print("原始输出：",out.shape)

# 4 解析（1，84，8400）→ (8400,84)
pred = out[0].transpose(1,0)
xywh = pred[:,:4]
scores = pred[:,4:].max(axis=1)
cls = pred[:,4:].argmax(axis=1)
top = int(scores.argmax())
print("最高分框：编号",top,"类别",int(cls[top]),"分数",round(float(scores[top]),4))
print("conf>0.25 的框数:",int((scores > 0.25).sum()))

# 5 取最高分那个框：xywh → 4 角点，缩放回原图
cx,cy,bw,bh = xywh[top]
sx,sy = W/640.0,H/640.0
x1,y1 = (cx - bw / 2) * sx,(cy - bh / 2) * sy
x2,y2 = (cx + bw / 2) * sx,(cy + bh / 2) * sy
print("4 角点(原图像素)：TL",round(x1,1),round(y1,1),
      "TR",round(x2,1),round(y1,1),
      "BR",round(x2,1),round(y2,1),
      "BL",round(x1,1),round(y2,1))
