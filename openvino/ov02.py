import numpy as np
import openvino as ov
from ultralytics import YOLO

# 1 拿一个真YOLO模型
model = YOLO("yolov8n.pt")

# 2 导出成OpenVINO IR -- 这一步就是本课
model.export(format="openvino",imgsz=640)

# 3 用ov01 学过的read_model 验收：真能读回
core = ov.Core()
loaded = core.read_model("yolov8n_openvino_model/yolov8n.xml")
print("输入：",list(loaded.inputs[0].shape))
print("输出：",list(loaded.outputs[0].shape))

# 4 编译 + 推理确认一次，确认真能跑
compiled = core.compile_model(loaded,"CPU")
data = np.zeros((1,3,640,640),dtype=np.float32)
res = compiled([data])[compiled.output(0)]
print("推理输出：",res.shape)
print("====全部通过====")