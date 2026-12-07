import numpy as np
import openvino as ov
from openvino import opset13 as ops


core = ov.Core()
print("版本:",ov.__version__)
print("设备:",core.available_devices)

x = ops.parameter([1,3],ov.Type.f32,name="input")
one = ops.constant(np.array([[[1.0,1.0,1.0]]],dtype=np.float32))
y = ops.add(x,one)
model = ov.Model([y],[x],"mini")

ov.save_model(model,"ov01.xml")
print("已生成 ov01.xml + ov01.bin")

loaded = core.read_model("ov01.xml")
compiled = core.compile_model(loaded,"CPU")
data = np.array([[0.0,1.0,2.0]],dtype=np.float32)
out = compiled([data])[compiled.output(0)]
print("输入:",data)
print("输出:",out)
