from ultralytics import YOLO

MODEL = "D:/python_demo/openvino/yolov8n.pt"
DATA = "D:/python_demo/dataset/data.yaml"
EPOCHS = 50
IMGSZ = 640
BATCH = 8

def main():
    model =YOLO(MODEL)
    model.train(data=DATA,epochs=EPOCHS,imgsz=IMGSZ,batch=BATCH,
                device="cpu",project="D:/python_demo/runs",name="armor")
    print("训练完成，权重在D:/python_demo/runs/armor/weights/best.pt")

main()
