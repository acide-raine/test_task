from ultralytics import YOLO

model = YOLO("/models/Yolo_aug_plate_detector.pt")
model.export(format="onnx", opset=17, dynamic=True)
