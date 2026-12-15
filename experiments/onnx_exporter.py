from ultralytics import YOLO

def main():
    model_path = input("Введи путь к модели: ")

    model = YOLO(model_path)
    model.export(format="onnx",
                 opset=17,
                 dynamic=True)

if __name__ == "__main__":
    main()