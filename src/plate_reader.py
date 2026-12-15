from pathlib import Path

import numpy as np
from ultralytics import YOLO
from src.config import PLATE_RE, CONF_THR

class PlateReader:
    """
    Распознавание номера по картинке.

    Загружает модель один раз, затем читает номера с любого числа картинок.
    Находит символы, сортирует их по x слева направо и склеивает в строку.
    Неверный формат номера только помечается флагом, строка не исправляется.
    """

    def __init__(self, weights: str | Path, imgsz: int = 640,
                 conf_thr: float = CONF_THR, iou: float = 0.5) -> None:
        """
        :param weights: str | Path – путь к весам (.pt или .onnx)
        :param imgsz: int – размер входа модели (для .onnx тот же, что при экспорте)
        :param conf_thr: float – порог уверенности для символа
        :param iou: float – порог IoU для NMS
        """
        self.model = YOLO(str(weights), task="detect")
        self.imgsz = imgsz
        self.conf_thr = conf_thr
        self.iou = iou

    def read_full(self, image: str | Path | np.ndarray) -> tuple[str, bool, float]:
        """
        Номер с флагом формата и уверенностью.

        :param image: str | Path | np.ndarray – путь к картинке или картинка (BGR, как в cv2)

        :return: кортеж (строка номера, формат верный, уверенность номера),
                 уверенность номера = минимальный confidence среди символов;
                 если ничего не найдено, возвращает ('', False, 0.0)
        """
        source = image if isinstance(image, np.ndarray) else str(image)
        result = self.model.predict(source, imgsz=self.imgsz, conf=self.conf_thr,
                                    iou=self.iou, agnostic_nms=True, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return "", False, 0.0

        xyxy = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        conf = result.boxes.conf.cpu().numpy()

        order = np.argsort((xyxy[:, 0] + xyxy[:, 2]) / 2)
        plate = "".join(self.model.names[c] for c in classes[order])
        return plate, bool(PLATE_RE.match(plate)), float(conf.min())

    def read(self, image: str | Path | np.ndarray) -> str:
        """
        Номер строкой.

        :param image: str | Path | np.ndarray – путь к картинке или картинка (BGR, как в cv2)

        :return: строка номера, например '9246DTA'; пустая строка, если символы не найдены
        """
        return self.read_full(image)[0]
