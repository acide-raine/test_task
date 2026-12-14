from pathlib import Path
import re

from ultralytics import YOLO

ROOT = Path(__file__).parent.parent

DATA_DIR = ROOT / "Data"

TRAIN_DATA = DATA_DIR / "train"
TEST_DATA = DATA_DIR / "test"

IMG_EXT = {".jpg", ".jpeg", ".png"}

CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
           'A', 'B', 'D', 'E', 'G', 'H', 'J', 'K', 'L', 'N',
           'R', 'S', 'T', 'U', 'V', 'X', 'Z']

PLATE_RE = re.compile(r"^\d{1,4}[ABDEGHJKLNRSTUVXZ]{3}$")

YOLO_DATA = DATA_DIR / "yolo_format"
TRAIN_DATA_YAML = YOLO_DATA / "data.yaml"

AUG_DATA = DATA_DIR / "yolo_format_aug"
TRAIN_DATA_AUG_YAML = AUG_DATA / "data.yaml"

YOLO_MODEL = YOLO(ROOT / "models/Yolo_plate_detector.pt")

YOLO_AUG_MODEL = YOLO(ROOT / "models/Yolo_aug_plate_detector.onnx")

FINAL_MODEL = ROOT / "models/Yolo_aug_plate_detector.onnx"

CONF_THR = 0.2