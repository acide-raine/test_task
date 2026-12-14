import json
from datetime import datetime
from pathlib import Path


def log_prediction(log_path: Path, image_path: Path, plate: str,
                   is_valid: bool, conf: float) -> None:
    '''

    Запись одного предсказания в лог.
    Добавляет строку в JSONL-файл (одна строка = один JSON). Папка для лога
    создается, если ее нет.

    :param log_path: Path – путь к файлу лога
           image_path: Path – путь к обработанной картинке
           plate: str – распознанная строка номера
           is_valid: bool – формат номера корректный
           conf: float – уверенность номера

    :return: None, запись добавляется в файл
    '''
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "image": str(image_path),
        "plate": plate,
        "valid_format": is_valid,
        "conf": round(conf, 4),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
