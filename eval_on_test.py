import tempfile
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO

from src.config import TEST_DATA, TRAIN_DATA_YAML, FINAL_MODEL

from experiments.metrics import per_class_metrics


def make_eval_yaml(images_dir: Path, base_yaml: Path, out_path: Path) -> Path:
    '''

    Конфиг датасета для проверки на папке.
    Берет обучающий yaml (имена и число классов), убирает ключ path и направляет
    train, val и test на одну папку с картинками. Txt-разметка должна лежать
    рядом с картинками или в соседней папке labels.

    :param images_dir: Path – папка с картинками (и txt-разметкой)
           base_yaml: Path – data.yaml обучающего датасета
           out_path: Path – куда записать новый yaml

    :return: Path – путь к созданному yaml
    '''
    cfg = yaml.safe_load(base_yaml.read_text())
    cfg.pop("path", None)
    cfg.update({
        "train": str(images_dir),
        "val": str(images_dir),
        "test": str(images_dir),
    })
    out_path.write_text(yaml.dump(cfg, sort_keys=False))
    return out_path


def evaluate_model(final_model_path: Path, images_dir: Path, base_yaml: Path, imgsz: int = 640) -> pd.DataFrame:
    """
    Оценка финальной модели на тестовой выборке

    :param model: YOLO – обученная модель
    :param images_dir: Path – папка с изображениями
    :param base_yaml: Path – data.yaml обучающего датасета
    :param imgsz: int – размер входного изображения

    :return: pd.DataFrame с метриками по классам
    """

    with tempfile.TemporaryDirectory() as tmp:
        data_yaml = make_eval_yaml(
            images_dir,
            base_yaml,
            Path(tmp) / "eval.yaml"
        )
        model = YOLO(final_model_path)

        res = model.val(
            data=str(data_yaml),
            split="test",
            imgsz=imgsz,
            plots=False,
            verbose=False
        )

        return per_class_metrics(res, model.names)

def main() -> None:

    results = evaluate_model(FINAL_MODEL, TEST_DATA, TRAIN_DATA_YAML)

    print(results.to_string())


if __name__ == "__main__":
    main()
