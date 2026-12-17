from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from src.config import TEST_DATA, FINAL_MODEL, CONF_THR, IMG_SZ
from src.infer import decode_plate, predict_boxes
from src.evaluation import levenshtein, load_test_gt


def test_evaluate_model(
    final_model_path: Path,
    images_dir: Path,
    imgsz: int,
    conf_thr: float
) -> pd.DataFrame:
    '''
    Оценка модели на тестовой выборке.
    Проходит по всем тестовым изображениям, получает истинный номер из разметки
    и предсказанный номер от YOLO. Рассчитывает F1-score на уровне символов
    и Plate Accuracy — долю полностью совпавших номеров.

    :param final_model_path: Path – путь к обученной модели
    - images_dir: Path – директория с тестовыми изображениями*
    - imgsz: int – размер изображения для инференса*
    - conf_thr: float – порог уверенности символов*

    :return: pd.DataFrame – таблица с истинными и предсказанными номерами,

    * F1-score и Plate Accuracy для каждого изображения*

    '''

    model = YOLO(final_model_path)

    preds = predict_boxes(
        model=model,
        val_dir=images_dir,
        imgsz=imgsz
    )

    gt = load_test_gt(images_dir)

    rows = []

    for filename, true_plate in gt.items():

        pred_plate, _ = decode_plate(
            preds[filename],
            conf_thr
        )

        distance = levenshtein(true_plate, pred_plate)

        # Символьный F1
        tp = (len(true_plate) + len(pred_plate) - distance) / 2

        precision = tp / len(pred_plate) if pred_plate else 0
        recall = tp / len(true_plate) if true_plate else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        rows.append({
            "true_plate": true_plate,
            "pred_plate": pred_plate,
            "f1": f1,
            "plate_accuracy": int(true_plate == pred_plate)
        })

    return pd.DataFrame(rows)

def main() -> None:

    results = test_evaluate_model(
        FINAL_MODEL,
        TEST_DATA,
        IMG_SZ,
        CONF_THR)

    print("\n=== Test evaluation ===")
    print(results.to_string(index=False))
    print(f"Plate Accuracy: {results['plate_accuracy'].mean():.4f}")
    print(f"Mean F1:        {results['f1'].mean():.4f}")



if __name__ == "__main__":
    main()