from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.infer import PLATE_RE, decode_plate
from src.config import CLASSES

def load_test_gt(val_dir: Path) -> pd.Series:
    """
    Эталонные номера из YOLO-разметки.

    Читает txt-файлы из labels/, сортирует боксы
    по x центра и склеивает классы в строку.

    :param val_dir: Path – директория с images/ и labels/

    :return: pd.Series, индекс – имя файла без расширения,
             значение – строка номера
    """

    labels_dir = val_dir / "labels" if (val_dir / "labels").exists() else val_dir
    plates = {}

    for txt_file in sorted(labels_dir.glob("*.txt")):
        boxes = []

        for line in txt_file.read_text().strip().splitlines():
            parts = line.split()
            boxes.append((
                float(parts[1]),
                CLASSES[int(parts[0])]
            ))

        boxes.sort(key=lambda b: b[0])
        plates[txt_file.stem] = "".join(
            name for _, name in boxes
        )

    return pd.Series(plates)


def levenshtein(a: str, b: str) -> int:
    '''

    Расстояние Левенштейна.
    Минимальное число вставок, удалений и замен символов, чтобы превратить a в b.

    :param a: str – первая строка
           b: str – вторая строка

    :return: int – расстояние
    '''
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate(preds: dict[str, pd.DataFrame], gt: pd.Series, conf_thr: float) -> dict[str, float]:
    '''

    Метрики по строке номера при заданном пороге.
    Plate Accuracy – доля номеров, распознанных целиком верно.
    CER – суммарное расстояние Левенштейна, деленное на суммарную длину эталонов.
    Также считает долю пустых предсказаний и предсказаний с неверным форматом.

    :param preds: словарь {имя файла: предсказания} из predict_boxes
           gt: pd.Series – эталонные строки, индекс – имя файла
           conf_thr: float – порог уверенности

    :return: словарь с ключами conf, plate_acc, cer, empty_share, invalid_format_share
    '''
    pred_str = {f: decode_plate(preds[f], conf_thr)[0] for f in gt.index}
    dist = sum(levenshtein(pred_str[f], gt[f]) for f in gt.index)
    total_len = sum(len(gt[f]) for f in gt.index)
    n = len(gt)

    return {
        "conf": conf_thr,
        "plate_acc": sum(pred_str[f] == gt[f] for f in gt.index) / n,
        "cer": dist / total_len,
        "empty_share": sum(p == "" for p in pred_str.values()) / n,
        "invalid_format_share": sum(not PLATE_RE.match(p) for p in pred_str.values()) / n,
    }


def sweep_threshold(preds: dict[str, pd.DataFrame], gt: pd.Series,
                    thresholds: list[float]) -> pd.DataFrame:
    '''

    Подбор порога уверенности.
    Считает метрики по строке для каждого порога из списка.

    :param preds: словарь {имя файла: предсказания} из predict_boxes
           gt: pd.Series – эталонные строки, индекс – имя файла
           thresholds: list[float] – пороги для перебора

    :return: pd.DataFrame, одна строка = один порог, колонки как в evaluate
    '''
    return pd.DataFrame([evaluate(preds, gt, t) for t in thresholds]).round(4)


def error_table(preds: dict[str, pd.DataFrame], gt: pd.Series, conf_thr: float) -> pd.DataFrame:
    '''

    Таблица неверно прочитанных номеров.
    Для каждого номера, где предсказание не совпало с эталоном, определяет тип ошибки:
    'пропуск' (предсказанная строка короче), 'лишний' (длиннее),
    'подмена' (длина та же, но символы разные).

    :param preds: словарь {имя файла: предсказания} из predict_boxes
           gt: pd.Series – эталонные строки, индекс – имя файла
           conf_thr: float – порог уверенности

    :return: pd.DataFrame с колонками file, true, pred, dist, error_type, plate_conf
             (только ошибочные номера, отсортированы по dist по убыванию)
    '''
    rows = []
    for f in gt.index:
        pred, conf = decode_plate(preds[f], conf_thr)
        if pred == gt[f]:
            continue
        if len(pred) < len(gt[f]):
            kind = "пропуск"
        elif len(pred) > len(gt[f]):
            kind = "лишний"
        else:
            kind = "подмена"
        rows.append({"file": f, "true": gt[f], "pred": pred,
                     "dist": levenshtein(pred, gt[f]),
                     "error_type": kind, "plate_conf": round(conf, 3)})
    return pd.DataFrame(rows).sort_values("dist", ascending=False)


def substitution_pairs(errors: pd.DataFrame) -> pd.Series:
    '''

    Частые подмены символов.
    Берет ошибки типа 'подмена' (длины совпадают) и считает пары
    (верный символ -> предсказанный символ).

    :param errors: pd.DataFrame – результат error_table

    :return: pd.Series, индекс вида 'верный->предсказанный', значение – сколько раз,
             отсортирована по убыванию
    '''
    pairs = Counter()
    for _, r in errors[errors.error_type == "подмена"].iterrows():
        for t, p in zip(r["true"], r["pred"]):
            if t != p:
                pairs[f"{t}->{p}"] += 1
    return pd.Series(pairs, dtype=int).sort_values(ascending=False)


def show_errors(
    errors: pd.DataFrame,
    preds: dict[str, pd.DataFrame],
    val_dir: Path,
    names: dict[int, str],
    conf_thr: float,
    n: int = 12,
    ncols: int = 3
) -> None:
    """
    Отрисовка ошибочных номеров.

    Зеленым отображается GT-разметка, красным — предсказания модели.

    :param errors: pd.DataFrame – результат error_table
    :param preds: dict – предсказания из predict_boxes
    :param val_dir: Path – директория с images/ и labels/
    :param names: dict[int, str] – словарь id класса и имени
    :param conf_thr: float – порог уверенности
    :param n: int – количество ошибок для отображения
    :param ncols: int – количество колонок

    :return: None
    """

    img_dir = val_dir / "images"
    labels_dir = val_dir / "labels"

    rows = errors.head(n)
    nrows = (len(rows) + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(6 * ncols, 3.5 * nrows)
    )

    axes = np.atleast_1d(axes).ravel()

    for ax in axes:
        ax.axis("off")

    for ax, (_, r) in zip(axes, rows.iterrows()):

        img_path = next(
            p for p in img_dir.glob(f"{r.file}.*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

        img = cv2.cvtColor(
            cv2.imread(str(img_path)),
            cv2.COLOR_BGR2RGB
        )

        h, w = img.shape[:2]

        label_path = labels_dir / f"{r.file}.txt"

        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue

            cls, cx, cy, bw, bh = line.split()

            x1 = int((float(cx) - float(bw) / 2) * w)
            y1 = int((float(cy) - float(bh) / 2) * h)
            x2 = int((float(cx) + float(bw) / 2) * w)
            y2 = int((float(cy) + float(bh) / 2) * h)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 1)

            cv2.putText(
                img, names[int(cls)],
                (x1, min(h - 3, y2 + 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35, (0, 200, 0), 1
            )

        pred = preds[r.file]

        for _, b in pred[pred.conf >= conf_thr].iterrows():
            cv2.rectangle(
                img,
                (int(b.x1), int(b.y1)),
                (int(b.x2), int(b.y2)),
                (255, 0, 0), 1
            )

            cv2.putText(
                img, b["name"],
                (int(b.x1), max(10, int(b.y1) - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35, (255, 0, 0), 1
            )

        ax.imshow(img)
        ax.set_title(
            f"true: {r.true} | pred: {r.pred} | {r.error_type}",
            fontsize=10
        )

    plt.tight_layout()
    plt.show()