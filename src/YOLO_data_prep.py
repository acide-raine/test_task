import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CLASSES, TRAIN_DATA, YOLO_DATA


CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
IMG_EXT = {".jpg", ".jpeg", ".png"}



def load_boxes(folder: Path) -> pd.DataFrame:
    '''

    Загрузка разметки.
    Читает все xml (Pascal VOC) из папки, одна строка таблицы = один бокс.
    Размер картинки берется из xml.

    :param folder: Path – папка с xml-файлами

    :return: pd.DataFrame с колонками
             file, img_w, img_h, class, xmin, ymin, xmax, ymax
    '''
    rows = []

    for xml_path in sorted(folder.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        img_w = int(root.find("size/width").text)
        img_h = int(root.find("size/height").text)

        for obj in root.findall("object"):
            bb = obj.find("bndbox")
            rows.append({"file": xml_path.stem,
                        "img_w": img_w, "img_h": img_h,
                        "class": obj.findtext("name"),
                        "xmin": int(float(bb.findtext("xmin"))),
                        "ymin": int(float(bb.findtext("ymin"))),
                        "xmax": int(float(bb.findtext("xmax"))),
                        "ymax": int(float(bb.findtext("ymax")))})

    return pd.DataFrame(rows)


def plate_text(df_boxes: pd.DataFrame) -> pd.Series:
    '''

    Строка номера для каждой картинки.
    Сортирует боксы по x-координате центра слева направо и склеивает классы.

    :param df_boxes: pd.DataFrame – таблица боксов из load_boxes

    :return: pd.Series, индекс – имя файла, значение – строка номера
    '''
    df = df_boxes.copy()
    df["cx"] = (df.xmin + df.xmax) / 2
    df = df.sort_values(["file", "cx"])
    return df.groupby("file")["class"].apply("".join)


def rarest_class_per_image(df_boxes: pd.DataFrame) -> pd.Series:
    '''

    Самый редкий класс на каждой картинке.
    Нужен как метка для стратификации: картинки с редкими буквами
    распределяются по train и val равномерно.

    :param df_boxes: pd.DataFrame – таблица боксов из load_boxes

    :return: pd.Series, индекс – имя файла, значение – самый редкий класс на картинке
    '''
    freq = df_boxes["class"].value_counts()
    df = df_boxes.assign(freq=df_boxes["class"].map(freq)).sort_values("freq")
    return df.groupby("file")["class"].first()


def split_files(plates: pd.Series, df_boxes: pd.DataFrame,
                n_splits: int = 5, seed: int = 42) -> tuple[list[str], list[str]]:
    '''

    Разбиение на train и val.
    Использует StratifiedGroupKFold: группа = номер, стратификация = самый редкий класс.
    Берет первый фолд как val, то есть val ~ 1 / n_splits данных.

    :param plates: pd.Series – строки номеров из plate_text (индекс = имя файла)
           df_boxes: pd.DataFrame – таблица боксов из load_boxes
           n_splits: int – число фолдов (5 -> val около 20%)
           seed: int – зерно генератора случайных чисел

    :return: кортеж (train_files, val_files) – списки имен файлов без расширения
    '''
    strat = rarest_class_per_image(df_boxes).reindex(plates.index)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf.split(plates.index, strat, groups=plates.values))
    return list(plates.index[tr_idx]), list(plates.index[va_idx])


def find_image(folder: Path, stem: str) -> Path:
    '''

    Поиск картинки по имени.
    Ищет файл с нужным именем и расширением картинки
    (чтобы случайно не взять xml или txt с тем же именем).

    :param folder: Path – папка с данными
           stem: str – имя файла без расширения

    :return: Path – путь к картинке
    '''
    return next(p for p in folder.glob(f"{stem}.*") if p.suffix.lower() in IMG_EXT)


def make_yolo_split(df_boxes: pd.DataFrame, file_list: list[str], split_name: str) -> None:
    '''

    Сохранение одной части датасета в формате YOLO.
    Копирует картинки в <split>/images и пишет разметку в <split>/labels:
    одна строка = 'class_id cx cy w h', координаты нормированы на размер картинки.

    :param df_boxes: pd.DataFrame – таблица боксов из load_boxes
           file_list: list[str] – имена файлов (без расширения) этой части
           split_name: str – 'train' или 'val'

    :return: None, файлы записываются на диск
    '''
    img_dir = YOLO_DATA / split_name / "images"
    lbl_dir = YOLO_DATA / split_name / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for f in file_list:
        src = find_image(TRAIN_DATA, f)
        shutil.copy2(src, img_dir / f"{f}.jpeg")

        group = df_boxes[df_boxes.file == f]
        img_w, img_h = group.iloc[0].img_w, group.iloc[0].img_h
        lines = []
        for _, r in group.iterrows():
            cx = (r.xmin + r.xmax) / 2 / img_w
            cy = (r.ymin + r.ymax) / 2 / img_h
            w = (r.xmax - r.xmin) / img_w
            h = (r.ymax - r.ymin) / img_h
            lines.append(f"{CLASS_TO_ID[r['class']]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (lbl_dir / f"{f}.txt").write_text("\n".join(lines))

def main() -> None:
    boxes = load_boxes(TRAIN_DATA)
    plates = plate_text(boxes)

    train_files, val_files = split_files(plates, boxes)

    assert not set(plates[train_files]) & set(plates[val_files]), "Номера пересекаются между train и val"

    if YOLO_DATA.exists():
        shutil.rmtree(YOLO_DATA)

    make_yolo_split(boxes, train_files, "train")
    make_yolo_split(boxes, val_files, "val")

    split_df = pd.DataFrame({
        "file": train_files + val_files,
        "split": ["train"] * len(train_files) + ["val"] * len(val_files),
    })

    split_df["plate"] = split_df.file.map(plates)
    split_df.to_csv(YOLO_DATA / "split.csv", index=False)

    data_yaml = {
        "train": "train/images",
        "val": "val/images",
        "nc": len(CLASSES),
        "names": CLASSES
    }

    with open(YOLO_DATA / "data.yaml", "w") as f:
        yaml.dump(data_yaml, f, sort_keys=False)


if __name__ == "__main__":
    main()