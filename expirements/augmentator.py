import albumentations as A
import cv2

from pathlib import Path
import shutil

import yaml

from src.config import YOLO_DATA, AUG_DATA

def build_augmenter(seed: int = 42) -> A.Compose:
    '''

    Набор аугментаций для картинок с боксами.
    Поворот на небольшой угол, обычное размытие, смазание (motion blur)
    и яркость/контраст. Горизонтального отражения нет: оно зеркалит символы.
    Боксы пересчитываются вместе с картинкой.

    :param seed: int – зерно генератора случайных чисел (нужна albumentations >= 2.0)

    :return: A.Compose, вызывается как aug(image=..., bboxes=..., class_ids=...)
    '''
    return A.Compose(
        [
            A.Rotate(limit=5, border_mode=cv2.BORDER_REPLICATE, p=0.5),
            A.Blur(blur_limit=(3, 5), p=0.3),
            A.MotionBlur(blur_limit=(3, 7), p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_ids"], min_visibility=0.3),
        seed=seed,
    )


def read_yolo_labels(label_path: Path) -> tuple[list[list[float]], list[int]]:
    '''

    Чтение YOLO-разметки.
    Читает строки 'class_id cx cy w h' и обрезает боксы по границам картинки,
    иначе Albumentations падает на координатах чуть больше 1.

    :param label_path: Path – путь к txt-файлу разметки

    :return: кортеж (боксы [cx, cy, w, h] в долях от картинки, id классов)
    '''
    boxes, class_ids = [], []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx), float(cy), float(w), float(h)
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        boxes.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        class_ids.append(int(cls))
    return boxes, class_ids


def augment_split(split_dir: Path, augmenter: A.Compose, n_copies: int) -> tuple[int, int]:
    '''

    Аугментация одной части датасета.
    Для каждой картинки делает n_copies новых и сохраняет рядом с оригиналами
    (имя вида <имя>_aug0.jpeg). Если после аугментации потерялся хотя бы один бокс,
    копия не сохраняется: иначе в обучение попадет неполная разметка.

    :param split_dir: Path – папка части датасета (с подпапками images и labels)
           augmenter: A.Compose – результат build_augmenter
           n_copies: int – сколько аугментированных копий делать для каждой картинки

    :return: кортеж (сколько копий сохранено, сколько отброшено)
    '''
    img_dir, lbl_dir = split_dir / "images", split_dir / "labels"
    saved, skipped = 0, 0
    for img_path in sorted(img_dir.glob("*.jpeg")):
        if "_aug" in img_path.stem:
            continue
        boxes, class_ids = read_yolo_labels(lbl_dir / f"{img_path.stem}.txt")
        if not boxes:
            continue
        img = cv2.imread(str(img_path))
        for k in range(n_copies):
            out = augmenter(image=img, bboxes=boxes, class_ids=class_ids)
            if len(out["bboxes"]) != len(boxes):
                skipped += 1
                continue
            name = f"{img_path.stem}_aug{k}"
            cv2.imwrite(str(img_dir / f"{name}.jpeg"), out["image"])
            lines = [f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                     for c, (cx, cy, w, h) in zip(out["class_ids"], out["bboxes"])]
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines))
            saved += 1
    return saved, skipped


def make_aug_dataset(src_root: Path, dst_root: Path, n_copies: int = 2, seed: int = 42) -> dict[str, int]:
    '''

    Сборка датасета с аугментациями.
    Копирует исходный датасет в новую папку и добавляет аугментированные копии
    только в train. Val остается без изменений, чтобы метрики были сопоставимы
    с прошлыми запусками. Создает data.yaml для новой папки.

    :param src_root: Path – папка исходного датасета в формате YOLO (train, val, data.yaml)
           dst_root: Path – папка для нового датасета (будет удалена и создана заново)
           n_copies: int – число аугментированных копий на каждую train-картинку
           seed: int – зерно генератора случайных чисел

    :return: словарь {'original': исходных картинок в train,
                      'augmented': сохранено копий, 'skipped': отброшено копий}
    '''
    if dst_root.exists():
        shutil.rmtree(dst_root)
    shutil.copytree(src_root / "train", dst_root / "train")
    shutil.copytree(src_root / "val", dst_root / "val")

    n_original = len(list((dst_root / "train" / "images").glob("*.jpeg")))
    saved, skipped = augment_split(dst_root / "train", build_augmenter(seed), n_copies)

    cfg = yaml.safe_load((src_root / "data.yaml").read_text())
    (dst_root / "data.yaml").write_text(yaml.dump(cfg, sort_keys=False))

    return {"original": n_original, "augmented": saved, "skipped": skipped}


if __name__ == "__main__":
    make_aug_dataset(YOLO_DATA, AUG_DATA, n_copies=2)