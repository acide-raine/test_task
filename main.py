import argparse
from pathlib import Path

from src.logger import log_prediction
from src.plate_reader import PlateReader
from src.config import TEST_DATA, FINAL_MODEL, CONF_THR
from src import hello

IMG_EXT = {".jpg", ".jpeg", ".png"}


def collect_images(path: Path) -> list[Path]:
    '''

    Список картинок для обработки.
    Если передан файл, возвращает его одного, если папка, то все картинки внутри.
    Путь резолвится относительно текущей рабочей директории.

    :param path: Path – путь к картинке или папке с картинками

    :return: список путей к картинкам
    '''
    path = path.resolve()
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)


def main() -> None:
    '''

    Финальный пайплайн: картинка -> строка номера.
    Загружает модель, для каждой картинки распознает номер, печатает результат
    и записывает его в лог.

    :return: None, результат выводится и пишется в лог
    '''
    hello.main()
    print("-" * 100)

    parser = argparse.ArgumentParser(description="Распознавание номеров")
    parser.add_argument("--input", type=Path, default= TEST_DATA, help="картинка или папка")
    parser.add_argument("--model", type=Path, default=FINAL_MODEL)
    parser.add_argument("--conf", type=float, default=CONF_THR, help="порог уверенности")
    parser.add_argument("--imgsz", type=int, default=640, help="тот же, что при экспорте")
    parser.add_argument("--log", type=Path, default=Path("logs/predictions.jsonl"))
    args = parser.parse_args()

    reader = PlateReader(args.model, imgsz=args.imgsz, conf_thr=args.conf)
    for image_path in collect_images(args.input):
        plate, is_valid, conf = reader.read_full(image_path)
        log_prediction(args.log, image_path, plate, is_valid, conf)
        print(f"{image_path.name}: {plate or '-'} | valid={is_valid} | conf={conf:.3f}")


if __name__ == "__main__":
    main()
