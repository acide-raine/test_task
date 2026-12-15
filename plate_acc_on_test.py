
from ultralytics import YOLO

from src.config import FINAL_MODEL, TEST_DATA, CONF_THR

from src.evaluation import evaluate, load_test_gt
from src.infer import predict_boxes

def main() -> None:
    model = YOLO(FINAL_MODEL)
    preds = predict_boxes(
        model,
        TEST_DATA
    )

    gt = load_test_gt(
        TEST_DATA
    )

    metrics = evaluate(
        preds=preds,
        gt=gt,
        conf_thr=CONF_THR
    )

    print(metrics)

if __name__ == '__main__':
    main()