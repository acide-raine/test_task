import pandas as pd

def per_class_metrics(metrics, names: dict[int, str]) -> pd.DataFrame:
    '''

    Метрики по классам.
    Собирает в таблицу precision, recall, F1, AP50 и AP50-95 для каждого класса
    и добавляет строку 'mean' со средним по классам (macro).

    :param metrics: результат model.val() из Ultralytics
           names: dict[int, str] – словарь {id класса: имя}, обычно model.names

    :return: pd.DataFrame, индекс – имя класса, колонки precision, recall, f1, ap50, ap50_95,
             последняя строка 'mean'
    '''
    box = metrics.box
    rows = []
    for i, class_id in enumerate(box.ap_class_index):
        rows.append({
            "class": names[class_id],
            "precision": box.p[i],
            "recall": box.r[i],
            "f1": box.f1[i],
            "ap50": box.ap50[i],
            "ap50_95": box.ap[i],
        })
    df = pd.DataFrame(rows).set_index("class")
    mean = df.mean()
    df = df.sort_values("recall")
    df.loc["mean"] = mean
    return df.round(4)