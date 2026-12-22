# Результаты обучения модели

## Датасет
- Источник: CSIC 2010
- Объём: 61 065 запросов (36 000 нормальных, 25 065 аномальных)
- Разбиение: 80/20 stratified — 48 852 train / 12 213 test

## Модель
- Классификатор: `RandomForestClassifier`, `class_weight="balanced"`
- Подбор гиперпараметров: `GridSearchCV` (27 комбинаций × 3 фолда = 81 обучение)
- Best params: `max_depth=20`, `n_estimators=300`, `min_samples_leaf=3`
- CV F1 (attack, 3-fold): **0.8868**

## Метрики на тестовой выборке

| Метрика | Значение |
|---|---|
| Accuracy | 0.9057 |
| Precision (attack) | 0.8500 |
| Recall (attack) | 0.9352 |
| F1 (attack) | 0.8906 |

Размер экспортированной ONNX-модели: **24.5 МБ**

## Топ-5 признаков по важности

| # | Признак | Важность |
|---|---|---|
| 1 | `url_entropy` | 0.182 |
| 2 | `len_url` | 0.165 |
| 3 | `url_count_letters` | 0.158 |
| 4 | `body_entropy` | 0.136 |
| 5 | `len_body` | 0.126 |
