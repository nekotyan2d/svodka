# Обучение классификатора RuBERT-base

Активная модель хранится в `ml/worker/assets/model/`. Файл `encoder.json` содержит порядок восьми меток, пороги и версию модели. В `encoder/` лежат веса и токенизатор. Отчёт и результаты отложенных тестов текущей модели находятся в `ml/training/evaluation/base-multilabel/`.

Все команды выполняются из корня репозитория. Для запуска нужны Python, NumPy, PyTorch и Transformers. Скрипты обучения используют scikit-learn из окружения или из `ml/training/.deps/`.

## Проверка модели

```powershell
python -X utf8 -m ml.worker.classifier --title "В школе изменилось расписание экзаменов"
```

`--description` передаёт описание из RSS. Пустой ответ `{}` означает, что ни одна категория не прошла порог. Для проверки нового чекпойнта используйте `--results-dir`. [Запуск воркера](../WORKER.md)

## Дообучение

Для текущего рецепта исходный обученный чекпойнт находится в `ml/training/checkpoints/base-stage1/`. Датасеты и инструкция разметки лежат в `ml/training/datasets/`.

```powershell
python -X utf8 -m ml.training.tune_base_multilabel
```

Для воспроизведения первой стадии исходные предобученные веса находятся в `ml/training/checkpoints/pretrained/`.

```powershell
python -X utf8 -m ml.training.train_base
python -X utf8 -m ml.training.tune_base_multilabel --base-dir ml/training/runs/base-stage1-next
```

По умолчанию новые прогоны сохраняются в `ml/training/runs/`. Для повторного прогона укажите свободную папку через `--output-dir`.
