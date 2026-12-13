# Разработка

## Окружение

Python 3.14, менеджер uv. Зависимости — `pyproject.toml` (`polars`, `hydra-core`,
`omegaconf`); dev-группа — `pytest`, `ruff`, `pyrefly`.

```sh
uv sync
```

## Рабочие процедуры

| Цель | Команда | Как проверить результат |
| --- | --- | --- |
| Тесты | `uv run pytest` | Все тесты зелёные |
| Линт | `uv run ruff check .` | Нет ошибок |
| Формат | `uv run ruff format .` | Нет diff |
| Типы | `uv run pyrefly check` | Нет ошибок типов |
| Сборка данных | `uv run python -m i2i_rec.pipelines.build_data` | Созданы `data/interim/interactions.parquet` и `data/interim/items.parquet` |

## Валидация и выгрузка

После сборки данных передайте класс модели через `model._target_`. Hydra собирает
настройки из [`configs/run.yaml`](../configs/run.yaml) и проверяет настройки данных
и валидации по [типизированным схемам](../src/i2i_rec/config.py). Модель наследует
[`BaseRecommender`](../src/i2i_rec/models.py); для каждой отсечки обучается отдельный клон.

```sh
uv run i2i-rec model._target_=my_module.MyScorer 'validation.days=[3,7,14]'
answers_dir=$(mktemp -d)
uv run i2i-rec model._target_=my_module.MyScorer "answers_dir=$answers_dir"
```

Первая команда переопределяет отсечки только для этого запуска (`3` означает `T=-3d`)
и печатает метрики по каждой отсечке и среднее. Значения по умолчанию заданы в
[`configs/validation.yaml`](../configs/validation.yaml). Запросы без допустимых релевантных
айтемов пропускаются; отсечки без оценённых запросов исключаются из среднего
и получают `null` в отчёте. Вторая команда
пишет `answer.csv` и `answer_extra.csv` во временную папку `$answers_dir`.
`data/processed` используется для подготовленных данных и признаков.
Хранение файлов сабмита и сведений о модели в MLflow запланировано в [T-001](../tasks/T-001.md).

### Smoke-проверка на полных данных

После сборки данных запустите проверку ниже. Она печатает метрики для всех отсечек
из конфига. Проверьте, что `n_scored` больше нуля для каждой отсечки. Модель
ранжирует по ID объявления; её метрики не измеряют качество рекомендаций.

```sh
POLARS_MAX_THREADS=4 uv run --no-sync python -u - model._target_=__main__.SmokeScorer <<'PY'
import polars as pl

from i2i_rec.models import BaseRecommender
from i2i_rec.pipelines.validate import main

class SmokeScorer(BaseRecommender):
    def fit(self, x, y=None):
        print("snapshot rows:", x.interactions.select(pl.len()).collect().item())
        return self

    def predict(self, x):
        return x.candidates["item_id"]

main()
PY
```
