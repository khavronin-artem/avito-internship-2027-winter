# Разработка

## Окружение

Python 3.14, менеджер uv. Зависимости и инструменты разработки перечислены
в [`pyproject.toml`](../pyproject.toml).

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

## Признак популярности

Если нужны признаки на уровне событий, после сборки канонических данных
выполните:

```sh
uv run python -m i2i_rec.pipelines.build_popularity
```

Команда создаёт `data/processed/interaction_popularity.parquet`: одна строка на
взаимодействие, ключ `(user_id, item_id, event_type, ts)`, признак `popularity_7d`
типа `Int64`. Это число `first_text_message` для айтема в `[ts − 7 суток, ts)`.
События в момент `ts` не учитываются, а при отсутствии сообщений в доступной
истории значение равно нулю. Порядок строк может отличаться от `interactions.parquet`:
соединяйте таблицы по ключу. После пересборки `interactions` пересоберите признак.

Для пар «запрос × кандидат» используйте
[`build_popularity_index` и `add_popularity`](../src/i2i_rec/popularity_features.py):
постройте индекс по канонической истории и передайте `item_id` кандидата и
`as_of_col="anchor_view_offset_us", lookback_days=7`. Операция подходит для
валидации и сабмита, в том числе когда у кандидата нет события в момент запроса.
Результат отсортирован по айтему и времени: присоединяйте его по ключу пары
«запрос × кандидат» или восстановите входной порядок перед возвратом оценок из
`predict`. T-001 использует тот же индекс, а при выдаче top-k обновляет счётчики
по мере сдвига окна. Для этого `interaction_popularity.parquet` не нужен.

## Валидация и выгрузка

После сборки данных запустите команды из корня репозитория. `model=popularity`
выбирает [базовую модель популярности](../configs/model/popularity.yaml);
`model.lookback_days` переопределяет длину её окна. Команда
`uv run i2i-rec model=covisitation` запускает валидацию
[Jaccard по общим пользователям](../configs/model/covisitation.yaml).
Для её выгрузки передайте `model=covisitation` во второй команде ниже.
Временные разделы истории модель пишет в системный
временный каталог (`TMPDIR` в Linux); для полного набора данных укажите каталог
на диске, если системный временный каталог находится в оперативной памяти.
Другой класс можно передать через `model._target_`.
Для каждой отсечки валидации обучается отдельный клон модели.

```sh
validation_id=$(uv run i2i-rec model=popularity)
answers_dir=$(mktemp -d)
submission_id=$(uv run i2i-rec model=popularity "answers_dir=$answers_dir" "validation_run_id=$validation_id")
```

Каждая команда печатает ID своего запуска MLflow. По умолчанию MLflow хранит
метрики в `mlflow.db`, артефакты — в `mlruns/`. Если задан `MLFLOW_TRACKING_URI`,
используйте то же значение при просмотре и скачивании.

```sh
uv run mlflow runs describe --run-id "$validation_id"
download_dir=$(mktemp -d)
uv run mlflow artifacts download --run-id "$submission_id" --artifact-path answer.csv --dst-path "$download_dir"
uv run mlflow artifacts download --run-id "$submission_id" --artifact-path answer_extra.csv --dst-path "$download_dir"
```

В `data.metrics` ключи `ndcg_at_10` и `recall_at_100` содержат средние по отсечкам.
Ключи с префиксом `cutoff_<смещение в микросекундах>/` содержат метрики и число
оценённых (`n_scored`) и пропущенных (`n_skipped`) запросов по отсечке. Отсечки
без оценённых запросов не участвуют в среднем; неопределённые метрики не записываются.
Отсечки заданы в [`configs/validation.yaml`](../configs/validation.yaml);
например, `validation.days=[3,7,14]` переопределяет их для одного запуска.

Выгрузка при `T=0` сохраняет оба CSV в `$answers_dir` и в одном запуске MLflow.
Там же доступны `config.yaml` с разрешённой конфигурацией и `inputs.json` с путями
и SHA-256 входных Parquet-файлов. Класс модели и Git-ревизия записаны в тегах;
`validation_run_id` можно опустить, если отдельной валидации не было.

### Имена запусков MLflow

Сравнивайте модели в одном эксперименте проекта (рекомендуемое имя — `avito-i2i`;
локально сейчас используется `Default`). Формат имени запуска:
`<модель-вариант> / <этап> / <отсечки>`.

- `popularity-7d / val / d7-14-21` — валидация за 7, 14 и 21 день до сбора.
- `covisitation-jaccard / val / d7-14-21` — тот же сплит для Jaccard.
- `covisitation-jaccard / export / T0` — выгрузка на момент сбора.

Для повторов добавляйте короткую метку изменения или первые восемь символов ID
запуска: `popularity-7d / val / d7-14-21 / b3bcd052`. Точные параметры и связь
с валидацией берите из `config.yaml` и тегов запуска.

Конвейер пока создаёт запуски с именами `validation` и `submission`.
Переименовать существующий запуск можно в UI или через API в том же хранилище:

```sh
uv run python -c 'import sys; from mlflow import MlflowClient; MlflowClient().update_run(sys.argv[1], name=sys.argv[2])' \
  "$validation_id" 'popularity-7d / val / d7-14-21'
```
