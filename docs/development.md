# Разработка

## Окружение

Python 3.13, менеджер uv. Зависимости и инструменты разработки перечислены
в [`pyproject.toml`](../pyproject.toml). Для Gensim 4.4.0 есть готовое колесо
для Linux x86-64 на Python 3.13; исходный пакет не собирается на Python 3.14.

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
`model=itemknn` выбирает [косинусную близость](../configs/model/itemknn.yaml)
на той же бинарной истории. Для выгрузки передайте нужную модель во второй
команде ниже. Обе модели пишут временные разделы истории в системный
временный каталог (`TMPDIR` в Linux); для полного набора данных укажите каталог
на диске, если системный временный каталог находится в оперативной памяти.
Другой класс можно передать через `model._target_`.
Для каждой отсечки валидации обучается отдельный клон модели.
`model=als` выбирает [CPU ALS](../configs/model/als.yaml). Для локального
запуска можно переопределить `model.factors`, `model.iterations`,
`model.regularization` и `model.num_threads`.

`model=item2vec` выбирает [skip-gram](../configs/model/item2vec.yaml).
Для полного прогона используйте `scripts/cloud run model=item2vec`: модель
читает корпус с диска в несколько потоков (`model.workers`). В журнале
видны покрытие anchor эмбеддингами и время сборки корпуса, обучения и выдачи.
При локальном запуске укажите дисковый каталог через `TMPDIR`. Выгрузка
использует те же аргументы, что пример ниже.

`model=personalized` выбирает [персонализированный Jaccard](../configs/model/personalized.yaml).
`model.workers=1` включает последовательный расчёт, а `model.history_weight=0`
оставляет только оценку anchor. Полная выгрузка на ВМ:
`scripts/cloud run model=personalized answers_dir=/srv/i2i/answers/personalized include_extra=true`.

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
```

В `data.metrics` ключи `ndcg_at_10` и `recall_at_100` содержат средние по отсечкам.
Ключи с префиксом `cutoff_<смещение в микросекундах>/` содержат метрики и число
оценённых (`n_scored`) и пропущенных (`n_skipped`) запросов по отсечке. Отсечки
без оценённых запросов не участвуют в среднем; неопределённые метрики не записываются.
Отсечки заданы в [`configs/validation.yaml`](../configs/validation.yaml);
например, `validation.days=[3,7,14]` переопределяет их для одного запуска.

Выгрузка при `T=0` по умолчанию обрабатывает только `requests.parquet` и сохраняет
`answer.csv` в `$answers_dir` и в MLflow. Для полной выгрузки под задачу на платформе
добавьте `include_extra=true`: в том же запуске появится `answer_extra.csv`.
В MLflow также доступны `config.yaml` с разрешённой конфигурацией и `inputs.json`
с путями и SHA-256 использованных Parquet-файлов. Класс модели и Git-ревизия
записаны в тегах; `validation_run_id` можно опустить, если отдельной валидации не было.

### Имена запусков MLflow

Сравнивайте модели в одном эксперименте MLflow (`Default` по умолчанию).
CLI автоматически присваивает имя в формате
`<модель-вариант> / <этап> / <отсечки>`.

- `popularity-7d / val / d7-14-21` — валидация за 7, 14 и 21 день до сбора.
- `covisitation-jaccard / val / d7-14-21` — тот же сплит для Jaccard.
- `covisitation-jaccard / export / T0` — выгрузка на момент сбора.
- `itemknn-cosine / val / d7-14-21` — валидация ItemKNN.

Для повторов `run_label=retry` добавляет `/ retry` к имени.

## Запуск в Yandex Cloud

Нужны настроенный профиль `yc`, `jq`, `rsync`, SSH и `sqlite3` (для импорта).
Скопируйте `infra/yandex/vm.env.example` в `infra/yandex/.env`, укажите каталог,
подсеть и группу безопасности с доступом по SSH с вашего IP. Для создания ВМ
нужны приватный SSH-ключ по пути `SSH_KEY` и открытый ключ `SSH_KEY.pub`.
Если ключ защищён паролем, добавьте его в `ssh-agent`.

```sh
scripts/cloud up
scripts/cloud sync-data
scripts/cloud import-mlflow  # Необязательно, один раз до первого облачного прогона
scripts/cloud run model=popularity 'validation.days=[7]'
scripts/cloud logs run.XXXXXXXX  # Подставьте ID задания из предыдущей команды
scripts/cloud ui                 # http://127.0.0.1:5000; Ctrl+C закрывает туннель
scripts/cloud pull-mlflow        # Забрать завершённые запуски и артефакты на ноутбук
scripts/cloud down
```

`up` создаёт либо включает ВМ. `sync-data` передаёт канонические Parquet и
имеющиеся `requests*.parquet` через `rsync` по SSH. Общий прогресс передачи
появляется после проверки контрольных сумм; повторять загрузку нужно при изменении
входов. `run` выполняет закоммиченный `HEAD`, переданный с ноутбука, и те же
аргументы Hydra, что локальный CLI. Отключение от SSH не останавливает задание.
Журнал содержит ошибки, MLflow run ID успешного прогона и замер пиковой RAM.
Для выгрузки передайте, например, `answers_dir=/srv/i2i/answers`. После её
завершения `pull-mlflow` скачает созданные CSV вместе с остальными артефактами
и выведет локальные пути к ним. Между прогонами
`down` останавливает ВМ, сохраняя диск.

Импортируйте `mlflow.db` и `mlruns/` после завершения локальных прогонов. Команда
переносит снимок базы и обновляет в нём пути к артефактам из `mlruns/` этого
checkout, не меняя локальные файлы и не перезаписывая существующую облачную базу.
`pull-mlflow` переносит запуски со статусами `FINISHED`, `FAILED` и `KILLED`
в локальный эксперимент `Yandex Cloud`, сохраняя ID, метрики, параметры и теги.
Повторный вызов не дублирует запуски и не заменяет уже скачанные файлы. Обе базы
должны иметь одинаковую версию схемы MLflow.
Перенос проверяется командой `bash tests/cloud-import.sh` без создания ВМ.

### Отбор кандидатов и расчёт признаков

После подготовки ВМ и данных проверьте [отбор кандидатов (retrieval)
и расчёт признаков (feature generation)](../tasks/done/T-014.md) на одной
исторической отсечке:

```sh
scripts/cloud run model=personalized ranking_dir=data/processed/ranking \
  'validation.days=[7]'
```

Те же аргументы можно передать локально в `uv run i2i-rec`. Чтобы вместо
размеченных исторических признаков собрать признаки для инференса на T=0
(`main.parquet` и `extra.parquet`), укажите
`ranking_submission=true include_extra=true`. Путь к готовому каталогу
появится в журнале. Для завершённого облачного запуска скачайте все его Parquet
и `metadata.json` в `data/processed/ranking/` до выключения ВМ:

```sh
scripts/cloud pull-datasets MLFLOW_RUN_ID
```

Используйте ID запуска MLflow из журнала, а не `run.XXXXXXXX`. Команда
работает и для прежних запусков T-014; она не пересчитывает признаки и не
заменяет уже скачанные датасеты. Метрики и историю запуска, как и раньше,
забирает `scripts/cloud pull-mlflow`.

`ndcg_at_10` оценивает исходный порядок кандидатов до переранжирования. Метрики
`candidate_recall_at_<k>` и `oracle_ndcg_at_10_from_<k>` считают полноту и
NDCG@10 при идеальном порядке первых `k` кандидатов. Они учитывают все
релевантные айтемы запроса, включая пропущенные. Метрики `id_backfill_*`
показывают результат того же T-006 с добором по ID при бюджете записанного
датасета. Время и пик RSS процесса смотрите в журнале задания.

Затем рассчитайте признаки для инференса только по основным запросам T=0
с тем же лимитом кандидатов:

```sh
scripts/cloud run model=personalized ranking_dir=data/processed/ranking \
  ranking_submission=true include_extra=false
```

### Локальное обучение реранкера

Для финального обучения [GBDT-реранкера (T-012)](../tasks/done/T-012.md)
используйте готовые исторические Parquet за `−14d` и `−7d` и признаки `main`
для T=0. Запускать ВМ для обучения и экспорта не нужно:

```sh
uv run --locked --extra ranking python -m i2i_rec.pipelines.train_lambdarank \
  /path/to/d14/historical.parquet /path/to/t0/main.parquet \
  data/raw/requests.parquet data/processed/ranking/t012-export \
  --additional-train /path/to/d7/historical.parquet --threads 2
```

LightGBM LambdaRank обучается на группах `request_id` с обоими классами. Он
использует ранг отбора и все признаки T-014, включая ALS и Item2Vec, и сохраняет
модель `lambdarank.txt`. После переранжирования кандидатов из `main.parquet`
сохраняется `answer.csv`.

Для проверки на `−7d` вместо `--additional-train` передайте
`--validation /path/to/d7/historical.parquet` и
`--relevance /path/to/d7/historical_relevance.parquet`. Помимо экспорта, команда
запишет в `holdout.json` NDCG@10 для обоих порядков кандидатов с учётом
релевантных айтемов, которые не попали в список.
