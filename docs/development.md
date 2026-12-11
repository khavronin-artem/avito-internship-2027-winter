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

<!-- Команду сборки данных добавить после реализации src/i2i_rec/pipelines/build_data.py. -->
