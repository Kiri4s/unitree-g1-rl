# Unitree G1 — RL velocity baseline

Управление скоростью двуногой G1 (29 суставов) в **mjlab / MuJoCo-Warp**, PPO из RSL-RL. Конфигурации — Hydra, эксперименты — MLflow, зависимости — uv.

Baseline: сторонняя политика [toolbot-g1-velocity](https://huggingface.co/edgarmoreau/toolbot-g1-velocity/tree/92def0762e0be189d3b97a8bc834e16c77d5b33d), Apache-2.0. Версии framework и зависимостей зафиксированы в `pyproject.toml` и `uv.lock`.

## Установка и оценка

Нужны Python 3.11, uv и NVIDIA GPU с рабочей CUDA; CPU fallback отсутствует. Команды выполняются из корня проекта. Исторические запуски на WSL2/RTX 5070 Ti Laptop описаны в [кратком отчёте](docs/baseline.md).

```bash
uv sync --locked
uv run python scripts/fetch_baseline.py
uv run python inference.py
```

Загрузчик проверяет ревизию и SHA-256 весов. Оценка: стояние, ходьба, остановка и поворот — по три эпизода длительностью 12 секунд. CSV, JSON, графики и видео сохраняются в `outputs/` и MLflow.

Короткая оценка без видео и просмотр конфигурации:

```bash
uv run python inference.py evaluator.episodes=1 evaluator.video=false env.render=false
uv run python inference.py --cfg job --resolve
```

## Обучение и resume

```bash
uv run python train.py
CHECKPOINT=$(uv run python -c 'from pathlib import Path; print(max(Path("outputs/g1_mjlab_train").glob("*/last.pt"), key=lambda p:p.stat().st_mtime))')
uv run python train.py mode=resume checkpoint="$CHECKPOINT" trainer.iterations=2
uv run python inference.py --config-name mjlab_inference checkpoint="$CHECKPOINT" evaluator.episodes=1 evaluator.video=false env.render=false
```

По умолчанию обучение — smoke: 4 среды, 3 PPO-update со случайной инициализацией. Это проверка pipeline, не обученная ходьба. `resume` продолжает собственный полный checkpoint, но не восстанавливает физическое состояние среды.

Каждый эксперимент описан одним YAML в `configs/`:

| Конфигурация | Назначение |
|---|---|
| `baseline` | Готовая политика; default для `inference.py` |
| `mjlab_smoke` | Короткое обучение; default для `train.py` |
| `mjlab_train` | Длительное обучение, только явный запуск с `--config-name mjlab_train` |
| `mjlab_inference` | Оценка собственного checkpoint |
| `legacy_sb3_train`, `legacy_sb3_g1_train`, `legacy_sb3_inference` | Legacy G1/SB3 standing pipeline; отдельный контракт и формат checkpoint, не текущий mjlab baseline |

## Логи и проверки

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
uv run python -m unittest discover -s tests -v
```

MLflow UI: http://127.0.0.1:5000. Ось `step` — суммарные переходы сред. `mean_episode_return` — средняя сумма наград за эпизод. `cached_obs_actor_latency_p50_ms/p95_ms` — получение кешированного наблюдения и actor с нормализацией, без формирования наблюдений, обновления команды, физики и рендера. GPU-тесты без CUDA пропускаются.
