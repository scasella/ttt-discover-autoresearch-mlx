# Contributing

This repo is set up for local Apple Silicon development first. If you are new to the project, start by proving the local path works on your machine before changing the search logic.

## Setup

```bash
uv sync
```

If you plan to run live outer-loop searches, copy `.env.example` to `.env` and fill in the values you need.

## Recommended Validation Order

### 1. Syntax and focused tests

```bash
uv run python -m py_compile train.py prepare.py run_ttt_discover.py ttt_autoresearch/*.py tests/test_local_port.py
uv run python -m unittest discover -s tests -p 'test_local_port.py'
```

### 2. Minimal local prepare path

```bash
uv run prepare.py --num-shards 2 --download-workers 2
```

### 3. Smoke path

```bash
./run_local_m4.sh smoke
```

### 4. Direct inner-loop validation

```bash
AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 \
AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 \
AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 \
AUTORESEARCH_EVAL_TOKENS=1572864 \
uv run train.py
```

### 5. Full local search

```bash
./run_local_m4.sh
```

## Command Reference

| Goal | Command |
| --- | --- |
| Install deps | `uv sync` |
| Prepare minimal cache | `uv run prepare.py --num-shards 2 --download-workers 2` |
| Run focused tests | `uv run python -m unittest discover -s tests -p 'test_local_port.py'` |
| Smoke outer loop | `./run_local_m4.sh smoke` |
| Full local run | `./run_local_m4.sh` |
| Direct trainer run | `uv run train.py` |

## Files Generated Locally

Do not commit these:

- `.env`
- `runs/`
- `metrics.json`
- `*.log`
- `__pycache__/`
- other local validation artifacts created while testing

## Notes For Changes

- Keep the `val_bpb:` summary line intact.
- Keep `metrics.json` intact.
- Keep `forward(..., reduction=...)` intact in editable candidates.
- Keep the local path serial by default unless there is a strong reason to change it.

## Before Opening A PR

- run the focused tests
- run `py_compile`
- verify the docs still match the actual commands
- if you touch the inner loop, run a real local `train.py` validation
- if you touch the outer local runner, run the smoke path
