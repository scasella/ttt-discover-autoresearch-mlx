# AGENTS.md

This repo is a local-first Apple Silicon port of TTT-Discover AutoResearch.

If you are a coding agent dropped into this repo, assume the main goal is to run or improve the local MLX workflow on a Mac unless the user explicitly asks for something else.

## What This Repo Is

- `train.py` is the inner local MLX training and evaluation loop.
- `prepare.py` prepares the local tokenizer and cached data.
- `run_ttt_discover.py` launches the outer search loop.
- `run_local_m4.sh` is the preferred entry point for real local runs.
- `ttt_autoresearch/` contains the runner, reward logic, config, and local guardrails.

## Default Agent Behavior

When a user asks you to "run it", "validate it", or "kick off a search":

1. Prefer the wrapper script over ad hoc commands.
2. Prefer the local MLX path over remote backends unless the user asks otherwise.
3. Keep the run serial and conservative on memory.
4. Treat `.env` as the source for provider credentials.

## Preferred Commands

### Fastest end-to-end smoke path

Use this when the goal is to verify the repo still works:

```bash
./run_local_m4.sh smoke
```

This wrapper already does:

```bash
uv sync
uv run prepare.py --num-shards 2 --download-workers 2
uv run run_ttt_discover.py --config configs/ttt_discover_autoresearch_mlx_m4_24gb_smoke.yaml
```

### Normal full local run

Use this when the user wants a real local search run:

```bash
./run_local_m4.sh
```

This wrapper already does:

```bash
uv sync
uv run prepare.py --num-shards 10 --download-workers 2
uv run run_ttt_discover.py --config configs/ttt_discover_autoresearch_mlx_m4_24gb.yaml
```

### Direct inner-loop validation

Use this when the user wants to validate the current baseline without running the outer search:

```bash
AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 \
AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 \
AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 \
AUTORESEARCH_EVAL_TOKENS=1572864 \
uv run train.py
```

### Minimal setup path

Use this when a user wants setup only:

```bash
uv sync
uv run prepare.py --num-shards 2 --download-workers 2
```

### Focused test and syntax checks

Run these after code changes:

```bash
uv run python -m py_compile \
  train.py \
  prepare.py \
  run_ttt_discover.py \
  ttt_autoresearch/__init__.py \
  ttt_autoresearch/cli.py \
  ttt_autoresearch/config.py \
  ttt_autoresearch/discover_compat.py \
  ttt_autoresearch/env.py \
  ttt_autoresearch/hyperbolic.py \
  ttt_autoresearch/hyperbolic_mirror.py \
  ttt_autoresearch/prompt_builder.py \
  ttt_autoresearch/reward.py \
  ttt_autoresearch/runner.py \
  ttt_autoresearch/runpod.py \
  tests/test_local_port.py
```

```bash
uv run python -m unittest discover -s tests -p 'test_local_port.py'
```

## Expected Environment

Assume these may be loaded from `.env`:

- `TINKER_API_KEY`
- `TINKER_PROVIDER`
- `TINKER_BASE_URL`
- `OPENAI_BASE_URL`
- `OPENAI_API_BASE`
- `AUTORESEARCH_DATA_PATH`

The wrapper also sets conservative defaults if the user has not overridden them:

- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
- `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
- `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
- `AUTORESEARCH_EVAL_TOKENS=1572864`
- `AUTORESEARCH_PREPARE_WORKERS=2`
- `AUTORESEARCH_LOCAL_OOM_MAX_RETRIES=3`
- `AUTORESEARCH_LOCAL_OOM_RETRY=1`

## Success Criteria

### Successful direct `train.py` run

Expect:

- process exits successfully
- stdout includes a final `val_bpb:` line
- `metrics.json` is written

### Successful smoke or full outer-loop run

Expect:

- process exits successfully
- a new `runs/<timestamp>/` directory exists
- `baseline.json` exists
- `baseline_tiers.json` exists for local tiered runs
- `best/metrics.json` exists
- `history.jsonl` exists

Do not assume the sampled candidate must beat baseline. A smoke run is still valid if the candidate is worse or invalid, as long as the end-to-end path completes cleanly.

## Important Invariants

If you edit the code, preserve these unless the user explicitly asks to change them:

- `train.py` must still be directly runnable
- candidate `train.py` must still compile cleanly
- preserve `forward(..., reduction=...)`
- preserve the final `val_bpb:` summary line
- preserve `metrics.json`
- keep the local path serial by default
- keep local memory use conservative for a shared machine

## Local Evaluation Model

Local candidate evaluation uses three tiers:

- `tier1_screen`
- `tier2_confirm`
- `tier3_full`

Only full-tier results can replace the saved best baseline.

Short and medium candidate screens are compared against matching short and medium baseline anchors stored in `baseline_tiers.json`.

## Files New Developers Care About

- `README.md`: onboarding and run commands
- `CONTRIBUTING.md`: validation workflow
- `docs/ARCHITECTURE.md`: how the parts fit together
- `docs/REFERENCES.md`: upstream provenance
- `PORT_NOTES.md`: engineering notes
- `PORT_STATUS.md`: detailed execution log

## Generated Files

These are normal local artifacts and should not be committed:

- `.env`
- `runs/`
- `metrics.json`
- `*.log`
- `__pycache__/`

## Practical Guidance For Agents

- If the user wants a real run and `.env` is ready, start with `./run_local_m4.sh smoke` unless they clearly asked for a larger run.
- If the user wants a larger local search run, prefer editing or supplying a config file rather than inventing a long shell command.
- If a run fails from memory pressure, first reduce evaluation posture before changing core code:
  - lower `AUTORESEARCH_MLX_EVAL_BATCH_SIZE`
  - lower `AUTORESEARCH_MLX_MEMORY_LIMIT_GB`
  - lower `AUTORESEARCH_MLX_CACHE_LIMIT_GB`
  - lower `AUTORESEARCH_EVAL_TOKENS`
- If the user asks whether the repo is runnable, prove it by actually running the smoke path or the direct trainer path and report the observed result.
