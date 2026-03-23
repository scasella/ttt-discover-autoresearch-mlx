# TTT-Discover AutoResearch for Apple Silicon

## What This Is

[Karpathy's `autoresearch`](https://github.com/karpathy/autoresearch) is the root idea behind this project family. The core idea is simple and powerful: start from a working `train.py`, search over edits to that training script, run the edited versions, and keep the changes that improve the final result.

That idea is compelling because it turns model improvement into a search problem over real code instead of a one-shot hand-tuning exercise.

This repo is my local-first Apple Silicon version of that idea for the RL-driven branch of the project family. It is built so someone on a Mac can actually run the workflow, inspect it, and iterate on it without needing CUDA hardware just to validate the loop.

## Where It Comes From

If you are seeing all of these repos for the first time, the relationship is:

- [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch)
  - the original "search over training code" idea
- [`Aum08Desai/test-time-rl-discover-autoresearch`](https://github.com/Aum08Desai/test-time-rl-discover-autoresearch)
  - extends that idea with RL and GRPO so a model can learn to make better edits to `train.py`
  - uses Hyperbolic and Tinker in the outer workflow
- [`trevin-creator/autoresearch-mlx`](https://github.com/trevin-creator/autoresearch-mlx)
  - makes the original autoresearch-style inner loop runnable on a Mac with MLX instead of rented CUDA GPUs
- this repo
  - combines those two lines of work into a local-first Apple Silicon workflow for the RL-driven version

So this repo is not just "the RL repo on a Mac" and not just "an MLX port." It is the version that makes the RL-search workflow locally usable on Apple Silicon.

## Why I Built It

I found the original autoresearch idea compelling because it gives you a concrete way to search for better training code instead of guessing.

Then [`Aum08Desai/test-time-rl-discover-autoresearch`](https://github.com/Aum08Desai/test-time-rl-discover-autoresearch) made that idea more ambitious: instead of just sampling edits, it uses RL and GRPO to train a model to make better edits to `train.py`.

And [`trevin-creator/autoresearch-mlx`](https://github.com/trevin-creator/autoresearch-mlx) made the local story much more realistic for Mac users by showing that the inner loop did not have to depend on rented GPUs.

But there still was not a clean, local-first version of the RL-driven workflow that an unfamiliar developer could clone, understand, and run on Apple Silicon.

That is the gap this repo is trying to fill:

- local MLX inner-loop training and evaluation
- a conservative one-at-a-time local execution path
- tiered candidate screening so weak edits do not always pay the full local cost
- safer defaults for a shared Apple Silicon machine
- wrapper scripts, docs, tests, and run conventions aimed at unfamiliar developers

## Who This Is For

- Developers using Apple Silicon Macs who want a working local path first
- People trying to understand how the outer search loop and inner training loop fit together
- Contributors who want a repo that is easy to clone, smoke-test, and extend

Remote backends still exist in the codebase, but the docs and defaults in this repo are intentionally centered on the local MLX path.

## What This Repo Does

- `train.py` runs the inner model training and final evaluation locally on MLX
- `prepare.py` prepares the tokenizer and local data cache
- `run_ttt_discover.py` runs the outer search loop
- `run_local_m4.sh` is the recommended local wrapper for a shared-memory MacBook

In practice:
- the outer loop proposes edits to `train.py`
- the local runner screens those edits through short, medium, and full evaluations
- only the promising candidates pay the full local evaluation cost

## Quick Start

### Prerequisites

- Apple Silicon Mac
- Python `3.11` to `3.13`
- [`uv`](https://github.com/astral-sh/uv)
- A Tinker-compatible API key in `.env` or your shell if you want to run the full outer search loop

### Fastest Local Validation

This is the shortest useful way to run the local RL-enabled Apple Silicon workflow from a fresh checkout:

```bash
uv sync
uv run prepare.py --num-shards 2 --download-workers 2
./run_local_m4.sh smoke
```

The smoke path is the quickest end-to-end proof that:
- setup works
- the local runner works
- the outer loop can launch and evaluate a candidate

## Normal Local Run

For a regular local search run:

```bash
uv sync
uv run prepare.py --num-shards 10 --download-workers 2
./run_local_m4.sh
```

The wrapper keeps the machine on a conservative memory posture and runs one local evaluation at a time.

If you want to call the entrypoints directly:

```bash
uv run train.py
uv run run_ttt_discover.py --config configs/ttt_discover_autoresearch_mlx_m4_24gb.yaml
```

## Local Defaults

The default wrapper uses these safe starting settings for a shared 24 GB MacBook:

- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
- `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
- `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
- `AUTORESEARCH_EVAL_TOKENS=1572864`
- `AUTORESEARCH_PREPARE_WORKERS=2`

You can override them in your shell before running.

Useful examples:

```bash
export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=10
export AUTORESEARCH_MLX_CACHE_LIMIT_GB=0.5
export AUTORESEARCH_MLX_EVAL_BATCH_SIZE=32
export AUTORESEARCH_PREPARE_WORKERS=1
export AUTORESEARCH_TIME_BUDGET_SEC=120
```

## Tiered Local Evaluation

Local candidate evaluation uses a three-stage ladder so bad ideas get rejected early:

- `tier1_screen`: `60s` train budget, `262144` eval tokens
- `tier2_confirm`: `180s` train budget, `786432` eval tokens
- `tier3_full`: `300s` train budget, `1572864` eval tokens

Short and medium screens are compared against matching short and medium baseline anchors, not against the full 5-minute baseline. Only a full-tier result can replace the saved best baseline.

## Current Baseline

The current default baseline comes from the best result found so far in this repo's comparable local RL workflow history:

- best historical result: `1.523455`
- source run: `25`-step tiered local search
- model direction: smaller, faster local baseline with a longer warmup and cosine decay

The exact repo baseline is validated separately after promotion because local reruns can wobble. Treat the historical milestone and a fresh rerun as different facts.

## Fresh Validation After Promotion

After promoting that winner into the repo baseline, fresh local checks on this cleaned-up repo produced:

- direct `uv run train.py`: `1.551023`, `peak_vram_mb: 6842.4`
- smoke-run baseline inside `./run_local_m4.sh smoke`: `1.510069`

Those are validation reruns of the promoted baseline, not extra rows in the historical-best table below.

## Comparable Historical Bests

These rows show the historical progress of this repo's comparable local RL workflow. They only include comparable local MLX results that set a new overall best at the time. They do not include smoke runs, no-improvement runs, or intermediate wins that did not become a new historical best.

| Run | Protocol | Starting Baseline | Best Result | Delta | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Guarded live v2 | Local guarded search, real 2-sample group | `1.873042` | `1.683656` | `-0.189386` | First guarded local win |
| Anchored validation v2 | Local search with tighter anchored guardrails | `1.735471` | `1.554106` | `-0.181365` | Smaller-batch milestone |
| Tiered 25-step live run | Tiered local search, `25` rounds, `1x2` sampling | `1.609460` | `1.523455` | `-0.086005` | Current baseline source |

## Artifacts

After `uv run train.py`:

- `metrics.json`
- stdout with the final `val_bpb:` line

After `uv run run_ttt_discover.py --config ...`:

- `runs/<timestamp>/baseline.json`
- `runs/<timestamp>/baseline_tiers.json`
- `runs/<timestamp>/best/metrics.json`
- `runs/<timestamp>/history.jsonl`
- `runs/<timestamp>/resolved_config.json`
- candidate workspaces under `runs/<timestamp>/candidates/`

## Repo Layout

```text
configs/             Local config presets
docs/                Architecture and provenance docs
tests/               Focused local regression tests
ttt_autoresearch/    Outer-loop runner, reward logic, config, and guards
prepare.py           Local setup and cache preparation
train.py             Inner MLX training and evaluation loop
run_ttt_discover.py  Outer search entrypoint
run_local_m4.sh      Recommended local wrapper
```

## Troubleshooting

### Memory pressure

If the machine feels tight or Metal runs out of memory:

- lower `AUTORESEARCH_MLX_EVAL_BATCH_SIZE`
- lower `AUTORESEARCH_MLX_MEMORY_LIMIT_GB`
- lower `AUTORESEARCH_MLX_CACHE_LIMIT_GB`
- lower `AUTORESEARCH_EVAL_TOKENS`

The local runner already retries some memory-style failures with smaller settings, but it is still better to start conservatively on a shared machine.

### Existing older cache

If you already have an older cache from a Torch-based run, `prepare.py` can repair it by regenerating `token_bytes.npy` from `tokenizer.pkl`.

### Provider setup

For live outer-loop runs, put your provider settings in `.env`. Start from [.env.example](./.env.example). The smoke and full wrapper paths expect those variables to be available in your shell.

## Advanced Backends

The codebase still contains non-local execution paths, including remote backends. They are intentionally not the main onboarding story for this repo. Start with the local MLX flow first, then move into advanced backends only if you actually need them.

## More Docs

- [Contributing](./CONTRIBUTING.md)
- [Architecture](./docs/ARCHITECTURE.md)
- [References](./docs/REFERENCES.md)
- [Port Notes](./PORT_NOTES.md)
- [Port Status](./PORT_STATUS.md)
