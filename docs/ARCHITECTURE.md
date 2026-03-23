# Architecture

## Overview

This project has two layers:

- the outer search loop proposes edits to `train.py`
- the inner local MLX loop evaluates those edits on Apple Silicon

The outer loop is responsible for exploration. The inner loop is responsible for producing the score that decides whether a candidate was useful.

## Outer Search Loop

`run_ttt_discover.py` launches the search flow using the `ttt_autoresearch` package.

That package handles:

- config loading
- baseline setup
- candidate workspace creation
- preflight checks
- local or remote execution routing
- reward calculation
- best-result tracking

The outer loop still works the same way conceptually: propose candidate edits, evaluate them, compute reward, and keep searching from strong states.

## Inner MLX Loop

`train.py` is the local inner loop.

It is responsible for:

- loading prepared local data
- running short-horizon model training on MLX
- running final evaluation
- printing the final `val_bpb:` line
- writing `metrics.json`

The repo keeps the candidate-edit contract intact so the outer loop can still patch and evaluate `train.py` safely.

## Tiered Local Evaluation

Local candidate evaluation uses three tiers:

1. `tier1_screen`
2. `tier2_confirm`
3. `tier3_full`

The goal is to reject weak candidates early without paying the full local evaluation cost every time.

Important details:

- short and medium candidate runs are compared against matching short and medium baseline anchors
- only a full-tier result can replace the current saved best
- local guardrails reject obviously oversized candidates before training starts
- local retry logic can step down evaluation posture when a candidate crashes in a memory-like way

## Baseline Promotion Model

The repo baseline is not every run winner.

It should only be updated when a candidate:

- wins under a comparable local evaluation setup
- looks meaningfully better than the previous baseline
- is validated again after promotion on the repo baseline itself

Historical milestone scores belong in the README table, but the promoted baseline is the current default starting point for new runs.
