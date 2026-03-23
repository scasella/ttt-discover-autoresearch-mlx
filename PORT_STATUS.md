# PORT STATUS

## Current status

- Complete: tiered local candidate evaluation is implemented and validated. Local runs now screen candidates through `tier1_screen -> tier2_confirm -> tier3_full` without changing the outer TTT-Discover loop.

## Key decisions

- Treat the root repo as the active port target.
- Keep the outer TTT-Discover orchestration intact.
- Keep the local path serial by default with conservative MLX memory settings.
- Validate all end-to-end behavior through `uv run`, not the ambient Python environment.
- Keep tiering inside the existing candidate-evaluation path so the outer search contract still sees one reward and one result per candidate.

## Commands run

- `pwd`
- `rg --files`
- `git status --short`
- `sed -n '1,220p' train.py`
- `sed -n '1,220p' prepare.py`
- `sed -n '1,260p' ttt_autoresearch/config.py`
- `sed -n '1,280p' ttt_autoresearch/runner.py`
- `sed -n '220,520p' train.py`
- `sed -n '220,520p' prepare.py`
- `sed -n '280,620p' ttt_autoresearch/runner.py`
- `sed -n '1,260p' README.md`
- `sed -n '1,260p' run_local_m4.sh`
- `sed -n '1,260p' configs/ttt_discover_autoresearch_mlx_m4_24gb.yaml`
- `sed -n '1,260p' run_ttt_discover.py`
- `sed -n '1,260p' pyproject.toml`
- `sed -n '1,280p' ttt_autoresearch/cli.py`
- `sed -n '1,260p' program.md`
- `sed -n '1,220p' PORT_NOTES.md`
- `rg -n "cuda|CUDA|torch|device=|runpod|hyperbolic|max_concurrent_evaluations|val_bpb|metrics.json|forward\\(|reduction=" -S .`
- `diff -u Aum08Desai:test-time-rl-discover-autoresearch/train.py train.py | sed -n '1,260p'`
- `diff -u trevin-creator:autoresearch-mlx/train.py train.py | sed -n '1,260p'`
- `diff -u Aum08Desai:test-time-rl-discover-autoresearch/prepare.py prepare.py | sed -n '1,260p'`
- `sed -n '1,260p' ttt_autoresearch/reward.py`
- `sed -n '1,220p' configs/ttt_discover_autoresearch.yaml`
- `python3 -m py_compile train.py prepare.py ttt_autoresearch/config.py ttt_autoresearch/runner.py ttt_autoresearch/cli.py ttt_autoresearch/reward.py run_ttt_discover.py`
- `sed -n '520,760p' train.py`
- `sed -n '1,240p' ttt_autoresearch/__init__.py`
- `sed -n '1,260p' ttt_autoresearch/env.py`
- `python3 - <<'PY' ... import checks ... PY`
- `sed -n '1,260p' trevin-creator:autoresearch-mlx/README.md`
- `python3 - <<'PY' ... isolated config load ... PY`
- `sed -n '260,520p' ttt_autoresearch/config.py`
- `diff -u Aum08Desai:test-time-rl-discover-autoresearch/README.md README.md | sed -n '1,260p'`
- `python3 -V && uv --version`
- `ls -la ~/.cache/autoresearch || true`
- `find ~/.cache/autoresearch -maxdepth 2 -type f | sed -n '1,120p'`
- `sed -n '1,320p' ttt_autoresearch/prompt_builder.py`
- `python3 -m py_compile prepare.py ttt_autoresearch/__init__.py tests/test_local_port.py tests/fixtures/fake_train.py`
- `python3 - <<'PY' ... isolated config load for mlx preset ... PY`
- `uv sync`
- `uv run python - <<'PY' ... dependency import check ... PY`
- `uv run python - <<'PY' ... normal config load check ... PY`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `uv run prepare.py --num-shards 2 --download-workers 2`
- `ls -la ~/.cache/autoresearch/tokenizer`
- `file ~/.cache/autoresearch/tokenizer/token_bytes.npy ~/.cache/autoresearch/tokenizer/tokenizer.pkl`
- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864 uv run train.py > smoke_train.log 2>&1`
- `grep -E '^val_bpb:|^training_seconds:|^total_seconds:|^peak_vram_mb:|^final_eval_batch:' smoke_train.log`
- `cat metrics.json`
- `python3 - <<'PY' ... env var presence check ... PY`
- `rg -n "TINKER_API_KEY|OPENAI_API_KEY|api_key|base_url|provider" -S .venv/lib/python3.13/site-packages/tinker .venv/lib/python3.13/site-packages/ttt_discover`
- `sed -n '1,260p' .venv/lib/python3.13/site-packages/tinker/_client.py`
- `python3 - <<'PY' ... OPENAI_API_KEY startswith tml- check ... PY`
- `uv run python -m py_compile train.py prepare.py ttt_autoresearch/__init__.py ttt_autoresearch/config.py ttt_autoresearch/runner.py ttt_autoresearch/cli.py ttt_autoresearch/reward.py ttt_autoresearch/env.py ttt_autoresearch/discover_compat.py run_ttt_discover.py tests/test_local_port.py tests/fixtures/fake_train.py`
- `set -a; source .env; set +a; python3 - <<'PY' ... TINKER_API_KEY visibility check ... PY`
- `cat > /tmp/ttt_ar_real_validate/config.yaml <<'YAML' ... one-step real local validation config ... YAML`
- `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_real_validate/config.yaml > /tmp/ttt_ar_real_validate/controller.log 2>&1`
- `python3 - <<'PY' ... raise phase1_max_tokens from 4000 to 12000 in /tmp/ttt_ar_real_validate/config.yaml ... PY`
- `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_real_validate/config.yaml > /tmp/ttt_ar_real_validate/controller.log 2>&1`
- `tail -n 80 /tmp/ttt_ar_real_validate/controller.log`
- `cat /tmp/ttt_ar_real_validate/run/baseline.json`
- `cat /tmp/ttt_ar_real_validate/run/candidates/0000_candidate_96ca4fba/metrics.json`
- `cat /tmp/ttt_ar_real_validate/run/best/metrics.json`
- `tail -n 20 /tmp/ttt_ar_real_validate/run/candidates/0000_candidate_96ca4fba/stdout.log`
- `bash -n run_local_m4.sh`
- `uv run python - <<'PY' ... load configs/ttt_discover_autoresearch_mlx_m4_24gb.yaml and print execution_backend/max_concurrent_evaluations/max_steps ... PY`
- `sed -n '1,260p' run_local_m4.sh`
- `sed -n '1,320p' ttt_autoresearch/runner.py`
- `sed -n '1,260p' tests/test_local_port.py`
- `uv run python -m py_compile ttt_autoresearch/runner.py tests/test_local_port.py tests/fixtures/fake_train_retry.py`
- `uv run python - <<'PY' ... load smoke/full local configs ... PY`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `set -a; source .env; set +a; ./run_local_m4.sh smoke > wrapper_smoke.log 2>&1`
- `tail -n 120 runs/20260321_083806/discover_log/logs.log`
- `cat runs/20260321_083806/candidates/0000_candidate_12d89e12/local_retry_manifest.json`
- `tail -n 40 runs/20260321_083806/candidates/0000_candidate_12d89e12/stderr.log`
- `kill 81718 81722 81723 2>/dev/null || true`
- `uv run python -m py_compile ttt_autoresearch/runner.py tests/test_local_port.py tests/fixtures/fake_train_retry.py`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `set -a; source .env; set +a; ./run_local_m4.sh smoke > wrapper_smoke.log 2>&1`
- `cat runs/20260321_084655/baseline.json`
- `cat runs/20260321_084655/history.jsonl`
- `cat runs/20260321_084655/candidates/0000_candidate_5e60ec64/metrics.json`
- `tail -n 30 runs/20260321_084655/candidates/0000_candidate_5e60ec64/stdout.log`
- `cat runs/20260321_084655/best/metrics.json`
- `cat > /tmp/ttt_ar_multistep_validate_config.yaml <<'YAML' ... cautious 3-step 1x2 local validation config ... YAML`
- `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_multistep_validate_config.yaml > /tmp/ttt_ar_multistep_validate_controller.log 2>&1`
- `cat /tmp/ttt_ar_multistep_validate_run/baseline.json`
- `tail -n 80 /tmp/ttt_ar_multistep_validate_run/discover_log/logs.log`
- `find /tmp/ttt_ar_multistep_validate_run/candidates -maxdepth 2 -type f | sort`
- `cat /tmp/ttt_ar_multistep_validate_run/history.jsonl`
- `cat /tmp/ttt_ar_multistep_validate_run/best/metrics.json`
- `tail -n 120 /tmp/ttt_ar_multistep_validate_controller.log`

## Failures encountered

- Loading `configs/ttt_discover_autoresearch_mlx_m4_24gb.yaml` failed because it still contains stale config keys such as `runpod_gpu_count`.
- Importing `ttt_autoresearch.config` through normal package import in the ambient environment failed early because `ttt_autoresearch.__init__` eagerly imports modules that require `tinker`.
- The shared cache currently contains `token_bytes.pt` but not `token_bytes.npy`, so the MLX prepare/runtime path needs to refresh that artifact.
- The ambient Python environment does not yet have all runtime dependencies (`rustbpe`, `ttt_discover`, `tinker`), so true validation must go through `uv`.
- The first `uv sync` failed because `pyproject.toml` claimed Python 3.10 support while the pinned `ttt-discover` dependency tree requires Python 3.11+.
- The first real MLX smoke run failed with `ValueError: [scaled_dot_product_attention] Mask type must promote to output type bfloat16.`
- The first real outer-loop validation attempt failed after the baseline completed because the temporary one-step config used `phase1_max_tokens: 4000` while the actual prompt length was 7996.
- The first `./run_local_m4.sh smoke` validation exposed a local-runner bug: copied workspaces could inherit a stale repo-root `metrics.json`, which let a crashed candidate appear to have a valid `val_bpb`.

## Fixes attempted

- Replaced the stale Mac-local YAML preset with a schema-valid local-only config.
- Updated `run_local_m4.sh` to forward `AUTORESEARCH_PREPARE_WORKERS` and keep conservative defaults.
- Updated `prepare.py` so an existing `tokenizer.pkl` can regenerate `token_bytes.npy` without retraining, including recovery from legacy `token_bytes.pt`.
- Reworked `ttt_autoresearch/__init__.py` to lazy-load runtime-heavy exports.
- Added focused local regression coverage in `tests/test_local_port.py` and `tests/fixtures/fake_train.py`.
- Verified the first patch set with `python3 -m py_compile`.
- Tightened `pyproject.toml` to `requires-python = ">=3.11,<3.14"` so `uv sync` resolves cleanly.
- Fixed the MLX attention-mask dtype path in `train.py` so cached masks are created in the active tensor dtype.
- Updated `README.md` and `PORT_NOTES.md` with the working local settings and artifact expectations.
- Confirmed `.env` loading exposes a valid `TINKER_API_KEY` to this session.
- Raised the temporary real-validation config from `phase1_max_tokens: 4000` to `phase1_max_tokens: 12000` and reran the one-step local search successfully.
- Added `configs/ttt_discover_autoresearch_mlx_m4_24gb_smoke.yaml` as the repo-owned one-step live validation preset.
- Extended `run_local_m4.sh` with a `smoke` mode plus default local OOM retry env vars.
- Added local subprocess retry/backoff in `ttt_autoresearch/runner.py` for memory-style crashes, with per-attempt logs and `local_retry_manifest.json`.
- Updated workspace copying and startup cleanup so fresh candidate workspaces no longer inherit stale `metrics.json` or old `*.log` files from the repo root.
- Added focused regression coverage for the smoke preset, retry path, and stale-metrics crash case.

## Next step

- None. Final live settings used for the completed 3-step run:
  - `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
  - `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
  - `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
  - `AUTORESEARCH_EVAL_TOKENS=1572864`
  - `AUTORESEARCH_PREPARE_WORKERS=2`
  - `max_concurrent_evaluations=1`

## Active multistep run

- Config path: `/tmp/ttt_ar_multistep_validate_config.yaml`
- Controller log: `/tmp/ttt_ar_multistep_validate_controller.log`
- Run dir: `/tmp/ttt_ar_multistep_validate_run`
- Baseline result:
  - `status: success`
  - `val_bpb: 1.825478`
- Final outcome:
  - controller exited with code `0`
  - discover log ended with `Training completed successfully`
  - `history.jsonl` contains `6` accepted candidate evaluations
  - the best result remained the baseline at `1.825478`
  - best candidate value observed was `1.884092`
  - no candidate improved on baseline during this short run

## Final validation result

- `uv run prepare.py --num-shards 2 --download-workers 2` reused existing shards and regenerated `token_bytes.npy`.
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'` passed first with `Ran 5 tests`, then again after the stale-metrics fix with `Ran 6 tests`; both runs were `OK`.
- `uv run train.py` completed locally on MLX with:
  - `val_bpb: 1.794625`
  - `training_seconds: 300.1`
  - `total_seconds: 311.6`
  - `peak_vram_mb: 8600.2`
  - `final_eval_batch: 64`
- `metrics.json` was produced with the expected summary metrics.
- `bash -n run_local_m4.sh` passed.
- `uv run python - <<'PY' ... load configs/ttt_discover_autoresearch_mlx_m4_24gb.yaml ... PY` confirmed:
  - `execution_backend: local`
  - `max_concurrent_evaluations: 1`
  - `max_steps: 6`
- A real one-step outer-loop run using the Tinker-backed provider and local execution backend completed successfully via `/tmp/ttt_ar_real_validate/config.yaml`.
  - Baseline summary: `/tmp/ttt_ar_real_validate/run/baseline.json`
    - `status: success`
    - `val_bpb: 1.788943`
  - Candidate summary: `/tmp/ttt_ar_real_validate/run/history.jsonl`
    - `status: success`
    - `val_bpb: 1.637372`
    - `accepted: true`
    - `improved_global_best: true`
  - Best-result artifact: `/tmp/ttt_ar_real_validate/run/best/metrics.json`
    - `status: success`
    - `val_bpb: 1.637372`
  - Candidate stdout preserved the expected final line:
    - `val_bpb:          1.637372`
  - Controller log ended with `Training completed successfully`.
- The first repo-owned wrapper smoke run (`runs/20260321_083806`) surfaced the stale-metrics bug:
  - baseline succeeded with `val_bpb: 1.893724`
  - the sampled candidate crashed with `NameError: name 'SCALAR_LR' is not defined`
  - before the cleanup fix, the copied workspace still had an inherited `metrics.json`, which incorrectly masked the failure
- After the cleanup fix, `./run_local_m4.sh smoke` completed end to end with exit code `0` in `runs/20260321_084655`:
  - baseline summary: `runs/20260321_084655/baseline.json`
    - `status: success`
    - `val_bpb: 1.904729`
  - candidate summary: `runs/20260321_084655/history.jsonl`
    - `status: success`
    - `val_bpb: 2.794295`
    - `accepted: true`
    - `improved_global_best: false`
  - candidate stdout preserved the expected final line:
    - `val_bpb:          2.794295`
  - best-result artifact remained the baseline at `1.904729`
  - wrapper command exited with code `0`

## Remaining risk / unverified

- The real provider-backed proof was limited to a single conservative step and a single candidate sample. It demonstrates that the local backend works with the live outer loop, but it is not a long-run stability test.
- The temporary real-validation config lives outside the repo at `/tmp/ttt_ar_real_validate/config.yaml`; it was used only to keep the paid proof small and controlled.
- Search-generated candidate patches can still choose architectures that are much heavier than the baseline while remaining technically runnable; the new retry path protects crash cases, but it does not stop a successful candidate from being memory-hungry.

## Tiered evaluation update

### Commands run

- `sed -n '1,220p' /Users/scasella/.codex/skills/vibe-rl/SKILL.md`
- `git status --short`
- `sed -n '1,260p' ttt_autoresearch/runner.py`
- `sed -n '1,480p' ttt_autoresearch/reward.py`
- `sed -n '1,520p' tests/test_local_port.py`
- `sed -n '520,860p' tests/test_local_port.py`
- `sed -n '1,320p' ttt_autoresearch/config.py`
- `sed -n '260,980p' ttt_autoresearch/runner.py`
- `sed -n '1,220p' ttt_autoresearch/cli.py`
- `sed -n '1,220p' PORT_STATUS.md`
- `sed -n '620,980p' ttt_autoresearch/runner.py`
- `sed -n '1,220p' ttt_autoresearch/prompt_builder.py`
- `sed -n '1,420p' ttt_autoresearch/env.py`
- `sed -n '1,700p' train.py`
- `sed -n '1,220p' README.md`
- `sed -n '1,220p' PORT_NOTES.md`
- `uv run python -m py_compile train.py ttt_autoresearch/config.py ttt_autoresearch/runner.py ttt_autoresearch/reward.py ttt_autoresearch/env.py ttt_autoresearch/cli.py tests/test_local_port.py tests/fixtures/fake_train_tiered.py`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `AUTORESEARCH_TIME_BUDGET_SEC=15 AUTORESEARCH_EVAL_TOKENS=262144 AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 uv run train.py > /tmp/tier_time_budget_smoke.log 2>&1`
- `grep -E '^Time budget:|^val_bpb:|^training_seconds:|^total_seconds:|^peak_vram_mb:|^final_eval_batch:' /tmp/tier_time_budget_smoke.log`
- `uv run python - <<'PY' ... deterministic tiered runner validation ... PY`

### Failures encountered

- The first tiered reward-history test accidentally used the library default `max_concurrent_evaluations=8`, which tripped the existing local GPU-device requirement in `AutoResearchRewardEvaluator.configure`.

### Fixes attempted

- Added `EvaluationTierConfig` and local-default `evaluation_tiers` to the config layer.
- Added `AUTORESEARCH_TIME_BUDGET_SEC` to `train.py` so the runner can scale wall-clock budget per tier without changing the trainer contract.
- Added cached baseline-tier anchors in `baseline_tiers.json`.
- Added tiered candidate execution in `AutoResearchRunner`, including per-tier artifact snapshots under `tiers/<tier-name>/` and compatible root `metrics.json` output.
- Updated reward/history handling so screened candidates still get one scalar reward, but only full-tier results can become the new best script.
- Updated the environment so screened candidates do not become the next search state.
- Added focused tests for config defaults, tier-cache reuse, tier-1 screening, tier-2 screening, full-tier completion, reward-history recording, and CLI compatibility.
- Fixed the tiered reward-history test helper to use `max_concurrent_evaluations=1`.

### Final validation result

- `uv run python -m unittest discover -s tests -p 'test_local_port.py'` passed with `Ran 20 tests` and `OK`.
- The short real trainer smoke with `AUTORESEARCH_TIME_BUDGET_SEC=15` completed successfully:
  - `Time budget: 15s`
  - `val_bpb: 2.482126`
  - `training_seconds: 15.1`
  - `total_seconds: 17.0`
  - `peak_vram_mb: 6933.8`
  - `final_eval_batch: 64`
- The deterministic tier validation completed successfully and showed the intended ladder behavior:
  - baseline tier anchors: `tier1_screen=1.0`, `tier2_confirm=0.9`
  - screened candidate: `status=screened_out`, `completed_tier=tier1_screen`, `elapsed_sec=0.09`
  - winning candidate: `status=success`, `completed_tier=tier3_full`, `val_bpb=0.79`, `elapsed_sec=0.327`
  - untiered control for the same bad candidate: `status=success`, `elapsed_sec=0.33`
  - measured wall-clock savings from early screening versus the untiered control: about `0.24s`
- A real provider-backed smoke run with the tier ladder completed successfully in `runs/20260322_093629`:
  - full baseline: `val_bpb=1.612987`, `elapsed_sec=309.1`
  - cached anchors written to `baseline_tiers.json`:
    - `tier1_screen=2.103524` at `62.3s`
    - `tier2_confirm=1.746533` at `185.0s`
  - sampled candidate result from `history.jsonl`:
    - `status=screened_out`
    - `completed_tier=tier1_screen`
    - `val_bpb=2.436954`
    - `reward=0.410348`
    - `candidate wall time ≈ 63.2s`
  - root candidate `metrics.json` and `stdout.log` preserved the screened tier result, and the run ended with `Training completed successfully`.

### Next step

- Optional: run a paid live Tinker search with the new tier ladder if we want to observe how often real generated candidates get screened at tier 1 or tier 2 on this Mac.

## Active tiered live run

- Config path: `/tmp/ttt_ar_tiered_multistep_3x1x2.yaml`
- Controller log: `/tmp/ttt_ar_tiered_multistep_3x1x2.log`
- Run dir: `/tmp/ttt_ar_tiered_multistep_3x1x2_run`
- Status: launched
- Local env:
  - `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
  - `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
  - `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
  - `AUTORESEARCH_EVAL_TOKENS=1572864`

## Guardrail hardening and rerun

### Current status

- Completed a follow-up hardening pass for the local outer loop:
  - tightened the rollout prompt so it explicitly prefers coherent, budget-aware changes on a shared Apple Silicon machine
  - added local search guardrails in preflight
  - added regression coverage for preflight rejection paths
  - measured repeated-run baseline wobble on this Mac
  - ran a short guarded live RL search with real `groups_per_step: 1`, `samples_per_step: 2`

### Key decisions

- Search proposals now get rejected before training if they exceed any of these step-relative guardrails:
  - `capacity_proxy > 4x` the current script
  - `activation_proxy > 3x` the current script
  - `DEVICE_BATCH_SIZE > 2x` the current script
- Treat score changes smaller than about `0.06` as likely noise on this shared machine unless they repeat.

### Commands run

- `uv run python -m py_compile ttt_autoresearch/prompt_builder.py ttt_autoresearch/runner.py ttt_autoresearch/reward.py tests/test_local_port.py`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `mkdir -p /tmp/ttt_ar_baseline_wobble && for i in 1 2 3; do rm -f metrics.json; AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864 uv run train.py > /tmp/ttt_ar_baseline_wobble/run${i}.log 2>&1 || exit 1; cp metrics.json /tmp/ttt_ar_baseline_wobble/metrics${i}.json; done`
- `uv run python - <<'PY' ... statistics over /tmp/ttt_ar_baseline_wobble/metrics*.json ... PY`
- `cat > /tmp/ttt_ar_guarded_validate_config.yaml <<'YAML' ... max_steps: 2 / groups_per_step: 1 / samples_per_step: 2 ... YAML`
- `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_guarded_validate_config.yaml > /tmp/ttt_ar_guarded_validate_controller.log 2>&1`

### Failures encountered

- The first pass of the new reward-path tests failed because the test config inherited `max_concurrent_evaluations > 1`, which local execution correctly rejects without explicit `gpu_devices`.
- During code review, `ttt_autoresearch/reward.py` was missing `import json` for the new preflight-rejection artifact path.
- The guarded live controller log showed intermittent Tinker heartbeat/telemetry connection warnings during sampling, but the run continued and finished successfully.

### Fixes attempted

- Added `import json` to `ttt_autoresearch/reward.py`.
- Pinned the new reward-path test to `max_concurrent_evaluations=1`.
- Re-ran `py_compile` and the focused test suite until they passed cleanly.

### Baseline wobble result

- Repeated local baseline runs at `/tmp/ttt_ar_baseline_wobble` with:
  - `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
  - `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
  - `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
  - `AUTORESEARCH_EVAL_TOKENS=1572864`
- Observed results:
  - run 1: `val_bpb: 1.791499`
  - run 2: `val_bpb: 1.851186`
  - run 3: `val_bpb: 1.841432`
- Summary:
  - mean: `1.828039`
  - min: `1.791499`
  - max: `1.851186`
  - range: `0.059687`
  - sample stdev: `0.032018`

### Guarded live RL run result

- Config path: `/tmp/ttt_ar_guarded_validate_config.yaml`
- Controller log: `/tmp/ttt_ar_guarded_validate_controller.log`
- Run dir: `/tmp/ttt_ar_guarded_validate_run`
- Baseline result:
  - `status: success`
  - `val_bpb: 1.864011`
- Candidate summary:
  - `4` total sampled candidates
  - `2` candidates rejected at preflight with `status: preflight_rejected`
  - `2` candidates completed local MLX evaluation with `status: success`
  - successful candidate values:
    - `1.908615`
    - `2.330532`
  - best candidate remained worse than baseline
- Artifact checks:
  - rejected candidates wrote `preflight.json` and `metrics.json` with `candidate_status: preflight_rejected`
  - successful candidates preserved the required final `val_bpb:` line in stdout
  - baseline remained the saved best result in `/tmp/ttt_ar_guarded_validate_run/best/metrics.json`
- Memory observations:
  - candidate `0000_candidate_d8ea4b52` finished at `peak_vram_mb: 8570.2`
  - candidate `0000_candidate_d67cc7ae` still passed preflight but reached `peak_vram_mb: 11925.3`

### Next step

- Tighten the guardrails slightly before any longer unattended run, likely by lowering the allowed activation/capacity growth or by adding an explicit peak-memory heuristic tied to the measured baseline wobble and the observed `~11.9 GB` near-ceiling candidate.

## Stricter attention guardrail and follow-up live run

### Current status

- Added a stricter local guardrail to catch deeper all-full-attention candidates that were still slipping through the earlier size checks.
- Verified the new guardrail in the focused local test suite.
- Re-ran a short real live search after the stricter rule and confirmed the local path still works cleanly.

### Key decisions

- Added a new full-attention footprint proxy:
  - compute `full_attention_layers` from `WINDOW_PATTERN` across the active depth
  - compute `global_attention_proxy = full_attention_layers * model_dim * DEVICE_BATCH_SIZE`
- Reject local candidates when `global_attention_proxy > 6x` the current script.
- Keep the earlier guardrails in place; the new rule is additive and specifically targets risky all-`L` expansions.

### Commands run

- `uv run python -m py_compile ttt_autoresearch/prompt_builder.py ttt_autoresearch/runner.py tests/test_local_port.py`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `cat > /tmp/ttt_ar_guarded_validate_v2_config.yaml <<'YAML' ... max_steps: 1 / groups_per_step: 1 / samples_per_step: 2 ... YAML`
- `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_guarded_validate_v2_config.yaml > /tmp/ttt_ar_guarded_validate_v2_controller.log 2>&1`

### Validation result

- `uv run python -m unittest discover -s tests -p 'test_local_port.py'` passed with `Ran 10 tests` and `OK`.
- New targeted tests confirmed:
  - moderate window-only expansion still passes preflight
  - deeper all-full-attention expansion now gets rejected in preflight

### Follow-up live RL run result

- Config path: `/tmp/ttt_ar_guarded_validate_v2_config.yaml`
- Controller log: `/tmp/ttt_ar_guarded_validate_v2_controller.log`
- Run dir: `/tmp/ttt_ar_guarded_validate_v2_run`
- Baseline result:
  - `status: success`
  - `val_bpb: 1.873042`
- Candidate summary:
  - `2` total sampled candidates
  - `0` preflight rejections
  - `2` successful local MLX evaluations
  - candidate values:
    - `1.991593`
    - `1.683656`
  - best candidate improved on baseline
- Best-result artifact:
  - `/tmp/ttt_ar_guarded_validate_v2_run/best/metrics.json`
  - `status: success`
  - `val_bpb: 1.683656`
- Candidate stdout checks:
  - candidate `0000_candidate_170d0058` preserved:
    - `val_bpb: 1.991593`
    - `peak_vram_mb: 9618.7`
  - candidate `0000_candidate_bc704e64` preserved:
    - `val_bpb: 1.683656`
    - `peak_vram_mb: 8578.2`
- Winning candidate shape:
  - kept `DEPTH = 4`
  - kept `WINDOW_PATTERN = "SSSL"`
  - reduced `TOTAL_BATCH_SIZE` to `2**15`
  - switched to a short warmup and no warmdown (`WARMUP_RATIO = 0.02`, `WARMDOWN_RATIO = 0.0`, `FINAL_LR_FRAC = 1.0`)

### Failure / risk notes

- This follow-up run did not exercise the new full-attention rejection in the live provider path because the sampler happened to generate milder candidates.
- The new rule is still validated by the focused local tests and by replaying the earlier heavy candidate shape through preflight logic.

### Next step

- Move to a slightly longer real run with the current stricter guardrails, for example `max_steps: 3`, `groups_per_step: 1`, `samples_per_step: 2`, while keeping the same MLX memory settings.

## Longer guarded run kickoff

### Current status

- Starting the next real validation run with the current stricter guardrails and the same working Mac-local MLX settings.
- Goal: confirm that the improved search posture remains stable over multiple steps and see whether a longer run continues to find useful smaller-scope changes.

### Planned settings

- `max_steps: 3`
- `groups_per_step: 1`
- `samples_per_step: 2`
- `max_concurrent_evaluations: 1`
- `execution_backend: local`
- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
- `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
- `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
- `AUTORESEARCH_EVAL_TOKENS=1572864`

### Next step

- Launch the longer guarded run and inspect the final history, best result, and memory behavior before deciding whether to promote the best candidate into the repo baseline.

## Longer guarded run result and promoted baseline

### Longer guarded run result

- Config path: `/tmp/ttt_ar_longer_guarded_config.yaml`
- Controller log: `/tmp/ttt_ar_longer_guarded_controller.log`
- Run dir: `/tmp/ttt_ar_longer_guarded_run`
- Baseline result:
  - `status: success`
  - `val_bpb: 1.912256`
  - `peak_vram_mb: 8600.2`
- Candidate summary:
  - `6` total sampled candidates
  - `1` successful local MLX evaluation
  - `4` `preflight_rejected`
  - `1` `invalid_candidate`
  - successful candidate value:
    - `1.871252`
  - saved best result remained that candidate at `1.871252`
- Guardrail behavior observed live:
  - one candidate rejected for activation-size growth
  - one candidate rejected for full-attention footprint growth
  - one candidate rejected for model-capacity growth
  - one candidate rejected for invalid patch formatting (`SEARCH block did not match the current train.py`)
- Memory observations:
  - the single accepted candidate stayed at `peak_vram_mb: 8600.2`

### Promotion decision

- The strongest overall validated candidate remained the earlier short-run winner from `/tmp/ttt_ar_guarded_validate_v2_run`:
  - baseline there was `1.873042`
  - best candidate was `1.683656`
  - candidate peak memory was `8578.2 MB`
- Promoted that winning schedule-only patch into repo `train.py`:
  - `TOTAL_BATCH_SIZE = 2**15`
  - `WARMUP_RATIO = 0.02`
  - `WARMDOWN_RATIO = 0.0`
  - `FINAL_LR_FRAC = 1.0`

### Promotion validation

- `uv run python -m py_compile train.py` passed.
- Real local validation command:
  - `rm -f metrics.json && AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864 uv run train.py > /tmp/ttt_ar_promoted_baseline.log 2>&1`
- Observed promoted-baseline result:
  - `val_bpb: 1.630404`
  - `training_seconds: 300.2`
  - `total_seconds: 309.1`
  - `peak_vram_mb: 8578.2`
  - `final_eval_batch: 64`
  - `num_steps: 527`
  - `metrics.json` written successfully in repo root

### Current recommendation

- Keep the promoted schedule change as the new repo baseline.
- If running another real search next, use this updated baseline plus the current stricter guardrails; that should start the search from a much better local point without increasing memory pressure.

## Next search from promoted baseline

### Current status

- Starting a fresh real search from the newly promoted repo baseline in `train.py`.
- Goal: check whether the search can improve further now that the starting point is already `val_bpb: 1.630404` locally, while keeping the same shared-Mac safety posture.

### Planned settings

- `max_steps: 3`
- `groups_per_step: 1`
- `samples_per_step: 2`
- `max_concurrent_evaluations: 1`
- `execution_backend: local`
- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
- `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
- `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
- `AUTORESEARCH_EVAL_TOKENS=1572864`

### Next step

- Launch the fresh search, inspect the final best result, and validate any stronger winner before changing repo baseline again.

## Promoted-baseline search result and prompt tightening

### Promoted-baseline search result

- Config path: `/tmp/ttt_ar_promoted_search_config.yaml`
- Controller log: `/tmp/ttt_ar_promoted_search_controller.log`
- Run dir: `/tmp/ttt_ar_promoted_search_run`
- Baseline result:
  - `status: success`
  - `val_bpb: 1.691066`
  - `elapsed_sec: 309.2`
- Candidate summary:
  - `6` total sampled candidates
  - `4` successful local MLX evaluations
  - `2` `preflight_rejected`
  - successful candidate values:
    - `1.806753`
    - `1.951444`
    - `2.086849`
    - `2.154483`
  - preflight rejections:
    - one oversized model-capacity proposal
    - one proposal that violated `TOTAL_BATCH_SIZE % (DEVICE_BATCH_SIZE * MAX_SEQ_LEN) == 0`
  - saved best result remained the baseline at `1.691066`
- Search-pattern takeaway:
  - the promoted baseline held up under another real multi-step run
  - accepted regressions were mostly deeper or reshaped architecture variants rather than small schedule-only improvements
  - the closest accepted candidate still lost by about `0.116`

### Prompt tightening after that run

- Strengthened `ttt_autoresearch/prompt_builder.py` so the search now:
  - explicitly treats geometry changes as a high bar once the local baseline is already strong
  - prefers schedule-only or optimizer-only edits before model-shape edits
  - asks for at most one major geometry change at a time when geometry is touched at all
- Added a focused prompt-content regression test in `tests/test_local_port.py`.

### Commands run

- `cat /tmp/ttt_ar_promoted_search_run/history.jsonl`
- `cat /tmp/ttt_ar_promoted_search_run/best/metrics.json`
- `tail -n 160 /tmp/ttt_ar_promoted_search_controller.log`
- `find /tmp/ttt_ar_promoted_search_run/candidates -maxdepth 2 -name metrics.json -print0 | xargs -0 -I{} sh -c 'printf "== %s ==\n" "$1"; cat "$1"; echo' sh {}`

### Next step

- Re-run the focused local tests, then do a short live validation run to confirm the tighter prompt shifts candidate proposals away from broad model-geometry changes.

## Prompt-tightening validation kickoff

### Current status

- Prompt guidance has been tightened to prefer schedule and optimizer changes over geometry changes when the current local baseline is already strong.
- Focused local validation passed:
  - `uv run python -m py_compile ttt_autoresearch/prompt_builder.py tests/test_local_port.py`
  - `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
  - result: `Ran 11 tests ... OK`

### Planned live check

- Run a small real provider-backed search with:
  - `max_steps: 1`
  - `groups_per_step: 1`
  - `samples_per_step: 2`
  - `execution_backend: local`
  - `max_concurrent_evaluations: 1`
- Goal:
  - verify the tightened prompt still works end to end
  - inspect whether candidate proposals stay closer to schedule/optimizer tuning than the previous architecture-heavy run

### Next step

- Launch the one-step live validation run and inspect candidate patches, preflight results, and final `val_bpb` outcomes.

## Prompt-tightening validation result

### Live run result

- Config path: `/tmp/ttt_ar_prompt_tighten_validate_config.yaml`
- Controller log: `/tmp/ttt_ar_prompt_tighten_validate_controller.log`
- Run dir: `/tmp/ttt_ar_prompt_tighten_validate_run`
- Baseline result:
  - `status: success`
  - `val_bpb: 1.658720`
  - `elapsed_sec: 310.3`
- Candidate summary:
  - `2` accepted candidates
  - candidate `0000_candidate_ba52f424`:
    - `val_bpb: 2.074851`
    - `peak_vram_mb: 8592.2`
    - kept `DEPTH = 4`
    - changed `WINDOW_PATTERN` to `"L"` and increased batch / decay settings
  - candidate `0000_candidate_b732ce18`:
    - `val_bpb: 1.859393`
    - `peak_vram_mb: 8578.2`
    - kept `DEPTH = 4`
    - kept `WINDOW_PATTERN = "SSSL"`
    - tried a schedule-only / optimizer-only change (cosine decay, slightly higher betas, lower final LR)
  - saved best result remained the baseline at `1.658720`

### Validation takeaway

- The tighter prompt changed the candidate mix in the desired direction:
  - neither sampled candidate jumped to a deeper model shape
  - one sampled candidate was a pure schedule/optimizer edit with unchanged geometry
  - the other changed attention pattern but still stayed on the same model shape instead of proposing a much larger architecture
- The score outcome is still the same high-level story:
  - the promoted baseline remains stronger than the sampled alternatives in this short run
  - the safer prompt reduced wasted exploration on large reshapes, but it did not find a new improvement in one step

### Commands run

- `cat /tmp/ttt_ar_prompt_tighten_validate_run/baseline.json`
- `cat /tmp/ttt_ar_prompt_tighten_validate_run/history.jsonl`
- `for d in /tmp/ttt_ar_prompt_tighten_validate_run/candidates/0000_candidate_*; do cat "$d/preflight.json"; done`
- `for d in /tmp/ttt_ar_prompt_tighten_validate_run/candidates/0000_candidate_*; do diff -u /tmp/ttt_ar_prompt_tighten_validate_run/baseline/train.py "$d/applied_train.py"; done`
- `cat /tmp/ttt_ar_prompt_tighten_validate_run/candidates/0000_candidate_ba52f424/metrics.json`
- `cat /tmp/ttt_ar_prompt_tighten_validate_run/candidates/0000_candidate_b732ce18/metrics.json`
- `cat /tmp/ttt_ar_prompt_tighten_validate_run/best/metrics.json`
- `tail -n 120 /tmp/ttt_ar_prompt_tighten_validate_controller.log`

### Next step

- Keep the prompt tightening.
- For the next live run, try another short search from the same promoted baseline and continue favoring schedule / optimizer exploration over geometry changes unless repeated evidence says otherwise.

## Short multistep run after prompt tightening

### Current status

- Starting the next real validation run from the same promoted baseline, now with the tighter prompt already in place.
- Goal:
  - check whether the more conservative candidate mix holds up over more than one step
  - see whether a short multi-step run can find a real improvement without drifting back into broad geometry changes

### Planned settings

- `max_steps: 2`
- `groups_per_step: 1`
- `samples_per_step: 2`
- `execution_backend: local`
- `max_concurrent_evaluations: 1`
- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
- `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
- `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
- `AUTORESEARCH_EVAL_TOKENS=1572864`

### Next step

- Launch the short multi-step live run, inspect the candidate patches and results, and only promote a winner if it beats the current baseline clearly enough to justify a direct validation run.

## Short multistep run result and anchored guardrail fix

### Live run result

- Config path: `/tmp/ttt_ar_prompt_tighten_multistep_config.yaml`
- Controller log: `/tmp/ttt_ar_prompt_tighten_multistep_controller.log`
- Run dir: `/tmp/ttt_ar_prompt_tighten_multistep_run`
- Baseline result:
  - `status: success`
  - `val_bpb: 1.681437`
  - `elapsed_sec: 310.1`
- Candidate summary:
  - `4` total sampled candidates
  - `3` accepted candidates
  - `1` `preflight_rejected`
  - accepted candidate results:
    - `0000_candidate_9a8d5625`: `1.937403`, `peak_vram_mb: 11883.1`
    - `0000_candidate_e876f6f7`: `2.087124`, `peak_vram_mb: 13478.8`
    - `0001_candidate_ceebd728`: `2.383537`, `53.5M` params, `peak_vram_mb: 13077.4`
  - saved best result remained the baseline at `1.681437`

### Key failure exposed by that run

- The prompt tightening alone was not enough.
- The old search guardrail compared candidate size only to the immediate parent state.
- That meant:
  - a worse depth-6 candidate could still pass
  - then an even larger widened child candidate could pass because it was only being judged relative to that already-bad parent
- This is the wrong safety boundary for a shared laptop because it allows stepwise drift into much heavier proposals.

### Fix implemented

- Updated `ttt_autoresearch/reward.py` so preflight always passes both:
  - the immediate parent `train.py`
  - the run's original baseline `train.py` from `bootstrap.baseline_train_py`
- Updated `ttt_autoresearch/runner.py` so search guardrails now evaluate candidates against:
  - the current parent with the existing relative limits
  - the anchored run baseline with stricter limits:
    - `capacity_proxy <= 3x`
    - `activation_proxy <= 2x`
    - `device_batch_size <= 1x`
    - `global_attention_proxy <= 4x`
- Added focused regression coverage in `tests/test_local_port.py` for:
  - anchored preflight rejection when a candidate is only "safe" relative to a bad parent
  - reward-path use of the bootstrap baseline anchor

### Validation

- `uv run python -m py_compile ttt_autoresearch/runner.py ttt_autoresearch/reward.py tests/test_local_port.py` passed.
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'` passed with:
  - `Ran 13 tests ... OK`
- Replayed the exact bad candidates from `/tmp/ttt_ar_prompt_tighten_multistep_run` through the fixed preflight:
  - `0000_candidate_9a8d5625` now rejects as an anchored model-capacity increase
  - `0000_candidate_e876f6f7` now rejects for exceeding anchored `DEVICE_BATCH_SIZE`
  - `0001_candidate_ceebd728` now rejects as an anchored model-capacity increase

### Commands run

- `cat /tmp/ttt_ar_prompt_tighten_multistep_run/history.jsonl`
- `cat /tmp/ttt_ar_prompt_tighten_multistep_run/best/metrics.json`
- `for f in /tmp/ttt_ar_prompt_tighten_multistep_run/candidates/*/metrics.json; do cat "$f"; done`
- `tail -n 200 /tmp/ttt_ar_prompt_tighten_multistep_controller.log`
- `uv run python -m py_compile ttt_autoresearch/runner.py ttt_autoresearch/reward.py tests/test_local_port.py`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `uv run python - <<'PY' ... replay actual bad candidate workspaces through preflight with anchor_train_py=baseline_train_py ... PY`

### Next step

- Keep the prompt tightening and the anchored guardrail fix.
- The next live run should be another short search from the same baseline so we can confirm the outer loop now spends less time on the exact oversized patterns that this fix blocks.

## Live validation after anchored guardrail fix

### Current status

- Preparing one more short real search from the same promoted baseline.
- Goal:
  - confirm the anchored guardrail fix changes live candidate selection, not just offline replay
  - verify the search now rejects the oversized drift patterns before they consume local training time
  - check whether the safer candidate mix can still surface a useful improvement

### Planned settings

- `max_steps: 1`
- `groups_per_step: 1`
- `samples_per_step: 2`
- `execution_backend: local`
- `max_concurrent_evaluations: 1`
- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
- `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
- `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
- `AUTORESEARCH_EVAL_TOKENS=1572864`

### Next step

- Launch the short live run, inspect which candidates are rejected versus evaluated, and compare the accepted mix against the last pre-fix multi-step run.

## Tightened full-attention anchor limit

### Current status

- The live validation after the anchored guardrail fix did the main job:
  - it rejected a deeper candidate before training
  - it still allowed one same-size `WINDOW_PATTERN = "L"` candidate to run
  - that same-size all-full-attention candidate finished with `val_bpb: 2.126380`, far worse than the `1.710864` baseline
- A quick scan across the recent live run directories shows a stable pattern:
  - deeper or all-`L` variants have repeatedly underperformed the current mixed-window baseline
  - no recent candidate that flipped the current `SSSL` baseline to all-`L` attention beat its run baseline

### Fix being applied

- Tighten the anchored `global_attention_proxy` limit from `4x` to `3x`.
- This keeps the existing room for partial window expansion, but it blocks the exact `SSSL -> L` full-attention flip that just failed in live evaluation.
- Update the rollout prompt so the outer loop sees the new evidence explicitly and deprioritizes all-`L` proposals at the current model size.

### Validation plan

- `uv run python -m py_compile ...`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- replay the exact bad candidates from `/tmp/ttt_ar_anchor_validate_run` through preflight again
- then run one more short live search to confirm the tighter rule changes real candidate selection, not just offline replay

### Next step

- Launch the follow-up live validation run with the tightened full-attention anchor limit and inspect whether all-`L` candidates now stop at preflight.

## Tightened full-attention anchor limit results

### Validation

- `uv run python -m py_compile train.py ttt_autoresearch/runner.py ttt_autoresearch/prompt_builder.py tests/test_local_port.py` passed.
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'` passed with:
  - `Ran 14 tests ... OK`
- Replayed the exact bad candidates from `/tmp/ttt_ar_anchor_validate_run` through preflight with the tighter anchored rule:
  - the same-size all-full-attention candidate now rejects as an anchored full-attention increase
  - the deeper candidate still rejects as an anchored capacity increase

### Follow-up live run

- Config path: `/tmp/ttt_ar_anchor_validate_v2_config.yaml`
- Controller log: `/tmp/ttt_ar_anchor_validate_v2_controller.log`
- Run dir: `/tmp/ttt_ar_anchor_validate_v2_run`
- Baseline result:
  - `status: success`
  - `val_bpb: 1.735471`
  - `elapsed_sec: 309.8`
- Candidate summary:
  - `2` sampled candidates
  - neither candidate used all-`L` attention
  - `0000_candidate_55670eb8`:
    - `status: success`
    - change: `TOTAL_BATCH_SIZE = 2**14`, `DEVICE_BATCH_SIZE = 8`
    - `val_bpb: 1.554106`
    - `peak_vram_mb: 6933.8`
    - `num_steps: 1032`
  - `0000_candidate_c343de42`:
    - `status: crash`
    - wider model attempt with reduced batch
    - exhausted the local retry ladder down to `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=8`, `AUTORESEARCH_MLX_CACHE_LIMIT_GB=0.25`, `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=8`, `AUTORESEARCH_EVAL_TOKENS=786432`
    - failed with a candidate-side runtime `TypeError`
- Saved best result for that run became `1.554106`.

### Promotion and direct verification

- Promoted the winning smaller-batch change into repo `train.py`:
  - `TOTAL_BATCH_SIZE = 2**14`
  - `DEVICE_BATCH_SIZE = 8`
- Direct repo re-run after promotion:
  - log: `/tmp/ttt_ar_promoted_baseline_v2.log`
  - `val_bpb: 1.682318`
  - `training_seconds: 300.2`
  - `total_seconds: 309.5`
  - `peak_vram_mb: 6933.8`
- Direct control re-run of the old baseline from `/tmp/ttt_ar_anchor_validate_v2_run/baseline/workspace`:
  - log: `/tmp/ttt_ar_pre_promotion_recheck.log`
  - `val_bpb: 1.722490`
  - `training_seconds: 300.2`
  - `total_seconds: 310.2`
  - `peak_vram_mb: 8578.2`

### Interpretation

- The tighter anchored full-attention rule changed the live candidate mix in the intended direction:
  - the follow-up run no longer spent a slot on an all-`L` attention candidate
  - the winning live candidate was a smaller, safer throughput-focused change instead
- The winning candidate's single live score (`1.554106`) was stronger than the direct repo rerun (`1.682318`), so there is still visible run-to-run wobble.
- Even after that wobble, the direct side-by-side check still favored the promoted smaller-batch baseline over the old baseline (`1.682318` vs `1.722490`) while lowering peak memory by about `1.6 GB`.

### Commands run

- `uv run python -m py_compile train.py ttt_autoresearch/runner.py ttt_autoresearch/prompt_builder.py tests/test_local_port.py`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `uv run python - <<'PY' ... replay exact candidates from /tmp/ttt_ar_anchor_validate_run through preflight ... PY`
- `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_anchor_validate_v2_config.yaml > /tmp/ttt_ar_anchor_validate_v2_controller.log 2>&1`
- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864 uv run train.py > /tmp/ttt_ar_promoted_baseline_v2.log 2>&1`
- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864 uv run train.py > /tmp/ttt_ar_pre_promotion_recheck.log 2>&1` (from `/tmp/ttt_ar_anchor_validate_v2_run/baseline/workspace`)

### Next step

- Keep the tighter anchored full-attention rule and the smaller-batch promoted baseline.
- If another live search is run from here, focus on similarly small throughput or optimizer changes and keep treating score gains smaller than roughly `0.06` as tentative until repeated.

## Tiered 3-step live run

### Config and command

- Config path: `/tmp/ttt_ar_tiered_multistep_3x1x2.yaml`
- Controller log: `/tmp/ttt_ar_tiered_multistep_3x1x2.log`
- Run dir: `/tmp/ttt_ar_tiered_multistep_3x1x2_run`
- Command:
  - `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_tiered_multistep_3x1x2.yaml > /tmp/ttt_ar_tiered_multistep_3x1x2.log 2>&1`

### Baseline and anchors

- Full baseline:
  - `status: success`
  - `val_bpb: 1.585742`
  - `elapsed_sec: 309.5`
- Cached anchors from `baseline_tiers.json`:
  - `tier1_screen: 2.133872` in `62.3s`
  - `tier2_confirm: 1.741699` in `185.0s`

### Candidate outcomes

- Total candidate records in `history.jsonl`: `6`
- Status counts:
  - `screened_out: 2`
  - `preflight_rejected: 3`
  - `success: 1`
- Tier-1 screened candidates:
  - `0000_candidate_cfbdbbe0`: `val_bpb: 2.437480`, stopped at `tier1_screen`
  - `0000_candidate_95e74393`: `val_bpb: 2.459680`, stopped at `tier1_screen`
- Preflight rejections:
  - `0000_candidate_5d971867`: invalid total-batch divisibility
  - `0000_candidate_10230093`: anchored capacity increase too aggressive
  - `0000_candidate_d4fb944a`: local capacity increase too aggressive
- Full-tier winner:
  - `0000_candidate_9f3a4aee`
  - `tier1_screen: 2.001002` against gate `2.253872`
  - `tier2_confirm: 1.698285` against gate `1.801699`
  - `tier3_full: 1.582755` against current best `1.585742`
  - `accepted: true`
  - `improved_global_best: true`
  - `peak_vram_mb: 6933.7`
  - `training_seconds: 300.1`
  - `total_seconds: 308.6`

### Time saved

- Actual local candidate wall time for all evaluated candidates:
  - `434.4s` total
- Hypothetical candidate time if all `6` candidates had been full 5-minute runs:
  - `1857.0s`
- Candidate-only savings from the tiered ladder:
  - `1422.7s` (`23.7 min`)
- Net whole-run savings after paying for the tiered baseline anchors:
  - actual total local run time: `991.1s`
  - comparable full-run-only total: `2166.5s`
  - net savings: `1175.4s` (`19.6 min`)

### Interpretation

- The tiered evaluator did the job it was meant to do on a real live run:
  - obvious losers stopped after the short screen
  - bad heavy ideas were rejected before any local training
  - one candidate made it through all three tiers and slightly beat the baseline
- The win was small (`1.585742` -> `1.582755`), so it is directionally good but still within the range where repeated confirmation would be sensible on this shared Mac.

## Tiered 10-step live run

### Config and command

- Config path: `/tmp/ttt_ar_tiered_multistep_10x1x2.yaml`
- Controller log: `/tmp/ttt_ar_tiered_multistep_10x1x2.log`
- Run dir: `/tmp/ttt_ar_tiered_multistep_10x1x2_run`
- Local env:
  - `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
  - `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
  - `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
  - `AUTORESEARCH_EVAL_TOKENS=1572864`
- Command:
  - `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_tiered_multistep_10x1x2.yaml > /tmp/ttt_ar_tiered_multistep_10x1x2.log 2>&1`

### Baseline and anchors

- Full baseline:
  - `status: success`
  - `val_bpb: 1.574476`
  - `elapsed_sec: 309.1`
- Cached anchors from `baseline_tiers.json`:
  - `tier1_screen: 2.177967` in `62.2s`
  - `tier2_confirm: 1.745842` in `185.0s`

### Candidate outcomes

- Total candidate records in `history.jsonl`: `20`
- Status counts:
  - `preflight_rejected: 8`
  - `screened_out: 11`
  - `success: 1`
- Tier outcomes:
  - `8` candidates stopped at `tier1_screen`
  - `3` candidates passed the short screen and stopped at `tier2_confirm`
  - `1` candidate reached `tier3_full`
- Only full-tier candidate:
  - workspace: `/tmp/ttt_ar_tiered_multistep_10x1x2_run/candidates/0000_candidate_f7121374`
  - `tier1_screen: 2.220988` against gate `2.297967`
  - `tier2_confirm: 1.744783` against gate `1.805842`
  - `tier3_full: 1.621590` against current best `1.574476`
  - `accepted: true`
  - `improved_global_best: false`
- Best result after the full run stayed the seed baseline:
  - `best/metrics.json -> val_bpb: 1.574476`

### Time saved

- Actual local candidate wall time from the tier logs:
  - `1808.1s` total (`30.1 min`)
- Hypothetical candidate time if all `20` candidates had been full 5-minute runs:
  - `6000.0s` (`100.0 min`)
- Candidate-only savings from the tiered ladder:
  - `4191.9s` (`69.9 min`)
- Net savings after paying for the extra short and medium baseline anchors:
  - anchor overhead: `247.2s` (`4.1 min`)
  - net savings: `3944.7s` (`65.7 min`)

### Other observed run artifacts

- `history.jsonl` final lines: `20`
- `discover_log/metrics.jsonl` final lines: `10`
- `discover_log/checkpoints.jsonl` final lines: `11`
- Controller log ended with:
  - `Saved checkpoints: {'state_path': 'tinker://9d834c1d-a772-5bda-a418-271c639515be:train:0/weights/final', 'sampler_path': 'tinker://9d834c1d-a772-5bda-a418-271c639515be:train:0/sampler_weights/final'}`
  - `Training completed successfully`

### Interpretation

- The tiered evaluator saved a large amount of local wall time on a real longer run:
  - most ideas were rejected before or during the short and medium screens
  - only one candidate consumed a full 5-minute training pass
- The quality result was mixed:
  - the run completed cleanly
  - the filtering did exactly what it was designed to do
  - but none of the sampled candidates beat the current baseline, and the one full-tier candidate still lost at `1.621590`
- On this Mac, the staged ladder looks worthwhile as a speed and safety feature even when a longer run does not find a better model change.

## Active 25-step live run

### Config and command

- Config path: `/tmp/ttt_ar_tiered_multistep_25x1x2.yaml`
- Controller log: `/tmp/ttt_ar_tiered_multistep_25x1x2.log`
- Planned run dir: `/tmp/ttt_ar_tiered_multistep_25x1x2_run`
- Local env:
  - `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12`
  - `AUTORESEARCH_MLX_CACHE_LIMIT_GB=1`
  - `AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64`
  - `AUTORESEARCH_EVAL_TOKENS=1572864`
- Planned command:
  - `set -a; source .env; set +a; export AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864; uv run run_ttt_discover.py --config /tmp/ttt_ar_tiered_multistep_25x1x2.yaml > /tmp/ttt_ar_tiered_multistep_25x1x2.log 2>&1`

### Next step

- Launch the 25-step run, monitor it to completion, then record:
  - baseline and tier anchors
  - final status counts
  - whether any full-tier candidates beat the baseline
  - total wall-clock time
  - rough time saved by the tier ladder

### Mid-run state

- Full baseline has completed:
  - `status: success`
  - `val_bpb: 1.609460`
  - `elapsed_sec: 309.7`
- Cached anchors have now completed:
  - `tier1_screen: 2.124945` in `62.6s`
  - `tier2_confirm: 1.741692` in `185.5s`
- Early candidate history:
  - `3` candidate records so far
  - `1` `screened_out`
  - `1` `crash`
  - `1` `success`
- The crash happened inside `tier1_screen` after about `1.0s` and produced a retry manifest at:
  - `/tmp/ttt_ar_tiered_multistep_25x1x2_run/candidates/0000_candidate_03a5e3a7/tiers/tier1_screen/local_retry_manifest.json`
- The controller process is still alive after that crash, so the overall search recovered and continued.
- First full-tier winner so far:
  - workspace: `/tmp/ttt_ar_tiered_multistep_25x1x2_run/candidates/0000_candidate_f66830a2`
  - `tier1_screen: 1.978984`
  - `tier2_confirm: 1.680790`
  - `tier3_full: 1.606334`
  - `improved_global_best: true`
- A second full-tier candidate improved further:
  - workspace: `/tmp/ttt_ar_tiered_multistep_25x1x2_run/candidates/0000_candidate_1b397f21`
  - `tier1_screen: 2.087956`
  - `tier2_confirm: 1.711910`
  - `tier3_full: 1.590656`
  - `improved_global_best: true`
- Current best has moved ahead of the seed baseline:
  - baseline `1.609460`
  - current best `1.590656`
- End of completed step history so far:
  - `8` candidate records
  - `1` `screened_out`
  - `1` `crash`
  - `2` `success`
  - `3` `preflight_rejected`
  - `1` `invalid_candidate`
  - completed step ids seen in the saved metrics: `0`, `2`
  - `discover_log/checkpoints.jsonl` lines: `4`
  - `discover_log/metrics.jsonl` lines: `4`
- Step `2` did not improve on the current best:
  - later candidates in that same step added one full-tier run at `1.615004`, which was still worse than the current best `1.590656`
  - the rest of the recorded outcomes in that step were still dominated by rejections and tier-1 screens
- Current aggregate counts after the latest saved metrics:
  - `12` candidate records
  - `3` `success`
  - `3` `screened_out`
  - `4` `preflight_rejected`
  - `1` `crash`
  - `1` `invalid_candidate`
  - `discover_log/checkpoints.jsonl` lines: `5`
  - `discover_log/metrics.jsonl` lines: `5`
- Later in the same long run, a third full-tier winner improved the best score again:
  - workspace: `/tmp/ttt_ar_tiered_multistep_25x1x2_run/candidates/0000_candidate_22739238`
  - `tier1_screen: 1.858001`
  - `tier2_confirm: 1.663991`
  - `tier3_full: 1.588556`
  - `improved_global_best: true`
- Current best has improved again:
  - previous best `1.590656`
  - current best `1.588556`
- A later full-tier winner at step `15` improved more substantially:
  - workspace: `/tmp/ttt_ar_tiered_multistep_25x1x2_run/candidates/0015_candidate_1bbe870e`
  - `tier1_screen: 2.140300`
  - `tier2_confirm: 1.721881`
  - `tier3_full: 1.574371`
  - `improved_global_best: true`
- Current best has improved again:
  - previous best `1.588556`
  - current best `1.574371`
- A later full-tier winner improved the best score again:
  - workspace: `/tmp/ttt_ar_tiered_multistep_25x1x2_run/candidates/0016_candidate_d695f352`
  - `tier1_screen: 1.902151`
  - `tier2_confirm: 1.620727`
  - `tier3_full: 1.523455`
  - `improved_global_best: true`
- Current best has improved again:
  - previous best `1.574371`
  - current best `1.523455`

### Final result

- The 25-step live run finished successfully with controller exit code `0`.
- Final baseline and cached anchors:
  - full baseline: `1.609460` in `309.7s`
  - `tier1_screen`: `2.124945` in `62.6s`
  - `tier2_confirm`: `1.741692` in `185.5s`
- Final best result:
  - workspace: `/tmp/ttt_ar_tiered_multistep_25x1x2_run/candidates/0016_candidate_d695f352`
  - `tier1_screen: 1.902151`
  - `tier2_confirm: 1.620727`
  - `tier3_full: 1.523455`
  - improvement vs seed baseline: `-0.086005`
- Final candidate outcome counts across all `50` sampled candidate slots:
  - `22` `preflight_rejected`
  - `16` `screened_out`
  - `4` `invalid_candidate`
  - `2` `crash`
  - `6` `success`
- Final completed-tier counts:
  - `15` candidates stopped at `tier1_screen`
  - `1` candidate stopped at `tier2_confirm`
  - `6` candidates reached `tier3_full`
- Full-tier results in order:
  - `1.606334`
  - `1.590656`
  - `1.615004`
  - `1.588556`
  - `1.574371`
  - `1.523455`
- Rough time accounting:
  - baseline + cached tier anchors: `557.7s`
  - actual candidate evaluation time across all tiers: `4497.6s`
  - actual local evaluation time total: `5055.3s` (`84.3` minutes)
  - hypothetical full-run-only local evaluation time for all `50` candidates: `15309.7s` (`255.2` minutes)
  - estimated local time saved by the tier ladder: `10254.3s` (`170.9` minutes)
- Observed wall-clock runtime for the full controller was about `2h25m`.
- Controller log ended with:
  - `Saved checkpoints: {'state_path': 'tinker://e9eded7d-e442-5d4a-9c9d-34d5fc2e1dbe:train:0/weights/final', 'sampler_path': 'tinker://e9eded7d-e442-5d4a-9c9d-34d5fc2e1dbe:train:0/sampler_weights/final'}`
  - `Training completed successfully`

### Interpretation

- This was the first longer live run in this repo that both:
  - finished cleanly on the Mac-local MLX path
  - found several real full-tier improvements over the seed baseline
- The staged evaluator remained highly worthwhile:
  - only `6` of `50` candidate slots consumed a full 5-minute evaluation
  - most of the search budget was saved on bad or risky ideas before they reached full cost
- The final best score `1.523455` is materially better than the seed baseline `1.609460`, so this run was productive rather than just a systems stress test.

## Production-ready cleanup and baseline promotion

### Changes made

- Promoted the `1.523455` winner from `/tmp/ttt_ar_tiered_multistep_25x1x2_run/candidates/0016_candidate_d695f352/train.py` into the repo baseline:
  - `TOTAL_BATCH_SIZE = 2**14`
  - `DEVICE_BATCH_SIZE = 8`
  - `DEPTH = 2`
  - `WARMUP_RATIO = 0.15`
  - `WARMDOWN_RATIO = 0.0`
  - `FINAL_LR_FRAC = 0.2`
  - `EMBEDDING_LR = 0.45`
  - `UNEMBEDDING_LR = 0.003`
  - `MATRIX_LR = 0.03`
  - `SCALAR_LR = 0.4`
  - `WEIGHT_DECAY = 0.1`
  - `ADAM_BETAS = (0.9, 0.98)`
  - cosine decay after warmup
- Cleaned the repo root for local-first use:
  - removed the copied reference trees
  - removed stale `runs/`, `metrics.json`, `smoke_train.log`, `wrapper_smoke.log`, and Python cache folders
  - added `.gitignore`
- Rewrote the onboarding docs around the local Apple Silicon path:
  - refreshed `README.md`
  - added `CONTRIBUTING.md`
  - added `docs/ARCHITECTURE.md`
  - added `docs/REFERENCES.md`
  - added `.env.example`
  - added `.github/workflows/ci.yml`
- Added a README table of comparable historical local bests:
  - guarded live v2 `1.683656`
  - anchored validation v2 `1.554106`
  - tiered 25-step run `1.523455`

### Verification commands

- `uv sync`
- `bash -n run_local_m4.sh`
- `uv run python -m py_compile train.py prepare.py run_ttt_discover.py ttt_autoresearch/__init__.py ttt_autoresearch/cli.py ttt_autoresearch/config.py ttt_autoresearch/discover_compat.py ttt_autoresearch/env.py ttt_autoresearch/hyperbolic.py ttt_autoresearch/hyperbolic_mirror.py ttt_autoresearch/prompt_builder.py ttt_autoresearch/reward.py ttt_autoresearch/runner.py ttt_autoresearch/runpod.py tests/test_local_port.py`
- `uv run python -m unittest discover -s tests -p 'test_local_port.py'`
- `uv run prepare.py --num-shards 2 --download-workers 2`
- `set -a; source .env; set +a; ./run_local_m4.sh smoke > /tmp/repo_cleanup_smoke.log 2>&1`
- `AUTORESEARCH_MLX_MEMORY_LIMIT_GB=12 AUTORESEARCH_MLX_CACHE_LIMIT_GB=1 AUTORESEARCH_MLX_EVAL_BATCH_SIZE=64 AUTORESEARCH_EVAL_TOKENS=1572864 uv run train.py > /tmp/repo_cleanup_train.log 2>&1`

### Verification results

- Focused unit suite:
  - `Ran 20 tests in 2.195s`
  - `OK`
- Minimal local prepare path:
  - cache reused successfully
  - no CUDA path touched
- Fresh smoke run on the cleaned repo:
  - run dir: `runs/20260322_203353`
  - baseline: `1.510069`
  - cached anchors: `tier1_screen=1.898439`, `tier2_confirm=1.640454`
  - candidate history length: `1`
  - candidate outcome: `invalid_candidate`
  - overall controller result: `Training completed successfully`
- Direct local trainer rerun of the promoted baseline:
  - `val_bpb: 1.551023`
  - `training_seconds: 300.0`
  - `total_seconds: 306.0`
  - `peak_vram_mb: 6842.4`
  - `final_eval_batch: 64`

### Final status

- The new baseline is promoted into the repo.
- The repo layout is cleaner and much more approachable for a first-time developer.
- The local docs now point people to the fastest safe validation path first.
- The promoted baseline revalidated successfully on this Mac after the cleanup pass.
