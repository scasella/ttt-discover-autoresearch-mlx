from __future__ import annotations

from pathlib import Path
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from ttt_autoresearch.config import TTTAutoResearchConfig, load_config
from ttt_autoresearch.prompt_builder import CONSTRUCTION_SECTION, CODE_SECTION, build_rollout_prompt
from ttt_autoresearch.reward import AutoResearchRewardEvaluator
from ttt_autoresearch.runner import AutoResearchRunner, PatchCandidate


def _guardrail_train_py(
    *,
    depth: int,
    aspect_ratio: int = 8,
    head_dim: int = 16,
    device_batch_size: int = 1,
    total_batch_size: int | None = None,
    window_pattern: str = "L",
) -> str:
    if total_batch_size is None:
        total_batch_size = device_batch_size * 2048
    return (
        "\n".join(
            [
                "from prepare import MAX_SEQ_LEN",
                f"DEPTH = {depth}",
                f"ASPECT_RATIO = {aspect_ratio}",
                f"HEAD_DIM = {head_dim}",
                f'WINDOW_PATTERN = "{window_pattern}"',
                f"DEVICE_BATCH_SIZE = {device_batch_size}",
                f"FINAL_EVAL_BATCH_SIZE = {device_batch_size}",
                f"TOTAL_BATCH_SIZE = {total_batch_size}",
                "tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN",
                "assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0",
                "class GPT:",
                "    def forward(self, idx, targets=None, reduction='mean'):",
                "        return 0",
                'print(f"val_bpb:          {1.0:.6f}")',
            ]
        )
        + "\n"
    )


def _tiered_train_py(score_by_time_budget: dict[int, float]) -> str:
    serialized_scores = json.dumps(
        {str(key): float(value) for key, value in sorted(score_by_time_budget.items())},
        sort_keys=True,
    )
    fallback = score_by_time_budget[max(score_by_time_budget)]
    return (
        "\n".join(
            [
                "from prepare import MAX_SEQ_LEN",
                "DEPTH = 4",
                "ASPECT_RATIO = 8",
                "HEAD_DIM = 16",
                'WINDOW_PATTERN = "SSSL"',
                "DEVICE_BATCH_SIZE = 1",
                "FINAL_EVAL_BATCH_SIZE = 1",
                "TOTAL_BATCH_SIZE = 2048",
                "tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN",
                "assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0",
                "class GPT:",
                "    def forward(self, idx, targets=None, reduction='mean'):",
                "        return 0",
                f"# tier_scores: {serialized_scores}",
                f"# val_bpb: {fallback:.6f}",
                f'print(f"val_bpb:          {fallback:.6f}")',
            ]
        )
        + "\n"
    )


class LocalPortTests(unittest.TestCase):
    def test_local_config_preset_loads(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        config = load_config(repo_root / "configs" / "ttt_discover_autoresearch_mlx_m4_24gb.yaml", repo_root=repo_root)
        self.assertEqual(config.execution_backend, "local")
        self.assertEqual(config.max_concurrent_evaluations, 1)
        self.assertEqual(config.groups_per_step, 1)
        self.assertEqual(config.samples_per_step, 2)
        self.assertEqual([tier.name for tier in config.evaluation_tiers or []], ["tier1_screen", "tier2_confirm", "tier3_full"])

    def test_local_smoke_config_preset_loads(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        config = load_config(repo_root / "configs" / "ttt_discover_autoresearch_mlx_m4_24gb_smoke.yaml", repo_root=repo_root)
        self.assertEqual(config.execution_backend, "local")
        self.assertEqual(config.max_concurrent_evaluations, 1)
        self.assertEqual(config.max_steps, 1)
        self.assertEqual(config.samples_per_step, 1)
        self.assertEqual(config.phase1_max_tokens, 12000)
        self.assertEqual(len(config.evaluation_tiers or []), 3)

    def test_local_config_can_disable_evaluation_tiers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config = TTTAutoResearchConfig(execution_backend="local", evaluation_tiers=[]).normalized(Path(tmpdir))
            self.assertEqual(config.evaluation_tiers, [])

    def test_rollout_prompt_prefers_schedule_tuning_over_geometry_changes(self) -> None:
        prompt = build_rollout_prompt(
            state_ctx="state",
            construction_section=CONSTRUCTION_SECTION,
            code_section=CODE_SECTION,
        )
        self.assertIn("already beat several deeper or reshaped variants", prompt)
        self.assertIn("Prefer schedule-only or optimizer-only edits before model-shape edits.", prompt)
        self.assertIn("change at most one major geometry knob", prompt)
        self.assertIn("all full attention under the same model size was consistently worse than baseline", prompt)

    def _write_tier_fixture_repo(self, root: Path, baseline_train: str) -> None:
        (root / "program.md").write_text("program", encoding="utf-8")
        (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 300\n", encoding="utf-8")
        (root / "train.py").write_text(baseline_train, encoding="utf-8")
        fixtures_dir = root / "tests" / "fixtures"
        fixtures_dir.mkdir(parents=True)
        fixture_src = Path(__file__).parent / "fixtures" / "fake_train_tiered.py"
        (fixtures_dir / "fake_train_tiered.py").write_text(fixture_src.read_text(encoding="utf-8"), encoding="utf-8")

    def _build_tiered_runner(self, root: Path) -> AutoResearchRunner:
        config = TTTAutoResearchConfig(
            execution_backend="local",
            timeout_sec=5,
            max_concurrent_evaluations=1,
            baseline_command_override=[sys.executable, "tests/fixtures/fake_train_tiered.py"],
            candidate_command_override=[sys.executable, "tests/fixtures/fake_train_tiered.py"],
        ).normalized(root)
        return AutoResearchRunner(root, config, Path(config.run_dir))

    def _bootstrap_with_baseline_tiers(self, runner: AutoResearchRunner) -> tuple[object, object]:
        bootstrap = runner.build_bootstrap(float("inf"))
        baseline_result = runner.run_baseline(bootstrap=bootstrap)
        bootstrap = runner.build_bootstrap(baseline_result.val_bpb or float("inf"))
        runner.ensure_baseline_tier_anchors(bootstrap, baseline_result)
        return runner.build_bootstrap(baseline_result.val_bpb or float("inf")), baseline_result

    def test_runner_persists_metrics_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(
                "\n".join(
                    [
                        "from prepare import MAX_SEQ_LEN",
                        "TOTAL_BATCH_SIZE = 2048",
                        "DEVICE_BATCH_SIZE = 1",
                        "tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN",
                        "assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0",
                        "class GPT:",
                        "    def forward(self, idx, targets=None, reduction='mean'):",
                        "        return 0",
                        "# val_bpb: 1.0",
                        "print(f\"val_bpb:          {1.0:.6f}\")",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            fixtures_dir = root / "tests" / "fixtures"
            fixtures_dir.mkdir(parents=True)
            fixture_src = Path(__file__).parent / "fixtures" / "fake_train.py"
            (fixtures_dir / "fake_train.py").write_text(fixture_src.read_text(encoding="utf-8"), encoding="utf-8")

            config = TTTAutoResearchConfig(
                execution_backend="local",
                timeout_sec=5,
                baseline_command_override=[sys.executable, "tests/fixtures/fake_train.py"],
            ).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            bootstrap = runner.build_bootstrap(1.0)
            result = runner.run_baseline(bootstrap=bootstrap)

            self.assertEqual(result.status, "success")
            self.assertAlmostEqual(result.val_bpb, 1.0)
            self.assertIsNotNone(result.metrics_path)
            metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(metrics["val_bpb"], 1.0)

    def test_runner_retries_local_memory_pressure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(
                "\n".join(
                    [
                        "from prepare import MAX_SEQ_LEN",
                        "TOTAL_BATCH_SIZE = 2048",
                        "DEVICE_BATCH_SIZE = 1",
                        "tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN",
                        "assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0",
                        "class GPT:",
                        "    def forward(self, idx, targets=None, reduction='mean'):",
                        "        return 0",
                        "print(f\"val_bpb:          {1.0:.6f}\")",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            fixtures_dir = root / "tests" / "fixtures"
            fixtures_dir.mkdir(parents=True)
            fixture_src = Path(__file__).parent / "fixtures" / "fake_train_retry.py"
            (fixtures_dir / "fake_train_retry.py").write_text(fixture_src.read_text(encoding="utf-8"), encoding="utf-8")

            config = TTTAutoResearchConfig(
                execution_backend="local",
                timeout_sec=5,
                baseline_command_override=[sys.executable, "tests/fixtures/fake_train_retry.py"],
            ).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            bootstrap = runner.build_bootstrap(1.0)

            with patch.dict(
                os.environ,
                {
                    "AUTORESEARCH_MLX_MEMORY_LIMIT_GB": "12",
                    "AUTORESEARCH_MLX_CACHE_LIMIT_GB": "1",
                    "AUTORESEARCH_MLX_EVAL_BATCH_SIZE": "64",
                    "AUTORESEARCH_EVAL_TOKENS": "1572864",
                    "AUTORESEARCH_LOCAL_OOM_MAX_RETRIES": "3",
                    "AUTORESEARCH_LOCAL_OOM_RETRY": "1",
                },
                clear=False,
            ):
                result = runner.run_baseline(bootstrap=bootstrap)

            self.assertEqual(result.status, "success")
            self.assertAlmostEqual(result.val_bpb, 0.9)
            metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
            self.assertTrue(metrics["local_retry_triggered"])
            self.assertEqual(metrics["local_retry_count"], 2)
            self.assertEqual(metrics["local_retry_final_settings"]["AUTORESEARCH_MLX_EVAL_BATCH_SIZE"], "32")

            retry_manifest = json.loads((result.workspace_path / "local_retry_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(retry_manifest["attempts"]), 2)
            self.assertEqual(retry_manifest["attempts"][0]["status"], "crash")
            self.assertEqual(retry_manifest["attempts"][1]["status"], "success")
            self.assertEqual(retry_manifest["attempts"][0]["settings"]["AUTORESEARCH_MLX_EVAL_BATCH_SIZE"], "64")
            self.assertEqual(retry_manifest["attempts"][1]["settings"]["AUTORESEARCH_MLX_EVAL_BATCH_SIZE"], "32")

    def test_runner_does_not_reuse_stale_metrics_on_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(
                "\n".join(
                    [
                        "from prepare import MAX_SEQ_LEN",
                        "TOTAL_BATCH_SIZE = 2048",
                        "DEVICE_BATCH_SIZE = 1",
                        "tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN",
                        "assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0",
                        "class GPT:",
                        "    def forward(self, idx, targets=None, reduction='mean'):",
                        "        return 0",
                        "print(f\"val_bpb:          {1.0:.6f}\")",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "metrics.json").write_text("{\"val_bpb\": 0.123}\n", encoding="utf-8")

            config = TTTAutoResearchConfig(
                execution_backend="local",
                timeout_sec=5,
                baseline_command_override=[sys.executable, "-c", "import sys; sys.stderr.write('NameError\\n'); sys.exit(1)"],
            ).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            bootstrap = runner.build_bootstrap(1.0)

            result = runner.run_baseline(bootstrap=bootstrap)

            self.assertEqual(result.status, "crash")
            self.assertIsNone(result.val_bpb)
            metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
            self.assertIsNone(metrics["val_bpb"])

    def test_baseline_tier_cache_is_created_and_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._write_tier_fixture_repo(
                root,
                _tiered_train_py({60: 1.02, 180: 0.96, 300: 0.91}),
            )
            runner = self._build_tiered_runner(root)
            bootstrap, baseline_result = self._bootstrap_with_baseline_tiers(runner)

            self.assertAlmostEqual(bootstrap.baseline_tier_anchors["tier1_screen"], 1.02)
            self.assertAlmostEqual(bootstrap.baseline_tier_anchors["tier2_confirm"], 0.96)

            tier1_invocations = (
                root
                / Path(runner.config.run_dir).relative_to(root)
                / "baseline"
                / "tiers"
                / "tier1_screen"
                / "workspace"
                / "tier_invocations.jsonl"
            )
            tier2_invocations = (
                root
                / Path(runner.config.run_dir).relative_to(root)
                / "baseline"
                / "tiers"
                / "tier2_confirm"
                / "workspace"
                / "tier_invocations.jsonl"
            )
            self.assertEqual(len(tier1_invocations.read_text(encoding="utf-8").strip().splitlines()), 1)
            self.assertEqual(len(tier2_invocations.read_text(encoding="utf-8").strip().splitlines()), 1)

            runner.ensure_baseline_tier_anchors(bootstrap, baseline_result)

            self.assertEqual(len(tier1_invocations.read_text(encoding="utf-8").strip().splitlines()), 1)
            self.assertEqual(len(tier2_invocations.read_text(encoding="utf-8").strip().splitlines()), 1)

    def test_runner_screens_candidate_at_tier1(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _tiered_train_py({60: 1.00, 180: 0.90, 300: 0.82})
            candidate_train = _tiered_train_py({60: 1.30, 180: 1.10, 300: 1.00})
            self._write_tier_fixture_repo(root, baseline_train)
            runner = self._build_tiered_runner(root)
            bootstrap, baseline_result = self._bootstrap_with_baseline_tiers(runner)

            candidate = PatchCandidate(
                summary="tier1-screen",
                rationale="screen at tier 1",
                train_py=candidate_train,
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )
            workspace = runner.prepare_candidate_workspace(candidate, step=1)
            result = runner.run_candidate(
                bootstrap=bootstrap,
                workspace=workspace,
                step=1,
                state_id="state-1",
                current_best_val_bpb=baseline_result.val_bpb or 0.82,
            )

            self.assertEqual(result.status, "screened_out")
            self.assertEqual(result.completed_tier, "tier1_screen")
            self.assertTrue(result.screened_out)
            self.assertEqual(len(result.tier_results or []), 1)
            metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
            self.assertTrue(metrics["screened_out"])
            self.assertEqual(metrics["completed_tier"], "tier1_screen")
            self.assertAlmostEqual(metrics["val_bpb"], 1.30)
            self.assertEqual(metrics["tier_results"][0]["time_budget_sec"], 60)
            self.assertEqual(metrics["tier_results"][0]["eval_tokens"], 262144)

    def test_runner_screens_candidate_at_tier2(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _tiered_train_py({60: 1.00, 180: 0.90, 300: 0.82})
            candidate_train = _tiered_train_py({60: 1.04, 180: 0.99, 300: 0.90})
            self._write_tier_fixture_repo(root, baseline_train)
            runner = self._build_tiered_runner(root)
            bootstrap, baseline_result = self._bootstrap_with_baseline_tiers(runner)

            candidate = PatchCandidate(
                summary="tier2-screen",
                rationale="screen at tier 2",
                train_py=candidate_train,
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )
            workspace = runner.prepare_candidate_workspace(candidate, step=1)
            result = runner.run_candidate(
                bootstrap=bootstrap,
                workspace=workspace,
                step=1,
                state_id="state-2",
                current_best_val_bpb=baseline_result.val_bpb or 0.82,
            )

            self.assertEqual(result.status, "screened_out")
            self.assertEqual(result.completed_tier, "tier2_confirm")
            self.assertTrue(result.screened_out)
            self.assertEqual(len(result.tier_results or []), 2)
            self.assertTrue(result.tier_results[0]["promoted"])
            self.assertFalse(result.tier_results[1]["promoted"])
            metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(metrics["completed_tier"], "tier2_confirm")
            self.assertAlmostEqual(metrics["val_bpb"], 0.99)

    def test_runner_reaches_tier3_and_only_full_tier_can_update_best(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _tiered_train_py({60: 1.10, 180: 1.40, 300: 1.50})
            self._write_tier_fixture_repo(root, baseline_train)
            runner = self._build_tiered_runner(root)
            bootstrap, baseline_result = self._bootstrap_with_baseline_tiers(runner)
            runner.initialize_best_from_baseline(baseline_result, baseline_train)

            screened_candidate = PatchCandidate(
                summary="screened",
                rationale="passes tier 1, fails tier 2",
                train_py=_tiered_train_py({60: 1.00, 180: 1.49, 300: 1.30}),
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )
            screened_workspace = runner.prepare_candidate_workspace(screened_candidate, step=1)
            screened_result = runner.run_candidate(
                bootstrap=bootstrap,
                workspace=screened_workspace,
                step=1,
                state_id="state-screened",
                current_best_val_bpb=baseline_result.val_bpb or 1.50,
            )
            self.assertFalse(
                runner.update_best(
                    train_py_text=screened_candidate.train_py,
                    result=screened_result,
                    summary=screened_candidate.summary,
                    rationale=screened_candidate.rationale,
                )
            )
            self.assertAlmostEqual(runner.read_best_val_bpb() or 0.0, baseline_result.val_bpb or 1.50)

            winning_candidate = PatchCandidate(
                summary="winner",
                rationale="reaches full tier",
                train_py=_tiered_train_py({60: 1.00, 180: 1.35, 300: 1.20}),
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )
            winning_workspace = runner.prepare_candidate_workspace(winning_candidate, step=2)
            winning_result = runner.run_candidate(
                bootstrap=bootstrap,
                workspace=winning_workspace,
                step=2,
                state_id="state-winner",
                current_best_val_bpb=baseline_result.val_bpb or 1.50,
            )
            self.assertEqual(winning_result.status, "success")
            self.assertEqual(winning_result.completed_tier, "tier3_full")
            self.assertFalse(winning_result.screened_out)
            self.assertEqual(len(winning_result.tier_results or []), 3)
            self.assertTrue(
                runner.update_best(
                    train_py_text=winning_candidate.train_py,
                    result=winning_result,
                    summary=winning_candidate.summary,
                    rationale=winning_candidate.rationale,
                )
            )
            self.assertAlmostEqual(runner.read_best_val_bpb() or 0.0, 1.20)

    def test_preflight_rejects_oversized_local_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _guardrail_train_py(depth=8)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(baseline_train, encoding="utf-8")

            config = TTTAutoResearchConfig(execution_backend="local", timeout_sec=5).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            candidate = PatchCandidate(
                summary="oversized",
                rationale="test oversized candidate",
                train_py=_guardrail_train_py(depth=64),
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )

            workspace = runner.prepare_candidate_workspace(candidate, step=1)
            preflight = runner.preflight_candidate(
                workspace,
                candidate,
                reference_train_py=baseline_train,
            )

            self.assertFalse(preflight.ok)
            self.assertEqual(preflight.stage, "search_guardrails")
            self.assertIn("model-capacity proxy", preflight.reason)

    def test_preflight_rejects_full_attention_growth_that_is_too_large(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _guardrail_train_py(depth=4, window_pattern="SSSL", total_batch_size=2048)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(baseline_train, encoding="utf-8")

            config = TTTAutoResearchConfig(execution_backend="local", timeout_sec=5).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            candidate = PatchCandidate(
                summary="full-attention-growth",
                rationale="test full-attention growth candidate",
                train_py=_guardrail_train_py(depth=6, window_pattern="L", total_batch_size=2048),
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )

            workspace = runner.prepare_candidate_workspace(candidate, step=1)
            preflight = runner.preflight_candidate(
                workspace,
                candidate,
                reference_train_py=baseline_train,
            )

            self.assertFalse(preflight.ok)
            self.assertEqual(preflight.stage, "search_guardrails")
            self.assertIn("full-attention footprint", preflight.reason)

    def test_preflight_allows_partial_window_expansion_without_extra_geometry_growth(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _guardrail_train_py(depth=4, window_pattern="SSSL", total_batch_size=2048)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(baseline_train, encoding="utf-8")

            config = TTTAutoResearchConfig(execution_backend="local", timeout_sec=5).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            candidate = PatchCandidate(
                summary="window-only",
                rationale="test moderate window change candidate",
                train_py=_guardrail_train_py(depth=4, window_pattern="SSLL", total_batch_size=2048),
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )

            workspace = runner.prepare_candidate_workspace(candidate, step=1)
            preflight = runner.preflight_candidate(
                workspace,
                candidate,
                reference_train_py=baseline_train,
            )

            self.assertTrue(preflight.ok)

    def test_preflight_rejects_anchored_full_attention_flip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _guardrail_train_py(depth=4, window_pattern="SSSL", total_batch_size=2048)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(baseline_train, encoding="utf-8")

            config = TTTAutoResearchConfig(execution_backend="local", timeout_sec=5).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            candidate = PatchCandidate(
                summary="all-full-attention",
                rationale="test anchored full-attention flip",
                train_py=_guardrail_train_py(depth=4, window_pattern="L", total_batch_size=2048),
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )

            workspace = runner.prepare_candidate_workspace(candidate, step=1)
            preflight = runner.preflight_candidate(
                workspace,
                candidate,
                reference_train_py=baseline_train,
                anchor_train_py=baseline_train,
            )

            self.assertFalse(preflight.ok)
            self.assertEqual(preflight.stage, "search_guardrails")
            self.assertEqual(preflight.details["reference_kind"], "anchor")
            self.assertIn("anchored local full-attention footprint", preflight.reason)

    def test_preflight_rejects_parent_drift_against_anchored_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _guardrail_train_py(depth=4, aspect_ratio=8)
            parent_train = _guardrail_train_py(depth=8, aspect_ratio=8)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(baseline_train, encoding="utf-8")

            config = TTTAutoResearchConfig(execution_backend="local", timeout_sec=5).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            candidate = PatchCandidate(
                summary="parent-drift",
                rationale="test anchored baseline guardrail",
                train_py=_guardrail_train_py(depth=8, aspect_ratio=12),
                candidate_format="test",
                patch_block_count=1,
                lines_changed=1,
            )

            workspace = runner.prepare_candidate_workspace(candidate, step=1)
            preflight = runner.preflight_candidate(
                workspace,
                candidate,
                reference_train_py=parent_train,
                anchor_train_py=baseline_train,
            )

            self.assertFalse(preflight.ok)
            self.assertEqual(preflight.stage, "search_guardrails")
            self.assertEqual(preflight.details["reference_kind"], "anchor")
            self.assertIn("anchored local", preflight.reason)

    def test_reward_records_preflight_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _guardrail_train_py(depth=8)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(baseline_train, encoding="utf-8")

            config = TTTAutoResearchConfig(
                execution_backend="local",
                timeout_sec=5,
                max_concurrent_evaluations=1,
                candidate_command_override=[sys.executable, "-c", "raise SystemExit('candidate should not run')"],
            ).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            bootstrap = runner.build_bootstrap(1.0)
            AutoResearchRewardEvaluator.configure(bootstrap, runner)
            evaluator = AutoResearchRewardEvaluator(
                problem_type="autoresearch",
                log_dir=str(root / "logs"),
                eval_timeout=5,
                num_cpus_per_task=0,
            )

            class _State:
                def __init__(self, current_train_py: str) -> None:
                    self.id = "state-1"
                    self.timestep = 0
                    self.current_train_py = current_train_py
                    self.current_best_val_bpb = 1.0

                @staticmethod
                def to_prompt(*_args, **_kwargs) -> str:
                    return "state"

                def to_dict(self) -> dict[str, object]:
                    return {
                        "id": self.id,
                        "timestep": self.timestep,
                        "current_best_val_bpb": self.current_best_val_bpb,
                    }

            patch_text = (
                "<search>\nDEPTH = 8\n</search>\n"
                "<replace>\nDEPTH = 64\n</replace>\n"
            )
            payload = evaluator.get_reward(patch_text, _State(baseline_train))

            self.assertEqual(payload["metrics"]["candidate_status"], "preflight_rejected")
            self.assertEqual(payload["reward"], 0.0)

            history = (Path(config.run_dir) / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(history), 1)
            history_entry = json.loads(history[0])
            self.assertEqual(history_entry["status"], "preflight_rejected")
            self.assertEqual(history_entry["failure_stage"], "preflight")

    def test_reward_preflight_uses_bootstrap_baseline_anchor(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _guardrail_train_py(depth=4, aspect_ratio=8)
            parent_train = _guardrail_train_py(depth=8, aspect_ratio=8)
            (root / "program.md").write_text("program", encoding="utf-8")
            (root / "prepare.py").write_text("MAX_SEQ_LEN = 2048\nTIME_BUDGET = 1\n", encoding="utf-8")
            (root / "train.py").write_text(baseline_train, encoding="utf-8")

            config = TTTAutoResearchConfig(
                execution_backend="local",
                timeout_sec=5,
                max_concurrent_evaluations=1,
                candidate_command_override=[sys.executable, "-c", "raise SystemExit('candidate should not run')"],
            ).normalized(root)
            runner = AutoResearchRunner(root, config, Path(config.run_dir))
            bootstrap = runner.build_bootstrap(1.0)
            AutoResearchRewardEvaluator.configure(bootstrap, runner)
            evaluator = AutoResearchRewardEvaluator(
                problem_type="autoresearch",
                log_dir=str(root / "logs"),
                eval_timeout=5,
                num_cpus_per_task=0,
            )

            class _State:
                def __init__(self, current_train_py: str) -> None:
                    self.id = "state-1"
                    self.timestep = 0
                    self.current_train_py = current_train_py
                    self.current_best_val_bpb = 1.0

                @staticmethod
                def to_prompt(*_args, **_kwargs) -> str:
                    return "state"

                def to_dict(self) -> dict[str, object]:
                    return {
                        "id": self.id,
                        "timestep": self.timestep,
                        "current_best_val_bpb": self.current_best_val_bpb,
                    }

            patch_text = (
                "<search>\nASPECT_RATIO = 8\n</search>\n"
                "<replace>\nASPECT_RATIO = 12\n</replace>\n"
            )
            payload = evaluator.get_reward(patch_text, _State(parent_train))

            self.assertEqual(payload["metrics"]["candidate_status"], "preflight_rejected")
            history = (Path(config.run_dir) / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(history), 1)
            history_entry = json.loads(history[0])
            self.assertEqual(history_entry["status"], "preflight_rejected")
            self.assertIn("anchored local", history_entry["failure_reason"])

    def test_reward_records_tiered_screenout_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline_train = _tiered_train_py({60: 1.00, 180: 0.90, 300: 0.82})
            self._write_tier_fixture_repo(root, baseline_train)
            runner = self._build_tiered_runner(root)
            bootstrap, baseline_result = self._bootstrap_with_baseline_tiers(runner)
            AutoResearchRewardEvaluator.configure(bootstrap, runner)
            evaluator = AutoResearchRewardEvaluator(
                problem_type="autoresearch",
                log_dir=str(root / "logs"),
                eval_timeout=5,
                num_cpus_per_task=0,
            )

            class _State:
                def __init__(self, current_train_py: str, current_best_val_bpb: float) -> None:
                    self.id = "state-tiered"
                    self.timestep = 0
                    self.current_train_py = current_train_py
                    self.current_best_val_bpb = current_best_val_bpb

                @staticmethod
                def to_prompt(*_args, **_kwargs) -> str:
                    return "state"

                def to_dict(self) -> dict[str, object]:
                    return {
                        "id": self.id,
                        "timestep": self.timestep,
                        "current_best_val_bpb": self.current_best_val_bpb,
                    }

            original_scores = json.dumps({"60": 1.0, "180": 0.9, "300": 0.82}, sort_keys=True)
            candidate_scores = json.dumps({"60": 1.04, "180": 0.99, "300": 0.9}, sort_keys=True)
            patch_text = (
                f"<search>\n# tier_scores: {original_scores}\n</search>\n"
                f"<replace>\n# tier_scores: {candidate_scores}\n</replace>\n"
            )
            payload = evaluator.get_reward(
                patch_text,
                _State(baseline_train, baseline_result.val_bpb or 0.82),
            )

            self.assertEqual(payload["metrics"]["candidate_status"], "screened_out")
            self.assertFalse(payload["metrics"]["state_transition_allowed"])
            self.assertEqual(payload["metrics"]["completed_tier"], "tier2_confirm")
            self.assertEqual(len(payload["metrics"]["tier_results"]), 2)

            history = (Path(runner.config.run_dir) / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(history), 1)
            history_entry = json.loads(history[0])
            self.assertEqual(history_entry["status"], "screened_out")
            self.assertTrue(history_entry["screened_out"])
            self.assertEqual(history_entry["completed_tier"], "tier2_confirm")
            self.assertEqual(len(history_entry["tier_results"]), 2)

    def test_cli_wires_local_backend_without_real_discover(self) -> None:
        fake_root = types.ModuleType("ttt_discover")
        fake_rl = types.ModuleType("ttt_discover.rl")
        fake_rl_train = types.ModuleType("ttt_discover.rl.train")
        fake_rl_types = types.ModuleType("ttt_discover.rl.types")
        fake_utils = types.ModuleType("ttt_discover.tinker_utils")
        fake_logtree = types.ModuleType("ttt_discover.tinker_utils.logtree")
        fake_dataset_builder = types.ModuleType("ttt_discover.tinker_utils.dataset_builder")
        fake_tinker = types.ModuleType("tinker")
        captured: dict[str, object] = {}

        class FakeModelInput:
            @staticmethod
            def empty():
                return {"empty": True}

        class FakeStepResult:
            def __init__(self, reward, episode_done, next_observation, next_stop_condition, metrics):
                self.reward = reward
                self.episode_done = episode_done
                self.next_observation = next_observation
                self.next_stop_condition = next_stop_condition
                self.metrics = metrics

        class FakeRLConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class FakeDatasetConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
                captured["dataset_config"] = kwargs

        def fake_get_single_problem_dataset_builder(config):
            async def builder():
                captured["dataset_builder_called"] = True
                return {"dataset_config": config}

            return builder

        async def fake_discover_main(cfg):
            captured["rl_config"] = cfg.__dict__.copy()
            await cfg.dataset_builder()

        fake_rl_train.Config = FakeRLConfig
        fake_rl_train.main = fake_discover_main
        fake_rl_types.StepResult = FakeStepResult
        fake_dataset_builder.DatasetConfig = FakeDatasetConfig
        fake_dataset_builder.get_single_problem_dataset_builder = fake_get_single_problem_dataset_builder
        fake_logtree.log_text = lambda *_args, **_kwargs: None
        fake_utils.logtree = fake_logtree
        fake_tinker.ModelInput = FakeModelInput

        module_names = (
            "tinker",
            "ttt_discover",
            "ttt_discover.rl",
            "ttt_discover.rl.train",
            "ttt_discover.rl.types",
            "ttt_discover.tinker_utils",
            "ttt_discover.tinker_utils.logtree",
            "ttt_discover.tinker_utils.dataset_builder",
        )
        previous_modules = {name: sys.modules.get(name) for name in module_names}
        sys.modules["tinker"] = fake_tinker
        sys.modules["ttt_discover"] = fake_root
        sys.modules["ttt_discover.rl"] = fake_rl
        sys.modules["ttt_discover.rl.train"] = fake_rl_train
        sys.modules["ttt_discover.rl.types"] = fake_rl_types
        sys.modules["ttt_discover.tinker_utils"] = fake_utils
        sys.modules["ttt_discover.tinker_utils.logtree"] = fake_logtree
        sys.modules["ttt_discover.tinker_utils.dataset_builder"] = fake_dataset_builder

        cli = None
        try:
            cli = importlib.import_module("ttt_autoresearch.cli")

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                run_dir = tmp_path / "runs" / "cli-test"
                config_path = tmp_path / "config.yaml"
                config_path.write_text(
                    "\n".join(
                        [
                            "model_name: openai/gpt-oss-120b",
                            "renderer_name: gpt_oss_high_reasoning",
                            "execution_backend: local",
                            f"run_dir: {run_dir}",
                            "max_steps: 1",
                            "groups_per_step: 1",
                            "samples_per_step: 1",
                            "max_concurrent_evaluations: 1",
                            "baseline_command_override:",
                            f"  - {sys.executable}",
                            "  - tests/fixtures/fake_train.py",
                            "candidate_command_override:",
                            f"  - {sys.executable}",
                            "  - tests/fixtures/fake_train.py",
                            "wandb_project: null",
                        ]
                    )
                    + "\n",
                    encoding="utf-8",
                )

                exit_code = cli.main(["--config", str(config_path)])
                self.assertEqual(exit_code, 0)
                self.assertTrue((run_dir / "baseline.json").exists())
                self.assertTrue((run_dir / "baseline_tiers.json").exists())
                self.assertTrue((run_dir / "best" / "metrics.json").exists())
                self.assertTrue((run_dir / "resolved_config.json").exists())
                self.assertTrue(captured.get("dataset_builder_called"))
                self.assertEqual(captured["dataset_config"]["batch_size"], 1)
                self.assertEqual(captured["dataset_config"]["group_size"], 1)
                self.assertEqual(captured["rl_config"]["num_epochs"], 1)
                self.assertEqual(captured["rl_config"]["phase1_max_tokens"], 26000)
        finally:
            if cli is not None:
                sys.modules.pop("ttt_autoresearch.cli", None)
            sys.modules.pop("ttt_autoresearch.env", None)
            sys.modules.pop("ttt_autoresearch.reward", None)
            for name, previous in previous_modules.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous


if __name__ == "__main__":
    unittest.main()
