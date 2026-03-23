from __future__ import annotations

import ast
import builtins
from dataclasses import asdict, dataclass
import difflib
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from typing import Any

from ttt_autoresearch.config import BootstrapContext, EvaluationTierConfig, TTTAutoResearchConfig
from ttt_autoresearch.hyperbolic import HyperbolicPool
from ttt_autoresearch.runpod import RunPodPool


VAL_BPB_RE = re.compile(r"^val_bpb:\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", re.MULTILINE)
SEARCH_REPLACE_BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE",
    re.DOTALL,
)
TAG_PATCH_BLOCK_RE = re.compile(
    r"<search>\s*\n?(.*?)\n?\s*</search>\s*<replace>\s*\n?(.*?)\n?\s*</replace>",
    re.DOTALL | re.IGNORECASE,
)
GPT_OSS_ANALYSIS_MARKER = "<|channel|>analysis<|message|>"
GPT_OSS_FINAL_MARKER = "<|channel|>final<|message|>"
KIMI_THINK_OPEN = "<think>"
KIMI_THINK_CLOSE = "</think>"
VAL_BPB_PRINT_RE = re.compile(r"print\(\s*f?[\"']val_bpb:\s*", re.MULTILINE)
FORWARD_WITH_REDUCTION_RE = re.compile(r"def\s+forward\s*\([^)]*\breduction\s*=", re.MULTILINE)
_KNOWN_PREPARE_CONSTANTS = {"MAX_SEQ_LEN": 2048}
_SEARCH_GUARDRAIL_INT_NAMES = {
    "ASPECT_RATIO",
    "DEPTH",
    "DEVICE_BATCH_SIZE",
    "FINAL_EVAL_BATCH_SIZE",
    "HEAD_DIM",
    "TOTAL_BATCH_SIZE",
}
_SEARCH_GUARDRAIL_STR_NAMES = {"WINDOW_PATTERN"}
_CURRENT_SEARCH_GUARDRAIL_LIMITS = {
    "capacity_proxy": 4,
    "activation_proxy": 3,
    "global_attention_proxy": 6,
    "device_batch_size": 2,
}
_ANCHOR_SEARCH_GUARDRAIL_LIMITS = {
    "capacity_proxy": 3,
    "activation_proxy": 2,
    "global_attention_proxy": 3,
    "device_batch_size": 1,
}
_LOCAL_MEMORY_FAILURE_PATTERNS = (
    "metal::malloc",
    "out of memory",
    "maximum allowed buffer size",
    "memory limit",
    "failed to allocate",
    "resource exhausted",
    "mps backend out of memory",
)


@dataclass(slots=True)
class PatchCandidate:
    summary: str
    rationale: str
    train_py: str
    candidate_format: str
    patch_block_count: int
    lines_changed: int


@dataclass(slots=True)
class PreflightResult:
    ok: bool
    stage: str
    reason: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stage": self.stage,
            "reason": self.reason,
            "details": self.details,
        }


@dataclass(slots=True)
class RunResult:
    status: str
    val_bpb: float | None
    stdout_path: Path
    stderr_path: Path
    elapsed_sec: float
    workspace_path: Path
    metrics_path: Path | None
    command: list[str]
    returncode: int | None
    tier_results: list[dict[str, Any]] | None = None
    completed_tier: str | None = None
    screened_out: bool = False
    screened_out_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stdout_path"] = str(self.stdout_path)
        data["stderr_path"] = str(self.stderr_path)
        data["workspace_path"] = str(self.workspace_path)
        data["metrics_path"] = str(self.metrics_path) if self.metrics_path else None
        if self.tier_results is None:
            data["tier_results"] = []
        else:
            data["tier_results"] = [
                {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in tier_result.items()
                }
                for tier_result in self.tier_results
            ]
        return data


def parse_patch_candidate(candidate_json: str) -> PatchCandidate:
    return parse_patch_candidate_for_state(candidate_json, "")


def parse_patch_candidate_for_state(candidate_json: str, current_train_py: str) -> PatchCandidate:
    stripped = extract_patch_payload(candidate_json).strip()
    if not stripped:
        raise ValueError("Candidate must not be empty.")

    updated_train_py, patch_block_count, extracted, parser_name = apply_search_replace_patch(stripped, current_train_py)
    lines_changed = count_lines_changed(current_train_py, updated_train_py)
    if lines_changed == 0:
        raise ValueError("Patch did not change train.py.")
    candidate_format = parser_name
    if extracted:
        candidate_format = f"{candidate_format}_extracted"
    return PatchCandidate(
        summary=f"{parser_name}_candidate",
        rationale="model returned patch edits",
        train_py=updated_train_py,
        candidate_format=candidate_format,
        patch_block_count=patch_block_count,
        lines_changed=lines_changed,
    )


def extract_patch_payload(candidate_text: str) -> str:
    if GPT_OSS_FINAL_MARKER in candidate_text:
        final_text = candidate_text.split(GPT_OSS_FINAL_MARKER, 1)[1].strip()
        if final_text:
            return final_text
    if KIMI_THINK_OPEN in candidate_text and KIMI_THINK_CLOSE in candidate_text:
        final_text = candidate_text.split(KIMI_THINK_CLOSE, 1)[1].strip()
        if final_text:
            return final_text
    return candidate_text


def apply_search_replace_patch(patch_text: str, current_train_py: str) -> tuple[str, int, bool, str]:
    parser_name = "search_replace_patch"
    blocks = list(TAG_PATCH_BLOCK_RE.finditer(patch_text))
    if blocks:
        parser_name = "tag_patch"
    else:
        blocks = list(SEARCH_REPLACE_BLOCK_RE.finditer(patch_text))
    if not blocks:
        raise ValueError("Candidate must contain one or more valid patch blocks.")

    updated = current_train_py
    for match in blocks:
        search_text = match.group(1)
        replace_text = match.group(2)
        if not search_text:
            raise ValueError("SEARCH block must not be empty.")
        occurrences = updated.count(search_text)
        if occurrences == 0:
            raise ValueError("SEARCH block did not match the current train.py.")
        if occurrences > 1:
            raise ValueError("SEARCH block matched multiple locations. Make the patch more specific.")
        updated = updated.replace(search_text, replace_text, 1)

    extracted = _has_non_block_wrapper_text(patch_text, blocks)
    return updated, len(blocks), extracted, parser_name


def count_lines_changed(previous_text: str, updated_text: str) -> int:
    changed = 0
    for line in difflib.unified_diff(
        previous_text.splitlines(),
        updated_text.splitlines(),
        lineterm="",
    ):
        if line.startswith(("---", "+++", "@@")):
            continue
        if line.startswith(("+", "-")):
            changed += 1
    return changed


def parse_val_bpb(stdout: str) -> float | None:
    match = VAL_BPB_RE.search(stdout)
    if not match:
        return None
    return float(match.group(1))


def _env_int(env: dict[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw in {None, ""}:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(env: dict[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw in {None, ""}:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _format_env_value(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:g}"


def _looks_like_local_memory_failure(stdout: str, stderr: str, returncode: int | None) -> bool:
    text = f"{stdout}\n{stderr}".lower()
    if any(pattern in text for pattern in _LOCAL_MEMORY_FAILURE_PATTERNS):
        return True
    return returncode in {-9, 137}


def _build_local_retry_settings(env: dict[str, str]) -> list[dict[str, int | float]]:
    retry_enabled = env.get("AUTORESEARCH_LOCAL_OOM_RETRY", "1").strip().lower()
    if retry_enabled in {"0", "false", "no", "off"}:
        return [
            {
                "AUTORESEARCH_MLX_EVAL_BATCH_SIZE": max(1, _env_int(env, "AUTORESEARCH_MLX_EVAL_BATCH_SIZE", 64)),
                "AUTORESEARCH_MLX_MEMORY_LIMIT_GB": max(0.0, _env_float(env, "AUTORESEARCH_MLX_MEMORY_LIMIT_GB", 12.0)),
                "AUTORESEARCH_MLX_CACHE_LIMIT_GB": max(0.0, _env_float(env, "AUTORESEARCH_MLX_CACHE_LIMIT_GB", 1.0)),
                "AUTORESEARCH_EVAL_TOKENS": max(1, _env_int(env, "AUTORESEARCH_EVAL_TOKENS", 1572864)),
            }
        ]

    max_retries = max(0, _env_int(env, "AUTORESEARCH_LOCAL_OOM_MAX_RETRIES", 3))
    current = {
        "AUTORESEARCH_MLX_EVAL_BATCH_SIZE": max(1, _env_int(env, "AUTORESEARCH_MLX_EVAL_BATCH_SIZE", 64)),
        "AUTORESEARCH_MLX_MEMORY_LIMIT_GB": max(0.0, _env_float(env, "AUTORESEARCH_MLX_MEMORY_LIMIT_GB", 12.0)),
        "AUTORESEARCH_MLX_CACHE_LIMIT_GB": max(0.0, _env_float(env, "AUTORESEARCH_MLX_CACHE_LIMIT_GB", 1.0)),
        "AUTORESEARCH_EVAL_TOKENS": max(1, _env_int(env, "AUTORESEARCH_EVAL_TOKENS", 1572864)),
    }
    attempts = [current.copy()]
    for retry_index in range(1, max_retries + 1):
        next_settings = attempts[-1].copy()
        next_settings["AUTORESEARCH_MLX_EVAL_BATCH_SIZE"] = max(
            1,
            int(next_settings["AUTORESEARCH_MLX_EVAL_BATCH_SIZE"]) // 2,
        )
        next_settings["AUTORESEARCH_MLX_CACHE_LIMIT_GB"] = min(
            float(next_settings["AUTORESEARCH_MLX_CACHE_LIMIT_GB"]),
            0.5,
        )
        if retry_index >= 2:
            next_settings["AUTORESEARCH_MLX_MEMORY_LIMIT_GB"] = min(
                float(next_settings["AUTORESEARCH_MLX_MEMORY_LIMIT_GB"]),
                10.0,
            )
            next_settings["AUTORESEARCH_EVAL_TOKENS"] = min(
                int(next_settings["AUTORESEARCH_EVAL_TOKENS"]),
                1048576,
            )
        if retry_index >= 3:
            next_settings["AUTORESEARCH_MLX_MEMORY_LIMIT_GB"] = min(
                float(next_settings["AUTORESEARCH_MLX_MEMORY_LIMIT_GB"]),
                8.0,
            )
            next_settings["AUTORESEARCH_MLX_CACHE_LIMIT_GB"] = min(
                float(next_settings["AUTORESEARCH_MLX_CACHE_LIMIT_GB"]),
                0.25,
            )
            next_settings["AUTORESEARCH_EVAL_TOKENS"] = min(
                int(next_settings["AUTORESEARCH_EVAL_TOKENS"]),
                786432,
            )
        if next_settings == attempts[-1]:
            break
        attempts.append(next_settings)
    return attempts


class AutoResearchRunner:
    def __init__(self, repo_root: Path, config: TTTAutoResearchConfig, run_dir: Path) -> None:
        self.repo_root = repo_root
        self.config = config
        self.run_dir = run_dir
        self._hyperbolic_pool: HyperbolicPool | None = None
        self._runpod_pool: RunPodPool | None = None
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "baseline").mkdir(exist_ok=True)
        (self.run_dir / "candidates").mkdir(exist_ok=True)
        (self.run_dir / "best").mkdir(exist_ok=True)

    def build_bootstrap(self, baseline_val_bpb: float) -> BootstrapContext:
        program_text = (self.repo_root / "program.md").read_text(encoding="utf-8")
        baseline_train_py = self._load_baseline_train_py()
        return BootstrapContext(
            repo_root=self.repo_root,
            run_dir=self.run_dir,
            config=self.config,
            program_text=program_text,
            baseline_train_py=baseline_train_py,
            baseline_val_bpb=baseline_val_bpb,
            baseline_tier_anchors=self.read_baseline_tier_anchors(),
        )

    def load_existing_baseline_result(self) -> RunResult | None:
        baseline_path = self.run_dir / "baseline.json"
        if not baseline_path.exists():
            return None
        try:
            payload = json.loads(baseline_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        try:
            return RunResult(
                status=str(payload["status"]),
                val_bpb=float(payload["val_bpb"]) if payload.get("val_bpb") is not None else None,
                stdout_path=Path(payload["stdout_path"]),
                stderr_path=Path(payload["stderr_path"]),
                elapsed_sec=float(payload["elapsed_sec"]),
                workspace_path=Path(payload["workspace_path"]),
                metrics_path=Path(payload["metrics_path"]) if payload.get("metrics_path") else None,
                command=[str(part) for part in payload.get("command", [])],
                returncode=int(payload["returncode"]) if payload.get("returncode") is not None else None,
                tier_results=list(payload.get("tier_results", [])),
                completed_tier=payload.get("completed_tier"),
                screened_out=bool(payload.get("screened_out", False)),
                screened_out_reason=payload.get("screened_out_reason"),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def run_baseline(self, bootstrap: BootstrapContext | None = None) -> RunResult:
        workspace = self.run_dir / "baseline" / "workspace"
        self._copy_repo(workspace)
        (self.run_dir / "baseline" / "train.py").write_text((workspace / "train.py").read_text(encoding="utf-8"), encoding="utf-8")
        result = self._execute_workspace(
            workspace=workspace,
            command_template=self.config.baseline_command_override,
            bootstrap=bootstrap,
            label="baseline",
        )
        self._write_json(self.run_dir / "baseline.json", result.to_dict())
        return result

    def read_baseline_tier_anchors(self) -> dict[str, float]:
        summary_path = self.run_dir / "baseline_tiers.json"
        if not summary_path.exists():
            return {}
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        tiers = payload.get("tiers")
        if not isinstance(tiers, dict):
            return {}
        anchors: dict[str, float] = {}
        for name, details in tiers.items():
            if not isinstance(details, dict):
                continue
            value = details.get("val_bpb")
            if value is None:
                continue
            try:
                anchors[str(name)] = float(value)
            except (TypeError, ValueError):
                continue
        return anchors

    def ensure_baseline_tier_anchors(self, bootstrap: BootstrapContext, baseline_result: RunResult) -> dict[str, float]:
        tiers = [tier for tier in (self.config.evaluation_tiers or []) if tier.gate_reference == "baseline"]
        if not tiers:
            return {}
        summary_path = self.run_dir / "baseline_tiers.json"
        try:
            existing_payload = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        except json.JSONDecodeError:
            existing_payload = {}
        existing_tiers = existing_payload.get("tiers") if isinstance(existing_payload.get("tiers"), dict) else {}

        summary_payload: dict[str, Any] = {
            "baseline": baseline_result.to_dict(),
            "tiers": {},
        }
        for tier in tiers:
            cached = existing_tiers.get(tier.name) if isinstance(existing_tiers, dict) else None
            if isinstance(cached, dict) and cached.get("status") == "success" and cached.get("val_bpb") is not None:
                summary_payload["tiers"][tier.name] = cached
                continue
            tier_result = self._run_baseline_tier(bootstrap, tier)
            if tier_result.val_bpb is None:
                raise RuntimeError(f"Baseline tier {tier.name} failed with status={tier_result.status}.")
            summary_payload["tiers"][tier.name] = {
                **tier_result.to_dict(),
                "time_budget_sec": tier.time_budget_sec,
                "eval_tokens": tier.eval_tokens,
                "promotion_margin_bpb": tier.promotion_margin_bpb,
                "gate_reference": tier.gate_reference,
            }
        self._write_json(summary_path, summary_payload)
        return {
            name: float(details["val_bpb"])
            for name, details in summary_payload["tiers"].items()
            if isinstance(details, dict) and details.get("val_bpb") is not None
        }

    def prepare_candidate_workspace(
        self,
        candidate: PatchCandidate,
        step: int,
        *,
        prefix: str = "candidate",
    ) -> Path:
        workspace = self.run_dir / "candidates" / f"{step:04d}_{prefix}_{uuid.uuid4().hex[:8]}"
        self._copy_repo(workspace)
        (workspace / "train.py").write_text(candidate.train_py, encoding="utf-8")
        (workspace / "applied_train.py").write_text(candidate.train_py, encoding="utf-8")
        return workspace

    def preflight_candidate(
        self,
        workspace: Path,
        candidate: PatchCandidate,
        *,
        reference_train_py: str | None = None,
        anchor_train_py: str | None = None,
    ) -> PreflightResult:
        train_path = workspace / "train.py"
        source = train_path.read_text(encoding="utf-8")
        try:
            module = ast.parse(source, filename=str(train_path))
        except SyntaxError as exc:
            return PreflightResult(
                ok=False,
                stage="syntax",
                reason="train.py does not parse as Python",
                details={
                    "lineno": exc.lineno,
                    "offset": exc.offset,
                    "text": exc.text,
                    "message": exc.msg,
                },
            )

        if not VAL_BPB_PRINT_RE.search(source):
            return PreflightResult(
                ok=False,
                stage="summary_output",
                reason="train.py no longer prints a final val_bpb summary line.",
                details={"required_pattern": "print(... val_bpb: ...)"},
            )

        if not FORWARD_WITH_REDUCTION_RE.search(source):
            return PreflightResult(
                ok=False,
                stage="forward_signature",
                reason="train.py no longer defines a forward(...) with a reduction parameter.",
                details={"required_pattern": "def forward(... reduction=...)"},
            )

        divisibility = _check_batch_divisibility(module)
        if not divisibility.ok:
            return divisibility

        guardrails = _check_search_guardrails(
            source,
            reference_train_py,
            anchor_train_py=anchor_train_py,
        )
        if not guardrails.ok:
            return guardrails

        compiled = subprocess.run(
            [sys.executable, "-m", "py_compile", str(train_path)],
            cwd=workspace,
            text=True,
            capture_output=True,
            check=False,
        )
        if compiled.returncode != 0:
            return PreflightResult(
                ok=False,
                stage="py_compile",
                reason="python -m py_compile failed.",
                details={"stdout": compiled.stdout, "stderr": compiled.stderr},
            )

        return PreflightResult(
            ok=True,
            stage="ok",
            reason="Preflight checks passed.",
            details={
                **divisibility.details,
                "search_guardrails": guardrails.details,
            },
        )

    def run_candidate(
        self,
        bootstrap: BootstrapContext,
        workspace: Path,
        step: int,
        state_id: str,
        current_best_val_bpb: float,
        gpu_device: str | None = None,
    ) -> RunResult:
        if self.config.evaluation_tiers:
            return self._run_candidate_with_tiers(
                bootstrap=bootstrap,
                workspace=workspace,
                step=step,
                state_id=state_id,
                current_best_val_bpb=current_best_val_bpb,
                gpu_device=gpu_device,
            )
        return self._execute_workspace(
            workspace=workspace,
            command_template=self.config.candidate_command_override,
            bootstrap=bootstrap,
            label=f"candidate-{step:04d}",
            state_id=state_id,
            gpu_device=gpu_device,
        )

    def create_candidate_artifact_dir(self, step: int, prefix: str = "candidate") -> Path:
        label = prefix.replace(" ", "_")
        workspace = self.run_dir / "candidates" / f"{step:04d}_{label}_{uuid.uuid4().hex[:8]}"
        workspace.mkdir(parents=True, exist_ok=False)
        return workspace

    def initialize_best_from_baseline(self, baseline_result: RunResult, train_py_text: str) -> None:
        if baseline_result.val_bpb is None:
            return
        self.update_best(train_py_text, baseline_result, summary="baseline", rationale="seed baseline")

    def update_best(self, train_py_text: str, result: RunResult, summary: str, rationale: str) -> bool:
        if result.val_bpb is None:
            return False
        if result.screened_out:
            return False
        if self.config.evaluation_tiers and result.completed_tier is not None:
            final_tier_name = self.config.evaluation_tiers[-1].name
            if result.completed_tier != final_tier_name:
                return False
        best_metrics_path = self.run_dir / "best" / "metrics.json"
        current_best = self.read_best_val_bpb()
        if current_best is not None and result.val_bpb >= current_best:
            return False
        (self.run_dir / "best" / "train.py").write_text(train_py_text, encoding="utf-8")
        self._write_json(
            best_metrics_path,
            {
                "summary": summary,
                "rationale": rationale,
                "val_bpb": result.val_bpb,
                "status": result.status,
                "completed_tier": result.completed_tier,
                "screened_out": result.screened_out,
                "stdout_path": str(result.stdout_path),
                "stderr_path": str(result.stderr_path),
                "workspace_path": str(result.workspace_path),
                "elapsed_sec": result.elapsed_sec,
            },
        )
        return True

    def read_best_val_bpb(self) -> float | None:
        best_metrics_path = self.run_dir / "best" / "metrics.json"
        if not best_metrics_path.exists():
            return None
        data = json.loads(best_metrics_path.read_text(encoding="utf-8"))
        value = data.get("val_bpb")
        return float(value) if value is not None else None

    def append_history(self, entry: dict[str, Any]) -> None:
        history_path = self.run_dir / "history.jsonl"
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def write_rollout_manifest(self, workspace: Path, payload: dict[str, Any]) -> Path:
        path = workspace / "rollout_manifest.json"
        self._write_json(path, payload)
        return path

    def write_json_artifact(self, path: Path, payload: dict[str, Any]) -> Path:
        self._write_json(path, payload)
        return path

    def close(self) -> None:
        if self._hyperbolic_pool is not None:
            self._hyperbolic_pool.close()
            self._hyperbolic_pool = None
        if self._runpod_pool is not None:
            self._runpod_pool.close()
            self._runpod_pool = None

    def _copy_repo(self, workspace: Path) -> None:
        if workspace.exists():
            shutil.rmtree(workspace)
        shutil.copytree(
            self.repo_root,
            workspace,
            ignore=shutil.ignore_patterns(
                ".git",
                "runs",
                "__pycache__",
                ".pytest_cache",
                ".venv",
                ".DS_Store",
                "*.pyc",
                "*.pyo",
                "*.log",
                "metrics.json",
                "local_retry_manifest.json",
            ),
        )

    def _run_baseline_tier(self, bootstrap: BootstrapContext, tier: EvaluationTierConfig) -> RunResult:
        tier_dir = self.run_dir / "baseline" / "tiers" / tier.name
        workspace = tier_dir / "workspace"
        self._copy_repo(workspace)
        (workspace / "train.py").write_text(bootstrap.baseline_train_py, encoding="utf-8")
        result = self._execute_workspace(
            workspace=workspace,
            command_template=self.config.baseline_command_override,
            bootstrap=bootstrap,
            label=f"baseline-{tier.name}",
            env_overrides=self._tier_env_overrides(tier),
        )
        self._write_json(tier_dir / "result.json", result.to_dict())
        return result

    def _run_candidate_with_tiers(
        self,
        *,
        bootstrap: BootstrapContext,
        workspace: Path,
        step: int,
        state_id: str,
        current_best_val_bpb: float,
        gpu_device: str | None,
    ) -> RunResult:
        tiers = self.config.evaluation_tiers or []
        tier_results: list[dict[str, Any]] = []
        for tier_index, tier in enumerate(tiers):
            run_result = self._execute_workspace(
                workspace=workspace,
                command_template=self.config.candidate_command_override,
                bootstrap=bootstrap,
                label=f"candidate-{step:04d}-{tier.name}",
                state_id=state_id,
                gpu_device=gpu_device,
                env_overrides=self._tier_env_overrides(tier),
            )
            gate_target = self._resolve_tier_gate_target(bootstrap, tier, current_best_val_bpb)
            tier_snapshot = self._snapshot_tier_result(workspace, tier, run_result, gate_target)
            is_final_tier = tier_index == len(tiers) - 1
            if run_result.status != "success" or run_result.val_bpb is None:
                tier_snapshot["promoted"] = False
                tier_results.append(tier_snapshot)
                return self._finalize_tiered_result(
                    workspace=workspace,
                    result=run_result,
                    tier_results=tier_results,
                    completed_tier=tier.name,
                    screened_out=False,
                    screened_out_reason=None,
                )

            if is_final_tier:
                tier_snapshot["promoted"] = True
                tier_results.append(tier_snapshot)
                return self._finalize_tiered_result(
                    workspace=workspace,
                    result=run_result,
                    tier_results=tier_results,
                    completed_tier=tier.name,
                    screened_out=False,
                    screened_out_reason=None,
                )

            threshold = gate_target + tier.promotion_margin_bpb
            promoted = run_result.val_bpb <= threshold
            tier_snapshot["gate_threshold_val_bpb"] = threshold
            tier_snapshot["promoted"] = promoted
            tier_results.append(tier_snapshot)
            if not promoted:
                screen_reason = (
                    f"{tier.name} val_bpb {run_result.val_bpb:.6f} exceeded the "
                    f"{tier.gate_reference} gate of {threshold:.6f}."
                )
                return self._finalize_tiered_result(
                    workspace=workspace,
                    result=run_result,
                    tier_results=tier_results,
                    completed_tier=tier.name,
                    screened_out=True,
                    screened_out_reason=screen_reason,
                )

        raise RuntimeError("Tiered candidate execution reached an unexpected state.")

    def _tier_env_overrides(self, tier: EvaluationTierConfig) -> dict[str, str]:
        return {
            "AUTORESEARCH_EVAL_TIER_NAME": tier.name,
            "AUTORESEARCH_TIME_BUDGET_SEC": str(tier.time_budget_sec),
            "AUTORESEARCH_EVAL_TOKENS": str(tier.eval_tokens),
        }

    def _resolve_tier_gate_target(
        self,
        bootstrap: BootstrapContext,
        tier: EvaluationTierConfig,
        current_best_val_bpb: float,
    ) -> float:
        if tier.gate_reference == "current_best":
            return float(current_best_val_bpb)
        return float(bootstrap.baseline_tier_anchors.get(tier.name, bootstrap.baseline_val_bpb))

    def _snapshot_tier_result(
        self,
        workspace: Path,
        tier: EvaluationTierConfig,
        result: RunResult,
        gate_target: float,
    ) -> dict[str, Any]:
        tier_dir = workspace / "tiers" / tier.name
        tier_dir.mkdir(parents=True, exist_ok=True)
        copied_paths: dict[str, str | None] = {
            "stdout_path": None,
            "stderr_path": None,
            "metrics_path": None,
            "retry_manifest_path": None,
        }
        for source_name in ("stdout.log", "stderr.log", "metrics.json", "local_retry_manifest.json"):
            source_path = workspace / source_name
            if not source_path.exists():
                continue
            dest_path = tier_dir / source_name
            shutil.copy2(source_path, dest_path)
            if source_name == "stdout.log":
                copied_paths["stdout_path"] = str(dest_path)
            elif source_name == "stderr.log":
                copied_paths["stderr_path"] = str(dest_path)
            elif source_name == "metrics.json":
                copied_paths["metrics_path"] = str(dest_path)
            else:
                copied_paths["retry_manifest_path"] = str(dest_path)
        for pattern in ("stdout.attempt*.log", "stderr.attempt*.log"):
            for stale_path in tier_dir.glob(pattern):
                stale_path.unlink()
            for source_path in workspace.glob(pattern):
                shutil.copy2(source_path, tier_dir / source_path.name)
        return {
            "name": tier.name,
            "status": result.status,
            "val_bpb": result.val_bpb,
            "elapsed_sec": result.elapsed_sec,
            "returncode": result.returncode,
            "command": list(result.command),
            "workspace_path": str(workspace),
            "time_budget_sec": tier.time_budget_sec,
            "eval_tokens": tier.eval_tokens,
            "promotion_margin_bpb": tier.promotion_margin_bpb,
            "gate_reference": tier.gate_reference,
            "gate_target_val_bpb": gate_target,
            **copied_paths,
        }

    def _finalize_tiered_result(
        self,
        *,
        workspace: Path,
        result: RunResult,
        tier_results: list[dict[str, Any]],
        completed_tier: str,
        screened_out: bool,
        screened_out_reason: str | None,
    ) -> RunResult:
        metrics_path = workspace / "metrics.json"
        metrics: dict[str, Any] = {}
        if metrics_path.exists():
            try:
                loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                loaded_metrics = {}
            if isinstance(loaded_metrics, dict):
                metrics = loaded_metrics
        metrics.setdefault("val_bpb", result.val_bpb)
        metrics["candidate_status"] = "screened_out" if screened_out else result.status
        metrics["completed_tier"] = completed_tier
        metrics["screened_out"] = screened_out
        metrics["screened_out_reason"] = screened_out_reason
        metrics["tier_results"] = tier_results
        self._write_json(metrics_path, metrics)
        return RunResult(
            status="screened_out" if screened_out else result.status,
            val_bpb=result.val_bpb,
            stdout_path=result.stdout_path,
            stderr_path=result.stderr_path,
            elapsed_sec=result.elapsed_sec,
            workspace_path=workspace,
            metrics_path=metrics_path,
            command=result.command,
            returncode=result.returncode,
            tier_results=tier_results,
            completed_tier=completed_tier,
            screened_out=screened_out,
            screened_out_reason=screened_out_reason,
        )

    def _execute_workspace(
        self,
        workspace: Path,
        command_template: list[str] | None,
        bootstrap: BootstrapContext | None,
        label: str,
        state_id: str | None = None,
        gpu_device: str | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> RunResult:
        command = self._resolve_command(command_template, workspace, bootstrap, label, state_id)
        env = bootstrap.subprocess_env() if bootstrap else dict(os.environ)
        if env_overrides:
            env.update(env_overrides)
        if gpu_device is not None and self.config.execution_backend in {"local", "hyperbolic"}:
            env["CUDA_VISIBLE_DEVICES"] = gpu_device
        stdout_path = workspace / "stdout.log"
        stderr_path = workspace / "stderr.log"
        metrics_path = workspace / "metrics.json"
        retry_manifest_path = workspace / "local_retry_manifest.json"
        local_retry_attempts: list[dict[str, Any]] = []
        for stale_path in (
            stdout_path,
            stderr_path,
            metrics_path,
            retry_manifest_path,
        ):
            if stale_path.exists():
                stale_path.unlink()
        for stale_attempt_path in workspace.glob("stdout.attempt*.log"):
            stale_attempt_path.unlink()
        for stale_attempt_path in workspace.glob("stderr.attempt*.log"):
            stale_attempt_path.unlink()
        start = time.time()
        if self.config.execution_backend == "runpod":
            pool = self._get_runpod_pool()
            remote_result = pool.execute_workspace(
                workspace=workspace,
                command=command,
                env=env,
                timeout_sec=self.config.timeout_sec,
                label=label,
            )
            stdout = remote_result.stdout
            stderr = remote_result.stderr
            returncode = remote_result.returncode
            elapsed_sec = remote_result.elapsed_sec
            if returncode == 124:
                status = "timeout"
                returncode = None
            else:
                status = "success" if returncode == 0 else "crash"
        elif self.config.execution_backend == "hyperbolic":
            pool = self._get_hyperbolic_pool()
            remote_result = pool.execute_workspace(
                workspace=workspace,
                command=command,
                env=env,
                timeout_sec=self.config.timeout_sec,
                label=label,
            )
            stdout = remote_result.stdout
            stderr = remote_result.stderr
            returncode = remote_result.returncode
            elapsed_sec = remote_result.elapsed_sec
            if returncode == 124:
                status = "timeout"
                returncode = None
            else:
                status = "success" if returncode == 0 else "crash"
        else:
            retry_settings = _build_local_retry_settings(env)
            for attempt_index, attempt_settings in enumerate(retry_settings, start=1):
                attempt_env = dict(env)
                for key, value in attempt_settings.items():
                    attempt_env[key] = _format_env_value(value)
                attempt_env["AUTORESEARCH_LOCAL_OOM_ATTEMPT"] = str(attempt_index)
                attempt_start = time.time()
                try:
                    proc = subprocess.run(
                        command,
                        cwd=workspace,
                        env=attempt_env,
                        timeout=self.config.timeout_sec,
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    stdout = proc.stdout
                    stderr = proc.stderr
                    returncode = proc.returncode
                    status = "success" if returncode == 0 else "crash"
                except subprocess.TimeoutExpired as exc:
                    stdout = exc.stdout or ""
                    stderr = exc.stderr or ""
                    returncode = None
                    status = "timeout"
                elapsed_sec = time.time() - start
                attempt_elapsed_sec = time.time() - attempt_start
                attempt_stdout_path = workspace / f"stdout.attempt{attempt_index:02d}.log"
                attempt_stderr_path = workspace / f"stderr.attempt{attempt_index:02d}.log"
                attempt_stdout_path.write_text(stdout, encoding="utf-8")
                attempt_stderr_path.write_text(stderr, encoding="utf-8")
                should_retry = (
                    status == "crash"
                    and attempt_index < len(retry_settings)
                    and _looks_like_local_memory_failure(stdout, stderr, returncode)
                )
                local_retry_attempts.append(
                    {
                        "attempt": attempt_index,
                        "status": status,
                        "returncode": returncode,
                        "elapsed_sec": attempt_elapsed_sec,
                        "settings": {
                            key: _format_env_value(value)
                            for key, value in attempt_settings.items()
                        },
                        "stdout_path": str(attempt_stdout_path),
                        "stderr_path": str(attempt_stderr_path),
                        "retry_triggered": should_retry,
                    }
                )
                if not should_retry:
                    break
            if len(local_retry_attempts) > 1 or (
                local_retry_attempts and local_retry_attempts[0]["retry_triggered"]
            ):
                self._write_json(
                    retry_manifest_path,
                    {
                        "command": command,
                        "attempts": local_retry_attempts,
                    },
                )
        stdout_path.write_text(stdout, encoding="utf-8")
        stderr_path.write_text(stderr, encoding="utf-8")

        val_bpb = self._read_val_bpb(stdout, metrics_path)
        if status == "success" and val_bpb is None:
            status = "missing_metric"

        metrics = {"val_bpb": val_bpb}
        if val_bpb is not None and metrics_path.exists():
            try:
                loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                metrics["metrics_json_error"] = str(exc)
            else:
                if isinstance(loaded_metrics, dict):
                    metrics = loaded_metrics
                    metrics.setdefault("val_bpb", val_bpb)
        if len(local_retry_attempts) > 1 or retry_manifest_path.exists():
            metrics["local_retry_count"] = len(local_retry_attempts)
            metrics["local_retry_triggered"] = len(local_retry_attempts) > 1
            metrics["local_retry_final_settings"] = local_retry_attempts[-1]["settings"]
            if retry_manifest_path.exists():
                metrics["local_retry_manifest_path"] = str(retry_manifest_path)
        self._write_json(metrics_path, metrics)

        return RunResult(
            status=status,
            val_bpb=val_bpb,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            elapsed_sec=elapsed_sec,
            workspace_path=workspace,
            metrics_path=metrics_path,
            command=command,
            returncode=returncode,
        )

    def _get_runpod_pool(self) -> RunPodPool:
        if self._runpod_pool is None:
            self._runpod_pool = RunPodPool(repo_root=self.repo_root, run_dir=self.run_dir, config=self.config)
        return self._runpod_pool

    def _get_hyperbolic_pool(self) -> HyperbolicPool:
        if self._hyperbolic_pool is None:
            self._hyperbolic_pool = HyperbolicPool(repo_root=self.repo_root, run_dir=self.run_dir, config=self.config)
        return self._hyperbolic_pool

    def _read_val_bpb(self, stdout: str, metrics_path: Path) -> float | None:
        direct = parse_val_bpb(stdout)
        if direct is not None:
            return direct
        if metrics_path.exists():
            try:
                payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None
            value = payload.get("val_bpb")
            return float(value) if value is not None else None
        return None

    def _resolve_command(
        self,
        command_template: list[str] | None,
        workspace: Path,
        bootstrap: BootstrapContext | None,
        label: str,
        state_id: str | None,
    ) -> list[str]:
        template = command_template or [sys.executable, "train.py"]
        values = {
            "workspace": str(workspace),
            "repo_root": str(self.repo_root),
            "run_dir": str(self.run_dir),
            "label": label,
            "state_id": state_id or "",
            "data_path": bootstrap.config.data_path if bootstrap and bootstrap.config.data_path else "",
        }
        resolved = []
        for part in template:
            for key, val in values.items():
                part = part.replace("{" + key + "}", val)
            resolved.append(part)
        return resolved

    @staticmethod
    def read_text(path: Path, max_chars: int = 4000) -> str:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n...(truncated)...\n"

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _load_baseline_train_py(self) -> str:
        for candidate in (
            self.run_dir / "baseline" / "train.py",
            self.run_dir / "baseline" / "workspace" / "train.py",
            self.repo_root / "train.py",
        ):
            if candidate.exists():
                return candidate.read_text(encoding="utf-8")
        raise FileNotFoundError("Could not locate baseline train.py in either the run directory or repo root.")


def _check_batch_divisibility(module: ast.Module) -> PreflightResult:
    env: dict[str, int] = dict(_KNOWN_PREPARE_CONSTANTS)
    tracked = {"TOTAL_BATCH_SIZE", "DEVICE_BATCH_SIZE", "MAX_SEQ_LEN", "tokens_per_fwdbwd"}

    for stmt in module.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if not isinstance(target, ast.Name) or target.id not in tracked:
            continue
        value = _safe_eval_int_expr(stmt.value, env)
        if value is not None:
            env[target.id] = value

    missing = [name for name in ("TOTAL_BATCH_SIZE", "DEVICE_BATCH_SIZE", "MAX_SEQ_LEN") if name not in env]
    if missing:
        return PreflightResult(
            ok=False,
            stage="batch_divisibility",
            reason=f"Could not statically resolve required batch constants: {missing}.",
            details={"resolved": env},
        )

    tokens_per_fwdbwd = env.get("tokens_per_fwdbwd", env["DEVICE_BATCH_SIZE"] * env["MAX_SEQ_LEN"])
    if tokens_per_fwdbwd <= 0:
        return PreflightResult(
            ok=False,
            stage="batch_divisibility",
            reason="tokens_per_fwdbwd must be positive.",
            details={"resolved": env},
        )
    if env["TOTAL_BATCH_SIZE"] % tokens_per_fwdbwd != 0:
        return PreflightResult(
            ok=False,
            stage="batch_divisibility",
            reason="TOTAL_BATCH_SIZE is not divisible by DEVICE_BATCH_SIZE * MAX_SEQ_LEN.",
            details={
                "TOTAL_BATCH_SIZE": env["TOTAL_BATCH_SIZE"],
                "DEVICE_BATCH_SIZE": env["DEVICE_BATCH_SIZE"],
                "MAX_SEQ_LEN": env["MAX_SEQ_LEN"],
                "tokens_per_fwdbwd": tokens_per_fwdbwd,
            },
        )

    return PreflightResult(
        ok=True,
        stage="batch_divisibility",
        reason="Batch-size divisibility check passed.",
        details={
            "TOTAL_BATCH_SIZE": env["TOTAL_BATCH_SIZE"],
            "DEVICE_BATCH_SIZE": env["DEVICE_BATCH_SIZE"],
            "MAX_SEQ_LEN": env["MAX_SEQ_LEN"],
            "tokens_per_fwdbwd": tokens_per_fwdbwd,
            "grad_accum_steps": env["TOTAL_BATCH_SIZE"] // tokens_per_fwdbwd,
        },
    )


def _safe_eval_int_expr(node: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _safe_eval_int_expr(node.operand, env)
        if operand is None:
            return None
        return operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.BinOp):
        left = _safe_eval_int_expr(node.left, env)
        right = _safe_eval_int_expr(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            return left // right if right != 0 else None
        if isinstance(node.op, ast.Div):
            return left // right if right != 0 and left % right == 0 else None
        if isinstance(node.op, ast.Mod):
            return left % right if right != 0 else None
        if isinstance(node.op, ast.Pow):
            return left ** right
    return None


def _safe_eval_str_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _extract_train_knobs(source: str) -> dict[str, Any]:
    try:
        module = ast.parse(source)
    except SyntaxError:
        return {}

    env: dict[str, int] = dict(_KNOWN_PREPARE_CONSTANTS)
    knobs: dict[str, Any] = {}
    tracked = _SEARCH_GUARDRAIL_INT_NAMES | _SEARCH_GUARDRAIL_STR_NAMES

    for stmt in module.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if not isinstance(target, ast.Name) or target.id not in tracked:
            continue
        if target.id in _SEARCH_GUARDRAIL_INT_NAMES:
            value = _safe_eval_int_expr(stmt.value, env)
            if value is None:
                continue
            env[target.id] = value
            knobs[target.id.lower()] = value
            continue
        value = _safe_eval_str_expr(stmt.value)
        if value is not None:
            knobs[target.id.lower()] = value

    depth = knobs.get("depth")
    aspect_ratio = knobs.get("aspect_ratio")
    head_dim = knobs.get("head_dim")
    device_batch_size = knobs.get("device_batch_size")
    window_pattern = knobs.get("window_pattern")

    if isinstance(depth, int) and isinstance(aspect_ratio, int) and isinstance(head_dim, int) and head_dim > 0:
        model_dim = ((depth * aspect_ratio + head_dim - 1) // head_dim) * head_dim
        knobs["model_dim"] = model_dim
        knobs["capacity_proxy"] = depth * model_dim * model_dim
        if isinstance(device_batch_size, int):
            knobs["activation_proxy"] = depth * device_batch_size * model_dim
        full_attention_layers = _count_full_attention_layers(window_pattern, depth)
        if full_attention_layers is not None:
            knobs["full_attention_layers"] = full_attention_layers
            knobs["global_attention_proxy"] = full_attention_layers * model_dim * max(device_batch_size or 0, 0)

    if isinstance(device_batch_size, int):
        knobs["tokens_per_fwdbwd"] = device_batch_size * _KNOWN_PREPARE_CONSTANTS["MAX_SEQ_LEN"]

    return knobs


def _count_full_attention_layers(window_pattern: Any, depth: int) -> int | None:
    if not isinstance(window_pattern, str) or not window_pattern or depth <= 0:
        return None
    pattern = window_pattern.upper()
    return sum(1 for layer_idx in range(depth) if pattern[layer_idx % len(pattern)] == "L")


def _guardrail_failure(
    *,
    candidate: dict[str, Any],
    reference: dict[str, Any],
    reference_kind: str,
    limit_kind: str,
    limit_multiplier: int,
) -> PreflightResult | None:
    messages = {
        ("reference", "capacity_proxy"): "Candidate increases the local model-capacity proxy too aggressively for this Mac-local search.",
        ("reference", "activation_proxy"): "Candidate increases the local activation-size proxy too aggressively for this Mac-local search.",
        ("reference", "global_attention_proxy"): "Candidate increases the local full-attention footprint too aggressively for this Mac-local search.",
        ("reference", "device_batch_size"): "Candidate more than doubles DEVICE_BATCH_SIZE relative to the current script.",
        ("anchor", "capacity_proxy"): "Candidate increases the anchored local model-capacity proxy too aggressively for this Mac-local search.",
        ("anchor", "activation_proxy"): "Candidate increases the anchored local activation-size proxy too aggressively for this Mac-local search.",
        ("anchor", "global_attention_proxy"): "Candidate increases the anchored local full-attention footprint too aggressively for this Mac-local search.",
        ("anchor", "device_batch_size"): "Candidate increases DEVICE_BATCH_SIZE above the anchored local baseline for this Mac-local search.",
    }
    checks = {
        "capacity_proxy": (reference.get("capacity_proxy"), candidate.get("capacity_proxy")),
        "activation_proxy": (reference.get("activation_proxy"), candidate.get("activation_proxy")),
        "global_attention_proxy": (reference.get("global_attention_proxy"), candidate.get("global_attention_proxy")),
        "device_batch_size": (reference.get("device_batch_size"), candidate.get("device_batch_size")),
    }
    reference_value, candidate_value = checks[limit_kind]
    if not isinstance(reference_value, int) or not isinstance(candidate_value, int):
        return None
    if candidate_value <= reference_value * limit_multiplier:
        return None
    return PreflightResult(
        ok=False,
        stage="search_guardrails",
        reason=messages[(reference_kind, limit_kind)],
        details={
            "candidate": candidate,
            "reference": reference,
            "reference_kind": reference_kind,
            "limit_kind": limit_kind,
            "limit_multiplier": limit_multiplier,
        },
    )


def _check_search_guardrails(
    source: str,
    reference_train_py: str | None,
    *,
    anchor_train_py: str | None = None,
) -> PreflightResult:
    candidate = _extract_train_knobs(source)
    reference = _extract_train_knobs(reference_train_py) if reference_train_py else {}
    anchor = _extract_train_knobs(anchor_train_py) if anchor_train_py else {}
    if not candidate or not (reference or anchor):
        return PreflightResult(
            ok=True,
            stage="search_guardrails",
            reason="Search guardrails skipped because static knob extraction was incomplete.",
            details={
                "candidate": candidate,
                "reference": reference,
                "anchor": anchor,
            },
        )

    for reference_kind, knobs, limits in (
        ("reference", reference, _CURRENT_SEARCH_GUARDRAIL_LIMITS),
        ("anchor", anchor, _ANCHOR_SEARCH_GUARDRAIL_LIMITS),
    ):
        if not knobs:
            continue
        for limit_kind in (
            "capacity_proxy",
            "activation_proxy",
            "global_attention_proxy",
            "device_batch_size",
        ):
            failure = _guardrail_failure(
                candidate=candidate,
                reference=knobs,
                reference_kind=reference_kind,
                limit_kind=limit_kind,
                limit_multiplier=limits[limit_kind],
            )
            if failure is not None:
                return failure

    return PreflightResult(
        ok=True,
        stage="search_guardrails",
        reason="Search guardrails passed.",
        details={
            "candidate": candidate,
            "reference": reference,
            "anchor": anchor,
        },
    )


def _find_top_level_undefined_name(module: ast.Module) -> str | None:
    defined = set(dir(builtins)) | {
        "__name__",
        "__file__",
        "__package__",
        "__spec__",
        "__builtins__",
    }
    defined.update(_collect_defined_names(module.body))

    for stmt in module.body:
        for name in _top_level_loaded_names(stmt):
            if name not in defined:
                return name
    return None


def _top_level_loaded_names(stmt: ast.stmt) -> set[str]:
    loaded: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                visit(decorator)
            for default in node.args.defaults:
                visit(default)
            for default in node.args.kw_defaults:
                if default is not None:
                    visit(default)
            if node.returns is not None:
                visit(node.returns)
            return
        if isinstance(node, ast.ClassDef):
            for decorator in node.decorator_list:
                visit(decorator)
            for base in node.bases:
                visit(base)
            for keyword in node.keywords:
                visit(keyword.value)
            return
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(stmt)
    return loaded


def _names_defined_by_stmt(stmt: ast.stmt) -> set[str]:
    names: set[str] = set()

    def add_target(target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            names.add(target.id)
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                add_target(elt)

    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names.add(stmt.name)
    elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        for target in targets:
            add_target(target)
    elif isinstance(stmt, (ast.For, ast.AsyncFor)):
        add_target(stmt.target)
    elif isinstance(stmt, ast.With):
        for item in stmt.items:
            if item.optional_vars is not None:
                add_target(item.optional_vars)
    elif isinstance(stmt, ast.Import):
        for alias in stmt.names:
            names.add(alias.asname or alias.name.split(".")[0])
    elif isinstance(stmt, ast.ImportFrom):
        for alias in stmt.names:
            names.add(alias.asname or alias.name)
    return names


def _collect_defined_names(statements: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in statements:
        names.update(_names_defined_by_stmt(stmt))
    return names


def _has_non_block_wrapper_text(response_text: str, blocks: list[re.Match[str]]) -> bool:
    pieces: list[str] = []
    cursor = 0
    for match in blocks:
        pieces.append(response_text[cursor:match.start()])
        cursor = match.end()
    pieces.append(response_text[cursor:])
    wrapper = "".join(pieces).strip()
    if not wrapper:
        return False
    wrapper = wrapper.replace("```", "").strip()
    return bool(wrapper)
