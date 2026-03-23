from __future__ import annotations

from pathlib import Path
import json
import os
import re
import time


TIER_SCORES_RE = re.compile(r"#\s*tier_scores:\s*(\{.*\})")
VAL_RE = re.compile(r"#\s*val_bpb:\s*([-+]?(?:\d+\.?\d*|\.\d+))")


def _load_tier_scores(train_py: str) -> dict[str, float]:
    match = TIER_SCORES_RE.search(train_py)
    if not match:
        return {}
    payload = json.loads(match.group(1))
    return {str(key): float(value) for key, value in payload.items()}


def main() -> int:
    train_py = Path("train.py").read_text(encoding="utf-8")
    time_budget_sec = int(os.environ.get("AUTORESEARCH_TIME_BUDGET_SEC", "300"))
    eval_tokens = int(os.environ.get("AUTORESEARCH_EVAL_TOKENS", "1572864"))
    tier_name = os.environ.get("AUTORESEARCH_EVAL_TIER_NAME", "")
    sleep_scale = float(os.environ.get("FAKE_TRAIN_TIERED_SLEEP_SCALE", "0"))
    tier_scores = _load_tier_scores(train_py)
    if str(time_budget_sec) in tier_scores:
        val_bpb = tier_scores[str(time_budget_sec)]
    else:
        match = VAL_RE.search(train_py)
        val_bpb = float(match.group(1)) if match else 1.0
    if sleep_scale > 0:
        time.sleep(max(0.0, time_budget_sec * sleep_scale))

    with Path("tier_invocations.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "tier_name": tier_name,
                    "time_budget_sec": time_budget_sec,
                    "eval_tokens": eval_tokens,
                    "val_bpb": val_bpb,
                },
                sort_keys=True,
            )
            + "\n"
        )

    metrics = {
        "candidate_status": "success",
        "eval_tokens": eval_tokens,
        "time_budget_sec": time_budget_sec,
        "tier_name": tier_name,
        "training_seconds": float(time_budget_sec),
        "val_bpb": val_bpb,
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
