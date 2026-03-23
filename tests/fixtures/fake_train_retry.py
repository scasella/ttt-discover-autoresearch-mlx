from __future__ import annotations

from pathlib import Path
import json
import os
import sys


def main() -> int:
    batch_size = int(os.environ.get("AUTORESEARCH_MLX_EVAL_BATCH_SIZE", "64"))
    cache_limit_gb = float(os.environ.get("AUTORESEARCH_MLX_CACHE_LIMIT_GB", "1"))
    memory_limit_gb = float(os.environ.get("AUTORESEARCH_MLX_MEMORY_LIMIT_GB", "12"))
    eval_tokens = int(os.environ.get("AUTORESEARCH_EVAL_TOKENS", "1572864"))
    attempt = int(os.environ.get("AUTORESEARCH_LOCAL_OOM_ATTEMPT", "1"))

    attempts_path = Path("retry_attempts.jsonl")
    with attempts_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "attempt": attempt,
                    "batch_size": batch_size,
                    "cache_limit_gb": cache_limit_gb,
                    "memory_limit_gb": memory_limit_gb,
                    "eval_tokens": eval_tokens,
                },
                sort_keys=True,
            )
            + "\n"
        )

    if batch_size > 32:
        sys.stderr.write(f"Metal::malloc failed: out of memory while using batch size {batch_size}\n")
        return 1

    metrics = {
        "final_eval_batch_size": batch_size,
        "peak_vram_mb": 4096.0,
        "total_seconds": 1.5,
        "training_seconds": 1.0,
        "val_bpb": 0.9,
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Final eval batch size:", batch_size)
    print(f"val_bpb:          {metrics['val_bpb']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
