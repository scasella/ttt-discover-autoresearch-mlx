from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from ttt_autoresearch.config import BootstrapContext, TTTAutoResearchConfig, load_config

if TYPE_CHECKING:
    from ttt_autoresearch.env import AutoResearchDiscoverEnv, AutoResearchState
    from ttt_autoresearch.reward import AutoResearchRewardEvaluator
    from ttt_autoresearch.runner import AutoResearchRunner, PatchCandidate, RunResult, parse_patch_candidate


__all__ = [
    "AutoResearchDiscoverEnv",
    "AutoResearchRewardEvaluator",
    "AutoResearchRunner",
    "AutoResearchState",
    "BootstrapContext",
    "PatchCandidate",
    "RunResult",
    "TTTAutoResearchConfig",
    "load_config",
    "parse_patch_candidate",
]


_LAZY_EXPORTS = {
    "AutoResearchDiscoverEnv": ("ttt_autoresearch.env", "AutoResearchDiscoverEnv"),
    "AutoResearchState": ("ttt_autoresearch.env", "AutoResearchState"),
    "AutoResearchRewardEvaluator": ("ttt_autoresearch.reward", "AutoResearchRewardEvaluator"),
    "AutoResearchRunner": ("ttt_autoresearch.runner", "AutoResearchRunner"),
    "PatchCandidate": ("ttt_autoresearch.runner", "PatchCandidate"),
    "RunResult": ("ttt_autoresearch.runner", "RunResult"),
    "parse_patch_candidate": ("ttt_autoresearch.runner", "parse_patch_candidate"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
