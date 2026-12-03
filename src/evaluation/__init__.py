"""
Week 11 Robustness, Generalization & Compliance Evaluation Package for Topic 04.

Exports the Week 11 OOP evaluation runner, configuration dataclass, cross-dataset
L3/L4 mapper, and evaluation helper without triggering eager-import warnings
when invoking `python -m src.evaluation.run_week11_robustness_compliance`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__all__ = [
    "Week11Config",
    "Week11RobustnessComplianceRunner",
    "evaluate_week11",
    "map_zeek_to_nfuq_l34",
]

if TYPE_CHECKING:
    from src.evaluation.run_week11_robustness_compliance import (
        Week11Config,
        Week11RobustnessComplianceRunner,
        map_zeek_to_nfuq_l34,
        run_week11_robustness_compliance as evaluate_week11,
    )


def __getattr__(name: str) -> Any:
    if name == "evaluate_week11":
        _mod = importlib.import_module("src.evaluation.run_week11_robustness_compliance")
        return _mod.run_week11_robustness_compliance
    if name in ("Week11Config", "Week11RobustnessComplianceRunner", "map_zeek_to_nfuq_l34"):
        _mod = importlib.import_module("src.evaluation.run_week11_robustness_compliance")
        return getattr(_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
