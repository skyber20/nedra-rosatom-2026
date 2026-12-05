"""Validation-only model selection with interval presence before pixel error."""
from __future__ import annotations

import math


def selection_policy(mode="layers", tolerance=5):
    if mode not in ("layers", "pixel-f1") or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Known selection mode and finite nonnegative tolerance required")
    return {"mode": mode, "presence_tolerance_px": tolerance,
            "priority": (["interval F2", "contact F2", "complete profiles", "lower matched mean pixel error", "higher threshold"]
                         if mode == "layers" else ["contact F1 at 1px", "recall at 1px", "higher threshold"]),
            "f2_miss_to_extra_weight": 4,
            "scope": "Known axes, boundary-defined intervals without lithology or ore; not the full well error"}


def selection_key(metrics, mode="layers", threshold=0):
    if mode == "pixel-f1":
        pixel = metrics["tolerances_px"]["1"]
        return (pixel["f1"], pixel["recall_all_truth"], threshold)
    if mode != "layers":
        raise ValueError("Unknown selection mode")
    structure = metrics["structure"]
    error = structure["matched_position_error_px"]["mean"]
    return (structure["intervals"]["f2"], structure["contacts"]["f2"],
            structure["complete_profiles"], -(error if error is not None else 0.), threshold)
