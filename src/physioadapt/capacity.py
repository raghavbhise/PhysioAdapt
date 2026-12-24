"""Engine 108: Dynamic personalized activity capacity estimation.

Note: Capacity units are an internal model representation, NOT an established
medical measure of safe exertion.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from physioadapt.models import CapacityEstimate, CurrentState


def compute_sensitivity_factor(
    personal_weights: Sequence[float],
    config: dict[str, Any],
) -> float:
    """Scale capacity inversely with personal cost sensitivity relative to baseline sum."""
    c_cfg = config.get("capacity", {})
    ref_sum = float(c_cfg.get("sensitivity_ref_sum", 1.50))
    strength = float(c_cfg.get("sensitivity_scale_strength", 0.35))
    lo = float(c_cfg.get("sensitivity_min_factor", 0.65))
    hi = float(c_cfg.get("sensitivity_max_factor", 1.30))

    if not personal_weights or any(not math.isfinite(float(w)) for w in personal_weights):
        return 1.0
    w_sum = sum(float(w) for w in personal_weights)
    ratio = w_sum / max(ref_sum, 1e-6)
    factor = 1.0 - strength * (ratio - 1.0)
    return float(min(max(factor, lo), hi))


def estimate_capacity(
    state: CurrentState,
    personal_weights: Sequence[float],
    time_context: str = "morning",
    config: dict[str, Any] | None = None,
    *,
    consumed_load: float = 0.0,
) -> CapacityEstimate:
    """Compute gross and remaining daily capacity in internal model load units.

    Contract:
      capacity = estimate_capacity(state, personal_weights, time_context, config)
      remaining = max(0, gross_capacity - consumed_load)
    """
    cfg = config or {}
    c_cfg = cfg.get("capacity", {})
    ref_units = float(c_cfg.get("reference_units", 100.0))
    strain_drop = float(c_cfg.get("strain_drop_per_unit", 15.0))
    lx_drop = float(c_cfg.get("load_excess_drop_per_unit", 12.0))
    min_cap = float(c_cfg.get("min_capacity", 15.0))
    max_cap = float(c_cfg.get("max_capacity", 125.0))
    tod_map = c_cfg.get(
        "time_of_day_factors",
        {"morning": 1.0, "midday": 0.96, "afternoon": 0.94, "evening": 0.90, "night": 0.80},
    )

    if state.data_status == "unavailable":
        return CapacityEstimate(
            gross_capacity=0.0,
            consumed_load=max(0.0, float(consumed_load)),
            remaining_capacity=0.0,
            sensitivity_factor=1.0,
            time_of_day_factor=float(tod_map.get(time_context, 1.0)),
            available=False,
            reason=state.reason or "current_state_unavailable",
        )

    s_val = float(state.strain_index)
    lx_val = float(state.load_excess)
    if not (math.isfinite(s_val) and math.isfinite(lx_val)):
        return CapacityEstimate(
            gross_capacity=0.0,
            consumed_load=max(0.0, float(consumed_load)),
            remaining_capacity=0.0,
            sensitivity_factor=1.0,
            time_of_day_factor=float(tod_map.get(time_context, 1.0)),
            available=False,
            reason="non_finite_state",
        )

    sens_factor = compute_sensitivity_factor(personal_weights, cfg)
    tod_factor = float(tod_map.get(time_context, 1.0))

    raw_gross = (ref_units - strain_drop * s_val - lx_drop * lx_val) * sens_factor * tod_factor
    gross = float(min(max(raw_gross, min_cap), max_cap))
    safe_consumed = max(0.0, float(consumed_load))
    remaining = max(0.0, gross - safe_consumed)

    reason = "warm_up_provisional_capacity" if state.data_status == "warm_up" else "ok"
    return CapacityEstimate(
        gross_capacity=gross,
        consumed_load=safe_consumed,
        remaining_capacity=remaining,
        sensitivity_factor=sens_factor,
        time_of_day_factor=tod_factor,
        available=True,
        reason=reason,
    )
