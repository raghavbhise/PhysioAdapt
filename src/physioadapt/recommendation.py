"""Engine 112: Constrained, deterministic activity recommendation.

Selects the candidate within the permitted strain-band intensities whose predicted
cost is largest without exceeding `capacity_fraction * remaining_capacity`.
"""

from __future__ import annotations

from typing import Any, Sequence

from physioadapt.activity_cost import predict_cost
from physioadapt.models import (
    ActivityCandidate,
    CapacityEstimate,
    CostPrediction,
    CurrentState,
    Recommendation,
)


def get_strain_band(strain_index: float, config: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    """Map current strain index S to its configured band and allowed intensities."""
    bands = config.get("recommendation", {}).get("strain_bands", [])
    for band in bands:
        if strain_index <= float(band["max_strain"]):
            return str(band["name"]), tuple(str(i) for i in band["allowed_intensities"])
    return "high_strain", ("low",)


def generate_candidates(config: dict[str, Any]) -> list[ActivityCandidate]:
    """Generate the configured catalogue of candidate activities."""
    r_cfg = config.get("recommendation", {})
    activities = list(r_cfg.get("activity_types", ["walk"]))
    intensities = list(r_cfg.get("intensity_order", ["low", "light-moderate", "moderate", "vigorous"]))
    durations = [int(d) for d in r_cfg.get("candidate_durations_min", [15, 20, 30, 45])]
    catalogue = config.get("cost", {}).get("base_cost_per_min", {})

    candidates: list[ActivityCandidate] = []
    for act in activities:
        if act not in catalogue:
            continue
        for inten in intensities:
            if inten not in catalogue[act]:
                continue
            for dur in durations:
                candidates.append(ActivityCandidate(activity=act, intensity=inten, duration_min=dur))
    return candidates


def recommend_activity(
    state: CurrentState,
    capacity: CapacityEstimate,
    personal_weights: Sequence[float],
    config: dict[str, Any],
    *,
    model_version: int = 1,
    candidates: Sequence[ActivityCandidate] | None = None,
) -> Recommendation:
    """Select a feasible activity candidate with deterministic tie-breaking."""
    r_cfg = config.get("recommendation", {})
    cap_fraction = float(r_cfg.get("capacity_fraction", 0.70))
    intensity_order = list(r_cfg.get("intensity_order", ["low", "light-moderate", "moderate", "vigorous"]))
    intensity_rank = {name: idx for idx, name in enumerate(intensity_order)}

    band_name, allowed = get_strain_band(state.strain_index, config)
    budget = max(0.0, float(capacity.remaining_capacity) * cap_fraction)

    if not capacity.available or state.data_status == "unavailable":
        return Recommendation(
            has_recommendation=False,
            selected=None,
            strain_band=band_name,
            allowed_intensities=allowed,
            capacity_budget=0.0,
            remaining_after=None,
            explanation="No recommendation: required recovery state or capacity data is unavailable.",
            candidates_evaluated=0,
            candidates_feasible=0,
        )

    pool = list(candidates) if candidates is not None else generate_candidates(config)
    feasible: list[CostPrediction] = []
    evaluated = 0
    allowed_set = set(allowed)

    for cand in pool:
        if cand.intensity not in allowed_set:
            continue
        evaluated += 1
        pred = predict_cost(cand, state, personal_weights, config, model_version=model_version)
        if pred.predicted_cost <= budget + 1e-9:
            feasible.append(pred)

    if not feasible:
        return Recommendation(
            has_recommendation=False,
            selected=None,
            strain_band=band_name,
            allowed_intensities=allowed,
            capacity_budget=budget,
            remaining_after=capacity.remaining_capacity,
            explanation=(
                f"No feasible candidate within budget {budget:.1f} units "
                f"(remaining capacity {capacity.remaining_capacity:.1f}, band={band_name})."
            ),
            candidates_evaluated=evaluated,
            candidates_feasible=0,
        )

    # Deterministic tie-break: highest predicted cost, longest duration,
    # lowest intensity rank, alphabetical activity name.
    def sort_key(p: CostPrediction) -> tuple[float, int, int, str]:
        return (
            -round(p.predicted_cost, 6),
            -p.candidate.duration_min,
            intensity_rank.get(p.candidate.intensity, 99),
            p.candidate.activity,
        )

    feasible.sort(key=sort_key)
    best = feasible[0]
    remaining_after = max(0.0, float(capacity.remaining_capacity) - best.predicted_cost)
    explanation = (
        f"Selected {best.candidate.duration_min} min {best.candidate.intensity} "
        f"{best.candidate.activity} (predicted cost {best.predicted_cost:.1f} / budget {budget:.1f} units; "
        f"strain band '{band_name}', allowed intensities: {', '.join(allowed)})."
    )
    return Recommendation(
        has_recommendation=True,
        selected=best,
        strain_band=band_name,
        allowed_intensities=allowed,
        capacity_budget=budget,
        remaining_after=remaining_after,
        explanation=explanation,
        candidates_evaluated=evaluated,
        candidates_feasible=len(feasible),
    )
