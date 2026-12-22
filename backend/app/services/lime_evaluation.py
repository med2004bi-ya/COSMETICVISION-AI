"""Scientific evaluation helpers for LIME explanations.

These functions are pure and offline: they compare already-computed LIME runs
(same crop, same parameters, different seeds or repetitions) and report
stability metrics. They never call Gemini and never invent missing values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import pstdev
from typing import Any


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(indexed):
        end = position
        while end + 1 < len(indexed) and indexed[end + 1][1] == indexed[position][1]:
            end += 1
        average_rank = (position + end) / 2.0 + 1.0
        for index in range(position, end + 1):
            ranks[indexed[index][0]] = average_rank
        position = end + 1
    return ranks


def spearman_rank_correlation(
    first: Sequence[float], second: Sequence[float]
) -> float | None:
    """Spearman rank correlation with average ranks for ties.

    Returns ``None`` when the correlation is undefined (fewer than two values
    or a constant vector).
    """
    if len(first) != len(second) or len(first) < 2:
        return None
    ranks_a = _average_ranks([float(value) for value in first])
    ranks_b = _average_ranks([float(value) for value in second])
    mean_a = sum(ranks_a) / len(ranks_a)
    mean_b = sum(ranks_b) / len(ranks_b)
    numerator = sum(
        (a - mean_a) * (b - mean_b) for a, b in zip(ranks_a, ranks_b, strict=True)
    )
    denominator_a = sum((a - mean_a) ** 2 for a in ranks_a)
    denominator_b = sum((b - mean_b) ** 2 for b in ranks_b)
    denominator = (denominator_a * denominator_b) ** 0.5
    if denominator <= 1e-12:
        return None
    return max(-1.0, min(1.0, numerator / denominator))


def _reference_score_points(run: Mapping[str, Any]) -> float | None:
    points = run.get("reference_score_points")
    if isinstance(points, (int, float)):
        return float(points)
    probability = run.get("reference_probability")
    if isinstance(probability, (int, float)):
        return float(probability) * 100.0
    summary = run.get("perturbation_summary")
    if isinstance(summary, Mapping):
        points = summary.get("reference_score_points")
        if isinstance(points, (int, float)):
            return float(points)
        probability = summary.get("reference_probability")
        if isinstance(probability, (int, float)):
            return float(probability) * 100.0
    return None


def _contribution_map(
    run: Mapping[str, Any],
) -> dict[int, tuple[float, str]]:
    raw = run.get("contributions")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return {}
    result: dict[int, tuple[float, str]] = {}
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        try:
            superpixel_id = int(entry["superpixel_id"])
            contribution = float(entry["contribution"])
        except (KeyError, TypeError, ValueError):
            continue
        direction = entry.get("direction")
        if direction not in {"positive", "negative", "weak"}:
            if contribution > 0:
                direction = "positive"
            elif contribution < 0:
                direction = "negative"
            else:
                direction = "weak"
        result[superpixel_id] = (contribution, str(direction))
    return result


def _top_superpixel(contributions: Mapping[int, tuple[float, str]]) -> int | None:
    if not contributions:
        return None
    return max(
        contributions.items(),
        key=lambda item: (abs(item[1][0]), -item[0]),
    )[0]


def compute_stability_metrics(
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare repeated LIME runs on the same crop/parameters.

    Each run must provide ``contributions`` (superpixel id + signed local
    weight in probability units), optionally ``direction``, ``seed``,
    ``reference_probability`` / ``reference_score_points`` and
    ``perturbation_summary``. Pairwise metrics are only computed when at least
    two runs are supplied; missing metrics stay ``None`` rather than being
    fabricated.
    """
    valid_runs = [run for run in runs if isinstance(run, Mapping)]
    seeds = [
        int(run["seed"])
        for run in valid_runs
        if isinstance(run.get("seed"), int)
    ]
    reference_scores = [
        score
        for score in (_reference_score_points(run) for run in valid_runs)
        if score is not None
    ]
    contribution_maps = [_contribution_map(run) for run in valid_runs]
    pair_count = 0
    deltas: list[float] = []
    rank_correlations: list[float] = []
    sign_matches = 0
    sign_total = 0
    top_matches = 0

    for first_index in range(len(valid_runs)):
        for second_index in range(first_index + 1, len(valid_runs)):
            first_map = contribution_maps[first_index]
            second_map = contribution_maps[second_index]
            shared_ids = sorted(set(first_map) & set(second_map))
            if not shared_ids:
                continue
            pair_count += 1
            for superpixel_id in shared_ids:
                first_value, first_direction = first_map[superpixel_id]
                second_value, second_direction = second_map[superpixel_id]
                deltas.append(abs(first_value - second_value) * 100.0)
                sign_total += 1
                if first_direction == second_direction:
                    sign_matches += 1
            correlation = spearman_rank_correlation(
                [abs(first_map[superpixel_id][0]) for superpixel_id in shared_ids],
                [abs(second_map[superpixel_id][0]) for superpixel_id in shared_ids],
            )
            if correlation is not None:
                rank_correlations.append(correlation)
            if _top_superpixel(first_map) == _top_superpixel(second_map):
                top_matches += 1

    metrics: dict[str, Any] = {
        "runs": len(valid_runs),
        "seeds": seeds,
        "score_std_points": (
            round(pstdev(reference_scores), 4) if reference_scores else None
        ),
        "mean_abs_contribution_delta_points": (
            round(sum(deltas) / len(deltas), 4) if deltas else None
        ),
        "max_abs_contribution_delta_points": (
            round(max(deltas), 4) if deltas else None
        ),
        "mean_rank_correlation": (
            round(sum(rank_correlations) / len(rank_correlations), 4)
            if rank_correlations
            else None
        ),
        "sign_agreement_rate": (
            round(sign_matches / sign_total, 4) if sign_total else None
        ),
        "top_region_match_rate": (
            round(top_matches / pair_count, 4) if pair_count else None
        ),
    }
    metrics["stable_top_region"] = (
        True
        if metrics["top_region_match_rate"] == 1.0
        else False
        if metrics["top_region_match_rate"] is not None
        else None
    )
    return metrics
