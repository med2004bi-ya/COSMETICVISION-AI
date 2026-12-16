"""Decision engine: turn per-question probabilities into a quality verdict.

Rules (thresholds are configurable in ``Settings``; they are initial engineering
values, not scientifically calibrated probabilities):

1. Missing or invalid answers          -> A_VERIFIER (never CONFORME on uncertain data)
2. Image clarity insufficient          -> A_VERIFIER (clarity gate takes precedence)
3. Any defect probability >= 0.75      -> NON_CONFORME
4. Any defect probability >= 0.35      -> A_VERIFIER
5. All defect probabilities < 0.35     -> CONFORME

A bottle may have several simultaneous defects: every defect above the
verification threshold is reported in ``detected_defects``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..config import Settings
from ..models import Severity, Verdict
from .questions import (
    ALL_QUESTION_KEYS,
    CLARITY_QUESTION_KEY,
    DEFECT_QUESTION_KEYS,
    QUESTION_LABELS,
)

_VERDICT_CONFORME = Verdict.CONFORME.value
_VERDICT_NON_CONFORME = Verdict.NON_CONFORME.value
_VERDICT_A_VERIFIER = Verdict.A_VERIFIER.value

_SEVERITY_NONE = Severity.NONE.value
_SEVERITY_LOW = Severity.LOW.value
_SEVERITY_MEDIUM = Severity.MEDIUM.value
_SEVERITY_HIGH = Severity.HIGH.value


def _valid_probability(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= float(value) <= 1.0
    )


@dataclass(frozen=True)
class DecisionThresholds:
    """Configurable probability thresholds (all in [0, 1])."""

    defect_non_conforme: float = 0.75
    defect_verifier: float = 0.35
    clarity_insufficient: float = 0.50

    def __post_init__(self) -> None:
        for name in ("defect_non_conforme", "defect_verifier", "clarity_insufficient"):
            value = getattr(self, name)
            if not _valid_probability(value):
                raise ValueError(f"{name} must be a number between 0 and 1")
        if self.defect_verifier > self.defect_non_conforme:
            raise ValueError("defect_verifier must be <= defect_non_conforme")

    @classmethod
    def from_settings(cls, settings: Settings) -> "DecisionThresholds":
        return cls(
            defect_non_conforme=settings.defect_non_conforme_threshold,
            defect_verifier=settings.defect_verifier_threshold,
            clarity_insufficient=settings.clarity_insufficient_threshold,
        )


@dataclass(frozen=True)
class DecisionOutcome:
    """Final decision for one bottle."""

    verdict: str  # CONFORME | NON_CONFORME | A_VERIFIER
    severity: str  # NONE | LOW | MEDIUM | HIGH
    detected_defects: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    max_defect_probability: float | None = None
    clarity_probability: float | None = None

    @property
    def is_conforming(self) -> bool:
        return self.verdict == _VERDICT_CONFORME

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact summary stored alongside the raw Gemini payload."""
        return {
            "verdict": self.verdict,
            "severity": self.severity,
            "detected_defects": list(self.detected_defects),
            "reasons": list(self.reasons),
            "max_defect_probability": self.max_defect_probability,
            "clarity_probability": self.clarity_probability,
        }


def verifier_outcome(reason: str, *, severity: str = _SEVERITY_LOW) -> DecisionOutcome:
    """A_VERIFIER outcome used when no reliable analysis could be performed.

    Used for: no acceptable crop, Gemini API failure, missing answers, etc.
    An uncertain product is never marked as conforming.
    """
    return DecisionOutcome(
        verdict=_VERDICT_A_VERIFIER,
        severity=severity,
        detected_defects=(),
        reasons=(reason,),
    )


def evaluate_decision(
    scores: Mapping[str, Any], thresholds: DecisionThresholds
) -> DecisionOutcome:
    """Apply the decision rules to per-question scores.

    ``scores`` maps question key -> ``{"probability": float, "confidence": float}``
    (the shape stored in ``ProductInspection.defect_scores``).
    """
    if not isinstance(scores, Mapping):
        return verifier_outcome("invalid_scores: score payload is not a mapping")

    probabilities: dict[str, float] = {}
    missing: list[str] = []
    invalid: list[str] = []

    for key in ALL_QUESTION_KEYS:
        if key not in scores:
            missing.append(key)
            continue
        entry = scores[key]
        probability = entry.get("probability") if isinstance(entry, Mapping) else None
        if not _valid_probability(probability):
            invalid.append(key)
            continue
        probabilities[key] = float(probability)

    # Valid defect probabilities that can still be reported for transparency.
    flagged = sorted(
        (
            key
            for key in DEFECT_QUESTION_KEYS
            if key in probabilities and probabilities[key] >= thresholds.defect_verifier
        ),
        key=lambda key: (-probabilities[key], DEFECT_QUESTION_KEYS.index(key)),
    )
    valid_defect_probs = [probabilities[k] for k in DEFECT_QUESTION_KEYS if k in probabilities]
    max_defect = max(valid_defect_probs) if valid_defect_probs else None
    clarity = probabilities.get(CLARITY_QUESTION_KEY)

    # Rule 1: incomplete or invalid answers can never produce CONFORME.
    if missing or invalid:
        reasons: list[str] = []
        if missing:
            reasons.append("missing_answers: " + ", ".join(missing))
        if invalid:
            reasons.append("invalid_scores: " + ", ".join(invalid))
        return DecisionOutcome(
            verdict=_VERDICT_A_VERIFIER,
            severity=_SEVERITY_LOW,
            detected_defects=tuple(flagged),
            reasons=tuple(reasons),
            max_defect_probability=max_defect,
            clarity_probability=clarity,
        )

    assert max_defect is not None and clarity is not None  # all keys are present

    # Rule 2: clarity gate. No defect judgement on an unusable image is trusted;
    # any defect above threshold is still recorded as a signal for the reviewer.
    if clarity >= thresholds.clarity_insufficient:
        reasons = [
            f"clarity_insufficient: {QUESTION_LABELS[CLARITY_QUESTION_KEY]} "
            f"P={clarity:.3f} >= {thresholds.clarity_insufficient:.2f}"
        ]
        for key in flagged:
            if probabilities[key] >= thresholds.defect_non_conforme:
                reasons.append(
                    f"defect_signal_not_confirmed_due_to_clarity: {key} "
                    f"P={probabilities[key]:.3f} >= {thresholds.defect_non_conforme:.2f}"
                )
        return DecisionOutcome(
            verdict=_VERDICT_A_VERIFIER,
            severity=_SEVERITY_MEDIUM if flagged else _SEVERITY_LOW,
            detected_defects=tuple(flagged),
            reasons=tuple(reasons),
            max_defect_probability=max_defect,
            clarity_probability=clarity,
        )

    # Rule 3: any defect at or above the non-conformity threshold.
    severe = [key for key in flagged if probabilities[key] >= thresholds.defect_non_conforme]
    if severe:
        reasons = [
            f"defect_above_non_conforme: {key} "
            f"P={probabilities[key]:.3f} >= {thresholds.defect_non_conforme:.2f}"
            for key in severe
        ]
        # Other defects between the verification and non-conformity thresholds.
        reasons.extend(
            f"additional_defect_above_verifier: {key} "
            f"P={probabilities[key]:.3f} >= {thresholds.defect_verifier:.2f}"
            for key in flagged
            if key not in severe
        )
        return DecisionOutcome(
            verdict=_VERDICT_NON_CONFORME,
            severity=_SEVERITY_HIGH,
            detected_defects=tuple(flagged),
            reasons=tuple(reasons),
            max_defect_probability=max_defect,
            clarity_probability=clarity,
        )

    # Rule 4: suspicious defect(s) below the non-conformity threshold.
    if flagged:
        reasons = [
            f"defect_requires_verification: {key} "
            f"P={probabilities[key]:.3f} >= {thresholds.defect_verifier:.2f}"
            for key in flagged
        ]
        return DecisionOutcome(
            verdict=_VERDICT_A_VERIFIER,
            severity=_SEVERITY_MEDIUM,
            detected_defects=tuple(flagged),
            reasons=tuple(reasons),
            max_defect_probability=max_defect,
            clarity_probability=clarity,
        )

    # Rule 5: all defects clearly below the verification threshold, image usable.
    reasons = [
        f"all_defects_below_threshold: max={max_defect:.3f} < {thresholds.defect_verifier:.2f}",
        f"clarity_acceptable: P(clarity insufficient)={clarity:.3f} < {thresholds.clarity_insufficient:.2f}",
    ]
    return DecisionOutcome(
        verdict=_VERDICT_CONFORME,
        severity=_SEVERITY_NONE,
        detected_defects=(),
        reasons=tuple(reasons),
        max_defect_probability=max_defect,
        clarity_probability=clarity,
    )
