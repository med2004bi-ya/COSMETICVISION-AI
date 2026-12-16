"""Inspection questions sent to the Gemini Decisions API.

All seven yes/no (``noul``) questions are sent in ONE Decisions API request per
bottle. Each question is evaluated independently: the bottle may have several
simultaneous defects.

The same question keys are used in the database (``defect_scores``), in the
decision engine and in the frontend charts, so they must stay stable.
"""

from __future__ import annotations

from dataclasses import dataclass

# The six defect questions.
DEFECT_QUESTION_KEYS: tuple[str, ...] = (
    "scratches_cracks",
    "deformation",
    "cap_closure",
    "label_damage",
    "stains",
    "leakage",
)

# The seventh question: image quality gate (not a defect).
CLARITY_QUESTION_KEY = "image_clarity_insufficient"

ALL_QUESTION_KEYS: tuple[str, ...] = (*DEFECT_QUESTION_KEYS, CLARITY_QUESTION_KEY)


@dataclass(frozen=True)
class QuestionDefinition:
    """One yes/no question: P(true) is the probability that the condition holds."""

    key: str
    label: str
    instructions: str
    true_description: str
    false_description: str


INSPECTION_QUESTIONS: tuple[QuestionDefinition, ...] = (
    QuestionDefinition(
        key="scratches_cracks",
        label="Scratches & cracks",
        instructions=(
            "Does the bottle show visible scratches or cracks on its surface? "
            "Check the body, shoulder, base and cap."
        ),
        true_description=(
            "One or more visible scratches, scuff lines, cracks or crazing are visible "
            "on the bottle body, shoulder, base or cap."
        ),
        false_description=(
            "The visible bottle surface is smooth and intact; no scratch or crack is visible."
        ),
    ),
    QuestionDefinition(
        key="deformation",
        label="Deformation",
        instructions=(
            "Is the bottle visibly deformed? Check whether its shape is bent, dented, "
            "crushed, warped or otherwise out of its normal regular form."
        ),
        true_description=(
            "The bottle body, shoulder, neck or base is visibly bent, dented, crushed, "
            "warped or out of its normal shape."
        ),
        false_description=(
            "The bottle has a regular, symmetric, undistorted shape."
        ),
    ),
    QuestionDefinition(
        key="cap_closure",
        label="Cap & closure",
        instructions=(
            "Does the bottle show a cap or closure defect? Check whether the cap is "
            "missing, crooked, tilted, partially open, cracked, broken or not seated "
            "correctly on the neck."
        ),
        true_description=(
            "The cap is visibly missing, crooked, tilted, cracked, broken, partially "
            "open or clearly not seated correctly on the bottle neck."
        ),
        false_description=(
            "The cap is present, aligned and properly seated on the bottle neck."
        ),
    ),
    QuestionDefinition(
        key="label_damage",
        label="Label damage / position",
        instructions=(
            "Is the label damaged or incorrectly positioned? Check whether the label is "
            "torn, peeling, bubbling, wrinkled, stained, folded or attached crookedly, "
            "off-center or at a clearly incorrect position. Do not answer true merely "
            "because the bottle design has no label."
        ),
        true_description=(
            "The label is torn, peeling, bubbling, wrinkled, stained, folded, or "
            "attached crookedly, off-center or at a clearly incorrect position."
        ),
        false_description=(
            "The label is intact, clean, flat and properly positioned, or the bottle "
            "design has no label."
        ),
    ),
    QuestionDefinition(
        key="stains",
        label="Stains",
        instructions=(
            "Does the bottle show visible stains, dirt marks or residue on its surface?"
        ),
        true_description=(
            "Visible stains, dirt marks, smudges, dust patches or dried liquid residue "
            "are visible on the bottle body, shoulder, base or cap."
        ),
        false_description=(
            "The visible bottle surface appears clean; no stain, dirt or residue is visible."
        ),
    ),
    QuestionDefinition(
        key="leakage",
        label="Leakage",
        instructions=(
            "Is there visible leakage from the bottle? Look for liquid product oozing "
            "or dripping from the cap, neck, pump, nozzle or bottle body, or a visible "
            "liquid residue clearly coming from this bottle."
        ),
        true_description=(
            "Visible liquid product is leaking, oozing or dripping from the cap, neck, "
            "pump, nozzle or body, or a visible puddle/residue clearly comes from this bottle."
        ),
        false_description=(
            "No visible leaking product and no leakage residue coming from the bottle."
        ),
    ),
    QuestionDefinition(
        key=CLARITY_QUESTION_KEY,
        label="Image clarity insufficient",
        instructions=(
            "Is the image too blurry, too dark or overexposed, too low-resolution, too "
            "small, heavily occluded, or so cut off that the visible condition of the "
            "bottle cannot be judged reliably?"
        ),
        true_description=(
            "The bottle is blurred, badly lit, too small, heavily occluded, significantly "
            "cut off or otherwise too unclear to reliably judge its visible condition."
        ),
        false_description=(
            "The bottle is sufficiently sharp, well lit and visible to reliably judge "
            "its visible condition."
        ),
    ),
)

_QUESTION_BY_KEY: dict[str, QuestionDefinition] = {q.key: q for q in INSPECTION_QUESTIONS}

# Human-readable labels used in explanations and reports.
QUESTION_LABELS: dict[str, str] = {q.key: q.label for q in INSPECTION_QUESTIONS}


def build_inspection_questions() -> dict[str, dict]:
    """Build a fresh ``questions`` mapping for ``client.decisions.create``.

    Shape verified against the official Decisions API documentation and the
    installed ``google-genai`` SDK (``NoulQuestionParam``):
    ``{"type": "noul", "instructions": str, "criteria": {"true_description", "false_description"}}``.
    """
    return {
        question.key: {
            "type": "noul",
            "instructions": question.instructions,
            "criteria": {
                "true_description": question.true_description,
                "false_description": question.false_description,
            },
        }
        for question in INSPECTION_QUESTIONS
    }
