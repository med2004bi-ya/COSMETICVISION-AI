"""Tests for the inspection question definitions."""

from __future__ import annotations

from app.services.questions import (
    ALL_QUESTION_KEYS,
    CLARITY_QUESTION_KEY,
    DEFECT_QUESTION_KEYS,
    INSPECTION_QUESTIONS,
    QUESTION_LABELS,
    build_inspection_questions,
)


def test_seven_questions_six_defects_and_one_clarity():
    assert len(DEFECT_QUESTION_KEYS) == 6
    assert len(ALL_QUESTION_KEYS) == 7
    assert CLARITY_QUESTION_KEY not in DEFECT_QUESTION_KEYS
    assert ALL_QUESTION_KEYS[-1] == CLARITY_QUESTION_KEY
    assert len(set(ALL_QUESTION_KEYS)) == 7
    assert [q.key for q in INSPECTION_QUESTIONS] == list(ALL_QUESTION_KEYS)
    assert set(QUESTION_LABELS) == set(ALL_QUESTION_KEYS)


def test_question_keys_match_decision_api_constraints():
    # Decisions API question keys must match [A-Za-z0-9_-]+ and be <= 64 chars.
    for key in ALL_QUESTION_KEYS:
        assert len(key) <= 64
        assert all(ch.isalnum() or ch in "_-" for ch in key)


def test_request_payload_shape_matches_sdk_schema():
    questions = build_inspection_questions()
    assert set(questions) == set(ALL_QUESTION_KEYS)
    for key, question in questions.items():
        assert set(question) == {"type", "instructions", "criteria"}
        assert question["type"] == "noul"
        assert isinstance(question["instructions"], str) and question["instructions"].strip()
        criteria = question["criteria"]
        assert set(criteria) == {"true_description", "false_description"}
        assert criteria["true_description"].strip()
        assert criteria["false_description"].strip()
        assert key in QUESTION_LABELS


def test_build_returns_fresh_copy_each_call():
    first = build_inspection_questions()
    first["stains"]["instructions"] = "MUTATED"
    second = build_inspection_questions()
    assert second["stains"]["instructions"] != "MUTATED"
