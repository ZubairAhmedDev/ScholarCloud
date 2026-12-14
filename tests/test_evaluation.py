import pytest

from src.evaluation import (
    safe_divide,
    evaluate_screening,
)


def test_safe_divide():
    assert safe_divide(4, 5) == 0.8


def test_zero_denominator():
    assert safe_divide(1, 0) is None


def test_empty_results():
    result = evaluate_screening([])

    assert result["total_papers"] == 0
    assert result["accuracy"] is None
    assert result["recall"] is None


def test_perfect_predictions():
    papers = [
        {
            "decision": "Include",
            "human_decision": "Include",
        },
        {
            "decision": "Exclude",
            "human_decision": "Exclude",
        },
    ]

    result = evaluate_screening(papers)

    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0


def test_mixed_predictions():
    papers = [
        {
            "decision": "Include",
            "human_decision": "Include",
        },
        {
            "decision": "Include",
            "human_decision": "Exclude",
        },
        {
            "decision": "Exclude",
            "human_decision": "Include",
        },
        {
            "decision": "Exclude",
            "human_decision": "Exclude",
        },
    ]

    result = evaluate_screening(papers)

    assert result["true_positive"] == 1
    assert result["true_negative"] == 1
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1

    assert result["accuracy"] == 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1_score"] == 0.5
    assert result["human_override_rate"] == 0.5


def test_pending_human_decision():
    papers = [
        {
            "decision": "Include",
            "human_decision": "Pending",
        }
    ]

    result = evaluate_screening(papers)

    assert result["human_labeled"] == 0
    assert result["comparable_papers"] == 0
    assert result["accuracy"] is None


def test_ai_review_decision():
    papers = [
        {
            "decision": "Review",
            "human_decision": "Include",
        }
    ]

    result = evaluate_screening(papers)

    assert result["human_labeled"] == 1
    assert result["comparable_papers"] == 0
    assert result["ai_review_count"] == 1
    assert result["ai_abstentions_on_labeled"] == 1
    assert result["decision_coverage"] == 0.0


def test_evidence_verification_rate():
    papers = [
        {"evidence_verified": True},
        {"evidence_verified": True},
        {"evidence_verified": False},
        {"evidence_verified": True},
    ]

    result = evaluate_screening(papers)

    assert result["evidence_verification_rate"] == 0.75


def test_average_processing_time():
    papers = [
        {"processing_seconds": 20},
        {"processing_seconds": 40},
        {"processing_seconds": 60},
    ]

    result = evaluate_screening(papers)

    assert result["average_processing_seconds"] == 40.0


def test_partial_decision_coverage():
    papers = [
        {
            "decision": "Include",
            "human_decision": "Include",
        },
        {
            "decision": "Review",
            "human_decision": "Exclude",
        },
    ]

    result = evaluate_screening(papers)

    assert result["decision_coverage"] == pytest.approx(0.5)
    assert result["accuracy"] == 1.0
    assert result["ai_abstentions_on_labeled"] == 1
