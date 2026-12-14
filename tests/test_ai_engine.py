
import json
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from src.ai_engine import (
    normalize_text,
    validate_evidence,
    analyze_paper,
)


@pytest.fixture
def sample_paper():
    return {
        "pmid": "12345",
        "title": "AI in Medical Education",
        "abstract": (
            "This study was a randomized controlled trial. "
            "The study involved 33 medical students."
        ),
        "year": "2025",
        "languages": ["eng"],
        "publication_types": [
            "Randomized Controlled Trial"
        ],
    }


@pytest.fixture
def sample_analysis():
    return {
        "summary": "A randomized controlled study.",
        "decision": "Include",
        "reason": "Meets eligibility criteria.",
        "population": "Medical students",
        "methodology": "Randomized controlled trial",
        "intervention": "AI-assisted learning",
        "comparator": "Traditional learning",
        "outcomes": "Learning performance",
        "evidence": "The study involved 33 medical students.",
    }


def test_normalize_case():
    assert normalize_text("MEDICAL AI") == "medical ai"


def test_normalize_whitespace():
    assert normalize_text("Medical   AI\nStudy") == (
        "medical ai study"
    )


def test_normalize_unicode():
    assert normalize_text("Student\u2019s learning") == (
        "student's learning"
    )


def test_valid_evidence():
    assert validate_evidence(
        "randomized controlled trial",
        "This was a randomized controlled trial.",
    )


def test_fabricated_evidence():
    assert not validate_evidence(
        "500 participants",
        "The study involved 33 students.",
    )


def test_empty_evidence():
    assert not validate_evidence(
        "",
        "Medical education study.",
    )


def test_whitespace_evidence():
    assert not validate_evidence(
        "   ",
        "Medical education study.",
    )


def test_normalized_evidence():
    assert validate_evidence(
        "Student's learning",
        "Student\u2019s learning",
    )


def test_empty_criteria(sample_paper):
    with pytest.raises(ValueError):
        analyze_paper(sample_paper, "")


@patch("src.ai_engine.Client")
def test_missing_abstract(mock_client, sample_paper):
    sample_paper["abstract"] = ""

    result = analyze_paper(
        sample_paper,
        "Include comparative studies.",
    )

    assert result["decision"] == "Review"
    assert result["evidence_verified"] is False
    assert result["original_ai_decision"] is None

    mock_client.assert_not_called()


@patch("src.ai_engine.Client")
def test_valid_ai_response(
    mock_client,
    sample_paper,
    sample_analysis,
):
    response = Mock()
    response.message.content = json.dumps(sample_analysis)

    mock_client.return_value.chat.return_value = response

    result = analyze_paper(
        sample_paper,
        "Include comparative studies.",
    )

    assert result["decision"] == "Include"
    assert result["original_ai_decision"] == "Include"
    assert result["evidence_verified"] is True
    assert result["evidence"] == sample_analysis["evidence"]


@patch("src.ai_engine.Client")
def test_unsupported_ai_evidence(
    mock_client,
    sample_paper,
    sample_analysis,
):
    sample_analysis["evidence"] = (
        "The study involved 500 participants."
    )

    response = Mock()
    response.message.content = json.dumps(sample_analysis)

    mock_client.return_value.chat.return_value = response

    result = analyze_paper(
        sample_paper,
        "Include comparative studies.",
    )

    assert result["original_ai_decision"] == "Include"
    assert result["decision"] == "Review"
    assert result["evidence_verified"] is False
    assert result["evidence"] == ""


@patch("src.ai_engine.Client")
def test_invalid_ai_decision(
    mock_client,
    sample_paper,
    sample_analysis,
):
    sample_analysis["decision"] = "Unknown"

    response = Mock()
    response.message.content = json.dumps(sample_analysis)

    mock_client.return_value.chat.return_value = response

    with pytest.raises(ValidationError):
        analyze_paper(
            sample_paper,
            "Include comparative studies.",
        )


@patch("src.ai_engine.Client")
def test_ollama_connection_failure(
    mock_client,
    sample_paper,
):
    mock_client.return_value.chat.side_effect = (
        ConnectionError("Ollama unavailable")
    )

    with pytest.raises(ConnectionError):
        analyze_paper(
            sample_paper,
            "Include comparative studies.",
        )
