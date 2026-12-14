from unittest.mock import patch

import pytest

from src.firestore_store import (
    initialize_database,
    save_session,
    list_sessions,
    load_session,
)


@pytest.fixture
def sample_papers():
    return [{"pmid": "12345", "title": "AI in Medical Education"}]


@pytest.fixture
def sample_results():
    return [{
        "pmid": "12345",
        "decision": "Include",
        "human_decision": "Exclude",
        "reviewer_notes": "Comparator not eligible.",
        "evidence_verified": True,
    }]


@patch("src.firestore_store.get_client")
def test_initialize_database(mock_client):
    initialize_database()
    mock_client.assert_called_once()


@patch("src.firestore_store.get_client")
def test_save_session(mock_client, sample_papers, sample_results):
    session_id = save_session(
        "AI education", "Comparative studies",
        sample_papers, sample_results,
    )

    document = mock_client.return_value.collection.return_value.document.return_value
    document.set.assert_called_once()
    data = document.set.call_args.args[0]

    assert data["session_id"] == session_id
    assert data["papers"] == sample_papers
    assert data["results"] == sample_results


@patch("src.firestore_store.get_client")
def test_human_decision_preserved(mock_client, sample_papers, sample_results):
    save_session(
        "AI education", "Comparative studies",
        sample_papers, sample_results,
    )

    document = mock_client.return_value.collection.return_value.document.return_value
    result = document.set.call_args.args[0]["results"][0]

    assert result["decision"] == "Include"
    assert result["human_decision"] == "Exclude"
    assert result["reviewer_notes"] == "Comparator not eligible."


@patch("src.firestore_store.get_client")
def test_empty_history(mock_client):
    collection = mock_client.return_value.collection.return_value
    collection.order_by.return_value.select.return_value.stream.return_value = []

    assert list_sessions() == []


@patch("src.firestore_store.get_client")
def test_load_session(mock_client):
    snapshot = mock_client.return_value.collection.return_value.document.return_value.get.return_value
    snapshot.exists = True
    snapshot.to_dict.return_value = {
        "session_id": "test-session",
        "query": "Medical education",
        "papers": [],
        "results": [],
    }

    result = load_session("test-session")

    assert result["session_id"] == "test-session"
    assert result["query"] == "Medical education"


@patch("src.firestore_store.get_client")
def test_nonexistent_session(mock_client):
    snapshot = mock_client.return_value.collection.return_value.document.return_value.get.return_value
    snapshot.exists = False

    assert load_session("missing-session") is None


def test_empty_query(sample_papers, sample_results):
    with pytest.raises(ValueError):
        save_session("", "Criteria", sample_papers, sample_results)


def test_empty_criteria(sample_papers, sample_results):
    with pytest.raises(ValueError):
        save_session("AI education", "", sample_papers, sample_results)


def test_empty_results(sample_papers):
    with pytest.raises(ValueError):
        save_session("AI education", "Criteria", sample_papers, [])


def test_oversized_session(sample_results):
    papers = [{"pmid": "12345", "abstract": "x" * 950_000}]

    with pytest.raises(ValueError, match="too large"):
        save_session("AI education", "Criteria", papers, sample_results)


@patch("src.firestore_store.get_client")
def test_invalid_session_id(mock_client):
    assert load_session("") is None
    assert load_session("invalid/path") is None
    mock_client.assert_not_called()

