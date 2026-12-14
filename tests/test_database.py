import pytest

from src.database import (
    initialize_database,
    save_session,
    list_sessions,
    load_session,
)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test_scholarcloud.db"


@pytest.fixture
def papers():
    return [
        {
            "pmid": "12345",
            "title": "AI in Medical Education",
        }
    ]


@pytest.fixture
def results():
    return [
        {
            "pmid": "12345",
            "decision": "Include",
            "human_decision": "Exclude",
            "reviewer_notes": "Secondary research",
        }
    ]


def test_initialize_database(db_path):
    initialize_database(db_path)
    assert db_path.exists()


def test_empty_history(db_path):
    assert list_sessions(db_path) == []


def test_save_and_load_session(db_path, papers, results):
    session_id = save_session(
        "Medical AI",
        "Include comparative studies.",
        papers,
        results,
        db_path,
    )

    saved = load_session(session_id, db_path)

    assert saved["query"] == "Medical AI"
    assert saved["papers"] == papers
    assert saved["results"] == results


def test_human_decision_preserved(db_path, papers, results):
    session_id = save_session(
        "Medical AI",
        "Include comparative studies.",
        papers,
        results,
        db_path,
    )

    saved = load_session(session_id, db_path)

    assert saved["results"][0]["decision"] == "Include"
    assert saved["results"][0]["human_decision"] == "Exclude"
    assert saved["results"][0]["reviewer_notes"] == "Secondary research"


def test_multiple_sessions(db_path, papers, results):
    first = save_session(
        "Medical AI", "Criteria one",
        papers, results, db_path,
    )

    second = save_session(
        "Dental AI", "Criteria two",
        papers, results, db_path,
    )

    assert first != second
    assert len(list_sessions(db_path)) == 2


def test_nonexistent_session(db_path):
    assert load_session("invalid-id", db_path) is None


def test_empty_query(db_path, papers, results):
    with pytest.raises(ValueError):
        save_session(
            "", "Include comparative studies.",
            papers, results, db_path,
        )


def test_empty_results(db_path, papers):
    with pytest.raises(ValueError):
        save_session(
            "Medical AI", "Include comparative studies.",
            papers, [], db_path,
        )


def test_empty_criteria(db_path, papers, results):
    with pytest.raises(ValueError):
        save_session(
            "Medical AI", "",
            papers, results, db_path,
        )
