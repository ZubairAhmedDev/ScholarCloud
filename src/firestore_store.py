import json
import os
import uuid

from datetime import datetime, timezone
from functools import lru_cache

from google.cloud import firestore


COLLECTION_NAME = "research_sessions"

GOOGLE_CLOUD_PROJECT = os.getenv(
    "GOOGLE_CLOUD_PROJECT",
    "scholarcloud-517623",
)


@lru_cache(maxsize=1)
def get_client():
    """Create and reuse the Firestore client."""

    return firestore.Client(
        project=GOOGLE_CLOUD_PROJECT,
        database="(default)",
    )


def initialize_database():
    """Initialize the Firestore client."""

    get_client()


def save_session(
    query: str,
    criteria: str,
    papers: list,
    results: list,
) -> str:
    """Save a complete research session in Firestore."""

    if not query.strip():
        raise ValueError("Research query cannot be empty.")

    if not criteria.strip():
        raise ValueError("Eligibility criteria cannot be empty.")

    if not results:
        raise ValueError("No screening results to save.")

    session_id = str(uuid.uuid4())

    created_at = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    session = {
        "session_id": session_id,
        "query": query,
        "criteria": criteria,
        "papers": papers,
        "results": results,
        "created_at": created_at,
    }

    # Reject oversized research sessions before uploading.
    payload_size = len(
        json.dumps(
            session,
            ensure_ascii=False,
        ).encode("utf-8")
    )

    if payload_size > 900_000:
        raise ValueError(
            "Research session is too large. "
            "Please analyze fewer publications."
        )

    get_client().collection(
        COLLECTION_NAME
    ).document(
        session_id
    ).set(
        session,
        timeout=30,
    )

    return session_id


def list_sessions() -> list[dict]:
    """Retrieve saved research session summaries."""

    documents = (
        get_client()
        .collection(COLLECTION_NAME)
        .order_by(
            "created_at",
            direction=firestore.Query.DESCENDING,
        )
        .select([
            "session_id",
            "query",
            "criteria",
            "created_at",
        ])
        .stream(timeout=30)
    )

    return [
        document.to_dict()
        for document in documents
    ]


def load_session(
    session_id: str,
) -> dict | None:
    """Restore a complete research session."""

    if not session_id or "/" in session_id:
        return None

    document = (
        get_client()
        .collection(COLLECTION_NAME)
        .document(session_id)
        .get(timeout=30)
    )

    if not document.exists:
        return None

    return document.to_dict()