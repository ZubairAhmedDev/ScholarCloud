
import json
import sqlite3
import uuid

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


DATABASE_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "scholarcloud.db"
)


def initialize_database(db_path=DATABASE_PATH):
    """Create the research session database."""

    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS research_sessions (
                    session_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    criteria TEXT NOT NULL,
                    papers TEXT NOT NULL,
                    results TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)


def save_session(
    query: str,
    criteria: str,
    papers: list,
    results: list,
    db_path=DATABASE_PATH,
) -> str:
    """Save a complete research session."""

    if not query.strip():
        raise ValueError("Research query cannot be empty.")

    if not criteria.strip():
        raise ValueError("Eligibility criteria cannot be empty.")

    if not results:
        raise ValueError("No screening results to save.")

    initialize_database(db_path)

    session_id = str(uuid.uuid4())

    created_at = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            connection.execute("""
                INSERT INTO research_sessions (
                    session_id,
                    query,
                    criteria,
                    papers,
                    results,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                query,
                criteria,
                json.dumps(papers, ensure_ascii=False),
                json.dumps(results, ensure_ascii=False),
                created_at,
            ))

    return session_id


def list_sessions(db_path=DATABASE_PATH) -> list[dict]:
    """Retrieve saved research session summaries."""

    initialize_database(db_path)

    with closing(sqlite3.connect(db_path)) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT
                session_id,
                query,
                criteria,
                created_at
            FROM research_sessions
            ORDER BY created_at DESC, rowid DESC
        """).fetchall()

    return [dict(row) for row in rows]


def load_session(
    session_id: str,
    db_path=DATABASE_PATH,
) -> dict | None:
    """Retrieve a complete saved research session."""

    initialize_database(db_path)

    with closing(sqlite3.connect(db_path)) as connection:

        connection.row_factory = sqlite3.Row

        row = connection.execute("""
            SELECT *
            FROM research_sessions
            WHERE session_id = ?
        """, (session_id,)).fetchone()

    if row is None:
        return None

    session = dict(row)

    session["papers"] = json.loads(session["papers"])
    session["results"] = json.loads(session["results"])

    return session
