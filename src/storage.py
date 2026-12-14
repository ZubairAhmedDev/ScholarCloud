import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_BACKEND = os.getenv(
    "SCHOLARCLOUD_DB",
    "sqlite",
).strip().lower()


if DATABASE_BACKEND == "firestore":

    from src.firestore_store import (
        initialize_database,
        save_session,
        list_sessions,
        load_session,
    )

    DATABASE_NAME = "Google Cloud Firestore"

elif DATABASE_BACKEND == "sqlite":

    from src.database import (
        initialize_database,
        save_session,
        list_sessions,
        load_session,
    )

    DATABASE_NAME = "SQLite"

else:

    raise ValueError(
        f"Unsupported database backend: {DATABASE_BACKEND}"
    )