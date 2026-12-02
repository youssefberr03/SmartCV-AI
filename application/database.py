
import sqlite3

from pathlib import Path
from contextlib import contextmanager


ROOT_DIR = Path(__file__).resolve().parents[1]

DATABASE_PATH = (
    ROOT_DIR / "data/database/smartcv.db"
)


class Database:

    def __init__(self, path=DATABASE_PATH):

        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    @contextmanager
    def connect(self):

        connection = sqlite3.connect(
            self.path,
            timeout=30
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "PRAGMA busy_timeout = 30000"
        )

        try:

            yield connection

            connection.commit()

        except Exception:

            connection.rollback()

            raise

        finally:

            connection.close()

    def initialize(self):

        with self.connect() as connection:

            connection.execute(
                "PRAGMA journal_mode = WAL"
            )

            connection.executescript("""
                CREATE TABLE IF NOT EXISTS candidates (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    file_name TEXT NOT NULL,

                    file_hash TEXT NOT NULL UNIQUE,

                    language TEXT NOT NULL,

                    cleaned_text TEXT NOT NULL,

                    profile_json TEXT NOT NULL,

                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS jobs (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    job_id TEXT,

                    job_title TEXT NOT NULL,

                    company TEXT,

                    language TEXT,

                    source_path TEXT NOT NULL UNIQUE,

                    profile_json TEXT NOT NULL,

                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS matching_history (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    candidate_id INTEGER NOT NULL,

                    results_json TEXT NOT NULL,

                    config_json TEXT NOT NULL,

                    execution_time REAL,

                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,

                    FOREIGN KEY(candidate_id)
                        REFERENCES candidates(id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_title
                    ON jobs(job_title);

                CREATE INDEX IF NOT EXISTS idx_jobs_company
                    ON jobs(company);

                CREATE INDEX IF NOT EXISTS idx_jobs_language
                    ON jobs(language);

                CREATE INDEX IF NOT EXISTS idx_history_candidate
                    ON matching_history(candidate_id);
            """)

        print(
            f"Database initialized: {self.path}"
        )

    def get_statistics(self):

        with self.connect() as connection:

            statistics = {}

            for table in (
                "candidates",
                "jobs",
                "matching_history"
            ):

                statistics[table] = (
                    connection.execute(
                        f"SELECT COUNT(*) FROM {table}"
                    ).fetchone()[0]
                )

        return statistics


if __name__ == "__main__":

    database = Database()

    database.initialize()

    print(database.get_statistics())
