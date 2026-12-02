
import json

from .database import Database


class CandidateRepository:

    def __init__(self, database):

        self.database = database

    def save(
        self,
        file_name,
        file_hash,
        language,
        cleaned_text,
        profile
    ):

        with self.database.connect() as connection:

            connection.execute("""
                INSERT INTO candidates (
                    file_name,
                    file_hash,
                    language,
                    cleaned_text,
                    profile_json
                )
                VALUES (?, ?, ?, ?, ?)

                ON CONFLICT(file_hash)
                DO UPDATE SET
                    file_name = excluded.file_name,
                    language = excluded.language,
                    cleaned_text = excluded.cleaned_text,
                    profile_json = excluded.profile_json
            """, (
                file_name,
                file_hash,
                language,
                cleaned_text,
                json.dumps(
                    profile,
                    ensure_ascii=False
                )
            ))

            row = connection.execute("""
                SELECT id
                FROM candidates
                WHERE file_hash = ?
            """, (file_hash,)).fetchone()

            return row["id"]

    def get(self, candidate_id):

        with self.database.connect() as connection:

            row = connection.execute("""
                SELECT *
                FROM candidates
                WHERE id = ?
            """, (candidate_id,)).fetchone()

        if row is None:

            return None

        candidate = dict(row)

        candidate["profile"] = json.loads(
            candidate.pop("profile_json")
        )

        return candidate

    def find_by_hash(self, file_hash):

        with self.database.connect() as connection:

            row = connection.execute("""
                SELECT id
                FROM candidates
                WHERE file_hash = ?
            """, (file_hash,)).fetchone()

        if row is None:

            return None

        return self.get(row["id"])

    def list_all(self):

        with self.database.connect() as connection:

            rows = connection.execute("""
                SELECT
                    id,
                    file_name,
                    language,
                    created_at
                FROM candidates
                ORDER BY id DESC
            """).fetchall()

        return [dict(row) for row in rows]

    def delete(self, candidate_id):

        with self.database.connect() as connection:

            cursor = connection.execute("""
                DELETE FROM candidates
                WHERE id = ?
            """, (candidate_id,))

            return cursor.rowcount > 0


class JobRepository:

    def __init__(self, database):

        self.database = database

    def save_many(self, jobs):

        records = [
            (
                job.get("job_id"),
                job.get("job_title", ""),
                job.get("company"),
                job.get("language", "unknown"),
                job["source_path"],
                json.dumps(
                    job["profile"],
                    ensure_ascii=False
                )
            )
            for job in jobs
        ]

        with self.database.connect() as connection:

            connection.executemany("""
                INSERT INTO jobs (
                    job_id,
                    job_title,
                    company,
                    language,
                    source_path,
                    profile_json
                )
                VALUES (?, ?, ?, ?, ?, ?)

                ON CONFLICT(source_path)
                DO UPDATE SET
                    job_id = excluded.job_id,
                    job_title = excluded.job_title,
                    company = excluded.company,
                    language = excluded.language,
                    profile_json = excluded.profile_json
            """, records)

    def get(self, job_id):

        with self.database.connect() as connection:

            row = connection.execute("""
                SELECT *
                FROM jobs
                WHERE id = ?
            """, (job_id,)).fetchone()

        if row is None:

            return None

        job = dict(row)

        job["profile"] = json.loads(
            job.pop("profile_json")
        )

        return job

    def search(
        self,
        keyword="",
        language=None,
        limit=50,
        offset=0
    ):

        limit = min(max(int(limit), 1), 200)

        offset = max(int(offset), 0)

        query = """
            SELECT
                id,
                job_id,
                job_title,
                company,
                language,
                source_path
            FROM jobs

            WHERE (
                job_title LIKE ?
                OR company LIKE ?
            )
        """

        pattern = f"%{keyword.strip()}%"

        parameters = [pattern, pattern]

        if language:

            query += " AND language = ?"

            parameters.append(language)

        query += """
            ORDER BY job_title, id
            LIMIT ? OFFSET ?
        """

        parameters.extend([
            limit,
            offset
        ])

        with self.database.connect() as connection:

            rows = connection.execute(
                query,
                parameters
            ).fetchall()

        return [dict(row) for row in rows]

    def count(self):

        with self.database.connect() as connection:

            return connection.execute("""
                SELECT COUNT(*) FROM jobs
            """).fetchone()[0]


class HistoryRepository:

    def __init__(self, database):

        self.database = database

    def save(
        self,
        candidate_id,
        results,
        config,
        execution_time
    ):

        with self.database.connect() as connection:

            cursor = connection.execute("""
                INSERT INTO matching_history (
                    candidate_id,
                    results_json,
                    config_json,
                    execution_time
                )
                VALUES (?, ?, ?, ?)
            """, (
                candidate_id,
                json.dumps(
                    results,
                    ensure_ascii=False
                ),
                json.dumps(
                    config,
                    ensure_ascii=False
                ),
                execution_time
            ))

            return cursor.lastrowid

    def list_all(
        self,
        candidate_id=None,
        limit=50
    ):

        query = """
            SELECT
                h.id,
                h.candidate_id,
                c.file_name,
                h.execution_time,
                h.created_at

            FROM matching_history h

            JOIN candidates c
                ON c.id = h.candidate_id
        """

        parameters = []

        if candidate_id is not None:

            query += " WHERE h.candidate_id = ?"

            parameters.append(candidate_id)

        query += """
            ORDER BY h.id DESC
            LIMIT ?
        """

        parameters.append(
            min(max(int(limit), 1), 200)
        )

        with self.database.connect() as connection:

            rows = connection.execute(
                query,
                parameters
            ).fetchall()

        return [dict(row) for row in rows]

    def get(self, history_id):

        with self.database.connect() as connection:

            row = connection.execute("""
                SELECT *
                FROM matching_history
                WHERE id = ?
            """, (history_id,)).fetchone()

        if row is None:

            return None

        history = dict(row)

        history["results"] = json.loads(
            history.pop("results_json")
        )

        history["config"] = json.loads(
            history.pop("config_json")
        )

        return history

    def delete(self, history_id):

        with self.database.connect() as connection:

            cursor = connection.execute("""
                DELETE FROM matching_history
                WHERE id = ?
            """, (history_id,))

            return cursor.rowcount > 0
