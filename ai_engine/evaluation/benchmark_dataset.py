
import json
import random

from pathlib import Path
from collections import defaultdict


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data/raw/matching"


class BenchmarkDataset:

    def __init__(self, data_dir=DATA_DIR):

        self.data_dir = Path(data_dir)

        self.resumes = {}
        self.jobs = {}
        self.relevance = defaultdict(set)

    @staticmethod
    def read_jsonl(path):

        records = []

        with Path(path).open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            for line_number, line in enumerate(
                file,
                start=1
            ):

                if not line.strip():
                    continue

                try:

                    records.append(
                        json.loads(line)
                    )

                except json.JSONDecodeError as error:

                    raise ValueError(
                        f"Invalid JSON in {path}, "
                        f"line {line_number}"
                    ) from error

        return records

    @staticmethod
    def index_records(records, id_field):

        indexed = {}

        for record in records:

            identifier = record[id_field]

            if identifier in indexed:

                raise ValueError(
                    f"Duplicate ID: {identifier}"
                )

            indexed[identifier] = record

        return indexed

    def load(self):

        resumes = self.read_jsonl(
            self.data_dir / "resumes.jsonl"
        )

        jobs = self.read_jsonl(
            self.data_dir / "jobs.jsonl"
        )

        matches = self.read_jsonl(
            self.data_dir / "matches.jsonl"
        )

        self.resumes = self.index_records(
            resumes,
            "resume_id"
        )

        self.jobs = self.index_records(
            jobs,
            "job_id"
        )

        self.relevance.clear()

        seen_jobs = set()

        for match in matches:

            job_id = match["job_id"]

            if job_id not in self.jobs:

                raise ValueError(
                    f"Unknown job ID: {job_id}"
                )

            if job_id in seen_jobs:

                raise ValueError(
                    f"Duplicate match record: {job_id}"
                )

            seen_jobs.add(job_id)

            resume_ids = match[
                "relevant_resume_ids"
            ]

            if len(resume_ids) != len(set(resume_ids)):

                raise ValueError(
                    f"Duplicate relevance labels: {job_id}"
                )

            for resume_id in resume_ids:

                if resume_id not in self.resumes:

                    raise ValueError(
                        f"Unknown resume ID: {resume_id}"
                    )

                self.relevance[resume_id].add(
                    job_id
                )

        if seen_jobs != set(self.jobs):

            raise ValueError(
                "Missing relevance records for jobs"
            )

        if not self.relevance:

            raise ValueError(
                "No relevance labels found"
            )

        return self

    def sample_candidates(
        self,
        limit=100,
        seed=42
    ):

        if limit <= 0:

            raise ValueError(
                "Candidate limit must be positive"
            )

        eligible = sorted(
            self.relevance.keys()
        )

        generator = random.Random(seed)

        return generator.sample(
            eligible,
            min(limit, len(eligible))
        )

    @staticmethod
    def resume_to_text(resume):

        parts = [
            resume.get("role", ""),

            resume.get("seniority", ""),

            resume.get("industry", ""),

            resume.get("summary", ""),

            str(resume.get("education", "")),

            (
                f"{resume.get('years_experience', 0)} "
                "years of experience"
            ),

            "Skills: " + ", ".join(
                resume.get("skills", [])
            ),

            *resume.get(
                "experience_bullets", []
            )
        ]

        return "\n".join(
            str(part)
            for part in parts
            if part
        )

    @staticmethod
    def job_to_text(job):

        parts = [
            job.get("job_title", ""),

            job.get("seniority", ""),

            job.get("industry", ""),

            job.get("description", ""),

            "Required skills: " + ", ".join(
                job.get("must_have_skills", [])
            ),

            "Preferred skills: " + ", ".join(
                job.get("nice_to_have_skills", [])
            ),

            *job.get("responsibilities", []),

            *job.get("requirements", [])
        ]

        return "\n".join(
            str(part)
            for part in parts
            if part
        )

    @staticmethod
    def skill_records(skills):

        indexed = {}

        for skill in skills:

            normalized = " ".join(
                skill.casefold().split()
            )

            if normalized:

                identifier = (
                    f"benchmark:{normalized}"
                )

                indexed[identifier] = {
                    "id": identifier,
                    "label": skill
                }

        return list(indexed.values())

    def candidate_profile(self, resume):

        return {
            "skills": self.skill_records(
                resume.get("skills", [])
            ),

            "negated_skills": [],

            "learning_skills": [],

            "interest_skills": [],

            "conflicting_skills": []
        }

    def job_profile(self, job):

        return {
            "required_skills": self.skill_records(
                job.get("must_have_skills", [])
            ),

            "preferred_skills": self.skill_records(
                job.get("nice_to_have_skills", [])
            ),

            "unspecified_skills": [],

            "conflicting_skills": []
        }

    def get_statistics(self):

        pairs = sum(
            len(job_ids)
            for job_ids in self.relevance.values()
        )

        return {
            "resume_count": len(self.resumes),

            "job_count": len(self.jobs),

            "relevance_pairs": pairs,

            "eligible_candidates": len(
                self.relevance
            ),

            "candidates_without_labels": (
                len(self.resumes)
                - len(self.relevance)
            ),

            "average_relevant_jobs": (
                pairs / len(self.relevance)
                if self.relevance else 0
            )
        }


if __name__ == "__main__":

    dataset = BenchmarkDataset().load()

    print(
        json.dumps(
            dataset.get_statistics(),
            indent=4
        )
    )
