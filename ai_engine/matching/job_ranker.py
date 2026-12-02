
import argparse
import csv
import json
import heapq
import time

from pathlib import Path
from dataclasses import asdict

from .jaccard_matcher import JaccardMatcher


ROOT_DIR = Path(__file__).resolve().parents[2]

PROFILES_DIR = (
    ROOT_DIR / "data/processed/profiles"
)

JOBS_DIR = (
    ROOT_DIR / "data/processed/jobs"
)

JOBS_REPORT = (
    ROOT_DIR
    / "reports/jobs/job_extraction_report.csv"
)

REPORT_DIR = (
    ROOT_DIR / "reports/matching/jaccard"
)


class JobRanker:

    SUPPORTED_METRICS = {
        "jaccard_score",
        "weighted_jaccard_score",
        "coverage_score",
        "weighted_coverage_score"
    }

    def __init__(self, matcher=None):

        self.matcher = (
            matcher
            if matcher is not None
            else JaccardMatcher()
        )

    @staticmethod
    def load_json(path):

        return json.loads(
            Path(path).read_text(
                encoding="utf-8"
            )
        )

    @staticmethod
    def iter_jobs(limit=None):

        count = 0

        root = JOBS_DIR.resolve()

        with JOBS_REPORT.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                if row["status"] != "success":

                    continue

                if limit is not None and count >= limit:

                    break

                relative_path = row["output_path"]

                if not relative_path:

                    continue

                path = (
                    JOBS_DIR / relative_path
                ).resolve()

                if not path.is_relative_to(root):

                    raise ValueError(
                        f"Invalid job path: {path}"
                    )

                count += 1

                yield path

    def rank(
        self,
        candidate_profile,
        job_paths,
        top_k=10,
        metric="weighted_coverage_score"
    ):

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive"
            )

        if metric not in self.SUPPORTED_METRICS:

            raise ValueError(
                f"Unsupported metric: {metric}"
            )

        start_time = time.perf_counter()

        heap = []

        analyzed = 0
        successful = 0
        skipped = 0
        failed = 0

        errors = []

        for path in job_paths:

            analyzed += 1

            try:

                job = self.load_json(path)

                result = self.matcher.match(
                    candidate_profile,
                    job
                )

                score = getattr(
                    result,
                    metric
                )

                if (
                    result.job_skill_count == 0
                    or result.candidate_skill_count == 0
                    or score is None
                ):

                    skipped += 1

                else:

                    successful += 1

                    # A zero-overlap job is not
                    # a useful recommendation.
                    if result.matched_skill_count > 0:

                        ranked_job = {
                            "job_id":
                                job.get("job_id"),

                            "job_title":
                                job.get("job_title", ""),

                            "company":
                                job.get("company"),

                            "language":
                                job.get("language"),

                            "source_path":
                                str(path),

                            "ranking_metric":
                                metric,

                            "ranking_score":
                                score,

                            "matching":
                                result.to_dict()
                        }

                        required_coverage = (
                            result.required_coverage
                        )

                        required_evidence = (
                            required_coverage
                            if required_coverage is not None
                            else -1.0
                        )

                        # Deterministic tie-breaking.
                        key = (
                            score,
                            required_evidence,
                            result.matched_skill_count,
                            result.jaccard_score or 0.0,
                            -analyzed
                        )

                        item = (
                            key,
                            ranked_job
                        )

                        if len(heap) < top_k:

                            heapq.heappush(
                                heap,
                                item
                            )

                        elif key > heap[0][0]:

                            heapq.heapreplace(
                                heap,
                                item
                            )

            except Exception as error:

                failed += 1

                if len(errors) < 20:

                    errors.append({
                        "path": str(path),
                        "error": str(error)
                    })

            if analyzed % 10000 == 0:

                print(
                    f"Analyzed: {analyzed} | "
                    f"Success: {successful} | "
                    f"Skipped: {skipped} | "
                    f"Failed: {failed}"
                )

        ranked = [
            item[1]
            for item in sorted(
                heap,
                key=lambda item: item[0],
                reverse=True
            )
        ]

        for position, job in enumerate(
            ranked,
            start=1
        ):

            job["rank"] = position

        return {
            "algorithm": "jaccard",
            "ranking_metric": metric,

            "weights": asdict(
                self.matcher.weights
            ),

            "analyzed_jobs": analyzed,
            "successful_matches": successful,
            "skipped_jobs": skipped,
            "failed_jobs": failed,
            "returned_jobs": len(ranked),

            "execution_time": round(
                time.perf_counter() - start_time,
                3
            ),

            "results": ranked,
            "errors": errors
        }


def format_score(value):

    if value is None:

        return "N/A"

    return f"{value * 100:.2f}%"


def print_results(report):

    print("\n" + "=" * 70)
    print("JACCARD MATCHING RESULTS")
    print("=" * 70)

    for job in report["results"]:

        matching = job["matching"]

        print(
            f"\n#{job['rank']} "
            f"{job['job_title']}"
        )

        print(
            f"Company: {job['company'] or 'Unknown'}"
        )

        print(
            "Ranking score: "
            + format_score(job["ranking_score"])
        )

        print(
            "Jaccard: "
            + format_score(
                matching["jaccard_score"]
            )
        )

        print(
            "Required coverage: "
            + format_score(
                matching["required_coverage"]
            )
        )

        print(
            "Weighted coverage: "
            + format_score(
                matching["weighted_coverage_score"]
            )
        )

        print(
            "Matched skills: "
            + ", ".join(
                skill["job_label"]
                for skill in matching["matched_skills"]
            )
        )

        print(
            "Missing required skills: "
            + (
                ", ".join(
                    skill["label"]
                    for skill in (
                        matching["missing_required_skills"]
                    )
                ) or "None detected"
            )
        )

    print("\n" + "=" * 70)
    print("MATCHING SUMMARY")

    summary = {
        key: value
        for key, value in report.items()
        if key not in {"results", "errors"}
    }

    print(
        json.dumps(
            summary,
            indent=4
        )
    )


def main():

    parser = argparse.ArgumentParser(
        description="Rank jobs using Jaccard similarity"
    )

    parser.add_argument(
        "--candidate",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--metric",
        choices=sorted(
            JobRanker.SUPPORTED_METRICS
        ),
        default="weighted_coverage_score"
    )

    args = parser.parse_args()

    if args.top_k <= 0:

        parser.error(
            "--top-k must be positive"
        )

    if args.limit is not None and args.limit <= 0:

        parser.error(
            "--limit must be positive"
        )

    if not args.candidate.is_file():

        parser.error(
            "Candidate profile not found"
        )

    ranker = JobRanker()

    candidate = ranker.load_json(
        args.candidate
    )

    if not ranker.matcher.get_candidate_skills(
        candidate
    ):

        parser.error(
            "Candidate has no eligible skills"
        )

    report = ranker.rank(
        candidate_profile=candidate,

        job_paths=ranker.iter_jobs(
            limit=args.limit
        ),

        top_k=args.top_k,

        metric=args.metric
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    scope = (
        f"limit_{args.limit}"
        if args.limit is not None
        else "full"
    )

    output_path = REPORT_DIR / (
        f"{args.candidate.stem}_"
        f"{args.metric}_"
        f"{scope}.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print_results(report)

    print(
        f"\nReport saved to: {output_path}"
    )


if __name__ == "__main__":
    main()
