
import argparse
import json
import time

from pathlib import Path

from .bm25_matcher import BM25Matcher

from .tfidf_ranker import (
    prepare_candidate_text
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes/bm25"
)

REPORT_DIR = (
    ROOT_DIR / "reports/matching/bm25"
)


def run_matching(
    candidate_path,
    index_dir,
    language="en",
    top_k=10,
    top_terms=10
):

    start_time = time.perf_counter()

    candidate_path = Path(candidate_path)

    raw_text = candidate_path.read_text(
        encoding="utf-8"
    )

    candidate_text = prepare_candidate_text(
        raw_text,
        language
    )

    print("Loading BM25 index...")

    loading_start = time.perf_counter()

    matcher = BM25Matcher.load(
        index_dir
    )

    loading_time = (
        time.perf_counter() - loading_start
    )

    print("Matching candidate against jobs...")

    matching_start = time.perf_counter()

    results = matcher.rank(
        candidate_text,
        top_k=top_k,
        top_terms=top_terms
    )

    matching_time = (
        time.perf_counter() - matching_start
    )

    query_terms = matcher.get_query_terms(
        candidate_text
    )

    indexed_terms = matcher.get_query_indices(
        candidate_text
    )

    warnings = []

    if not indexed_terms:

        warnings.append(
            "No candidate terms found "
            "in the indexed vocabulary"
        )

    elif not results:

        warnings.append(
            "No positive BM25 similarity found"
        )

    report = {
        "algorithm": "bm25",

        "metric": "bm25_score",

        "k1": matcher.config.k1,

        "b": matcher.config.b,

        "indexed_jobs": len(
            matcher.job_metadata
        ),

        "candidate_unique_terms": len(
            query_terms
        ),

        "candidate_indexed_terms": len(
            indexed_terms
        ),

        "returned_jobs": len(results),

        "index_loading_time": round(
            loading_time,
            4
        ),

        "matching_time": round(
            matching_time,
            4
        ),

        "execution_time": round(
            time.perf_counter()
            - start_time,
            4
        ),

        "warnings": warnings,

        "results": [
            item.to_dict()
            for item in results
        ]
    }

    output_dir = REPORT_DIR

    if Path(index_dir).name.startswith(
        "sample_"
    ):

        output_dir = (
            REPORT_DIR / Path(index_dir).name
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / (
        f"{candidate_path.stem}_"
        f"bm25_k1_{matcher.config.k1}_"
        f"b_{matcher.config.b}.json"
    )

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("BM25 MATCHING RESULTS")
    print("=" * 70)

    for item in results:

        print(
            f"\n#{item.rank} {item.job_title}"
        )

        print(
            f"Company: "
            f"{item.company or 'Unknown'}"
        )

        print(
            f"BM25 score: "
            f"{item.bm25_score:.4f}"
        )

        print(
            f"Shared terms: "
            f"{item.shared_term_count}"
        )

        print(
            "Top contributing terms: "
            + ", ".join(
                term.term
                for term in item.top_terms
            )
        )

    print("\nBM25 MATCHING SUMMARY")

    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key != "results"
            },
            indent=4
        )
    )

    print(
        f"\nReport saved to: {output_path}"
    )

    return report


def main():

    parser = argparse.ArgumentParser(
        description="BM25 job recommendation"
    )

    parser.add_argument(
        "--candidate",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--index-dir",
        type=Path,
        default=INDEX_DIR
    )

    parser.add_argument(
        "--language",
        choices=["en", "fr"],
        default="en"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--top-terms",
        type=int,
        default=10
    )

    args = parser.parse_args()

    if args.top_k <= 0:

        parser.error(
            "--top-k must be positive"
        )

    if args.top_terms <= 0:

        parser.error(
            "--top-terms must be positive"
        )

    if not args.candidate.is_file():

        parser.error(
            "Candidate text file not found"
        )

    if not args.index_dir.is_dir():

        parser.error(
            "BM25 index not found. "
            "Build the index first."
        )

    run_matching(
        candidate_path=args.candidate,
        index_dir=args.index_dir,
        language=args.language,
        top_k=args.top_k,
        top_terms=args.top_terms
    )


if __name__ == "__main__":
    main()
