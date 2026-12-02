
import argparse
import json
import time

from pathlib import Path

from .transformer_matcher import (
    TransformerMatcher
)

from .tfidf_ranker import (
    prepare_candidate_text
)

from .build_tfidf_index import (
    build_document
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR
    / "data/processed/indexes/transformer"
)

REPORT_DIR = (
    ROOT_DIR
    / "reports/matching/transformer"
)


def run_matching(
    candidate_path,
    index_dir,
    language="en",
    device="cpu",
    top_k=10,
    top_passages=3,
    save_passages=False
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

    print("Loading Transformer index...")

    loading_start = time.perf_counter()

    matcher = TransformerMatcher.load(
        index_dir,
        device=device
    )

    loading_time = (
        time.perf_counter()
        - loading_start
    )

    print("Performing contextual matching...")

    matching_start = time.perf_counter()

    results = matcher.rank(
        candidate_text,
        top_k=top_k
    )

    matching_time = (
        time.perf_counter()
        - matching_start
    )

    print("Generating passage explanations...")

    explanation_start = time.perf_counter()

    explanation_errors = 0

    root = ROOT_DIR.resolve()

    for result in results:

        try:

            metadata = matcher.job_metadata[
                result.job_index
            ]

            source_path = (
                ROOT_DIR
                / metadata["source_path"]
            ).resolve()

            if not source_path.is_relative_to(
                root
            ):

                raise ValueError(
                    "Invalid job source path"
                )

            job = json.loads(
                source_path.read_text(
                    encoding="utf-8"
                )
            )

            job_text = build_document(job)

            result.passage_matches = (
                matcher.explain_match(
                    candidate_text,
                    job_text,
                    top_n=top_passages
                )
            )

        except Exception as error:

            explanation_errors += 1

            print(
                f"Explanation error for "
                f"{result.job_id}: {error}"
            )

    explanation_time = (
        time.perf_counter()
        - explanation_start
    )

    chunks = matcher.split_text(
        candidate_text
    )

    warnings = []

    if not chunks:

        warnings.append(
            "No candidate passages found"
        )

    elif not results:

        warnings.append(
            "No positive semantic similarity found"
        )

    if explanation_errors:

        warnings.append(
            f"{explanation_errors} jobs "
            "could not be explained"
        )

    serialized_results = []

    for result in results:

        item = result.to_dict()

        # Keep raw CV passages out of saved reports
        # unless explicitly requested.
        if not save_passages:

            item["passage_matches"] = [
                {
                    "similarity":
                        match.similarity
                }
                for match in result.passage_matches
            ]

        serialized_results.append(item)

    report = {
        "algorithm":
            "sentence_transformer",

        "model":
            matcher.config.model_name,

        "metric":
            "cosine_similarity",

        "device":
            device,

        "indexed_jobs": len(
            matcher.job_metadata
        ),

        "vector_size":
            matcher.vector_size,

        "candidate_chunks":
            len(chunks),

        "returned_jobs":
            len(results),

        "index_loading_time": round(
            loading_time,
            4
        ),

        "matching_time": round(
            matching_time,
            4
        ),

        "explanation_time": round(
            explanation_time,
            4
        ),

        "execution_time": round(
            time.perf_counter()
            - start_time,
            4
        ),

        "warnings":
            warnings,

        "results":
            serialized_results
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
        f"{candidate_path.stem}_transformer.json"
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
    print("TRANSFORMER MATCHING RESULTS")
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
            f"Cosine similarity: "
            f"{item.cosine_score * 100:.2f}%"
        )

        print("Semantic passage similarities:")

        for passage in item.passage_matches:

            print(
                f"  Similarity: "
                f"{passage.similarity:.4f}"
            )

            if save_passages:

                print(
                    f"  Candidate: "
                    f"{passage.candidate_passage}"
                )

                print(
                    f"  Job: "
                    f"{passage.job_passage}"
                )

    print("\nTRANSFORMER MATCHING SUMMARY")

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
        description="Sentence Transformer matching"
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
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--top-passages",
        type=int,
        default=3
    )

    parser.add_argument(
        "--save-passages",
        action="store_true"
    )

    args = parser.parse_args()

    if (
        args.top_k <= 0
        or args.top_passages <= 0
    ):

        parser.error(
            "Limits must be positive"
        )

    if not args.candidate.is_file():

        parser.error(
            "Candidate file not found"
        )

    if not args.index_dir.is_dir():

        parser.error(
            "Transformer index not found"
        )

    run_matching(
        candidate_path=args.candidate,

        index_dir=args.index_dir,

        language=args.language,

        device=args.device,

        top_k=args.top_k,

        top_passages=args.top_passages,

        save_passages=args.save_passages
    )


if __name__ == "__main__":
    main()
