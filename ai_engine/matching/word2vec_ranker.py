
import argparse
import json
import time

from pathlib import Path

import numpy as np

from .word2vec_matcher import (
    Word2VecMatcher,
    tokenize_document
)

from .tfidf_ranker import (
    prepare_candidate_text
)

from .build_tfidf_index import (
    build_document
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes/word2vec"
)

REPORT_DIR = (
    ROOT_DIR / "reports/matching/word2vec"
)


def explore_word(
    matcher,
    word,
    top_n=10
):

    print("\n" + "=" * 70)

    print(
        f"SEMANTIC NEIGHBORS OF: {word}"
    )

    print("=" * 70)

    try:

        results = matcher.most_similar(
            word,
            top_n=top_n
        )

    except KeyError:

        print(
            "Word not found in vocabulary"
        )

        return []

    for rank, item in enumerate(
        results,
        start=1
    ):

        print(
            f"{rank:2d}. "
            f"{item['word']:<25} "
            f"{item['similarity']:.4f}"
        )

    return results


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

    print("Loading Word2Vec index...")

    loading_start = time.perf_counter()

    matcher = Word2VecMatcher.load(
        index_dir
    )

    loading_time = (
        time.perf_counter() - loading_start
    )

    print("Performing semantic matching...")

    matching_start = time.perf_counter()

    results = matcher.rank(
        candidate_text,
        top_k=top_k
    )

    matching_time = (
        time.perf_counter() - matching_start
    )

    print("Generating semantic explanations...")

    explanation_start = time.perf_counter()

    root = ROOT_DIR.resolve()

    metadata_by_id = {
        str(item.get("job_id")): item
        for item in matcher.job_metadata
        if item.get("job_id") is not None
    }

    explanation_errors = 0

    for result in results:

        try:

            metadata = metadata_by_id.get(
                str(result.job_id)
            )

            if metadata is None:

                explanation_errors += 1
                continue

            source_path = (
                ROOT_DIR
                / metadata["source_path"]
            ).resolve()

            if not source_path.is_relative_to(root):

                raise ValueError(
                    "Invalid job source path"
                )

            job = json.loads(
                source_path.read_text(
                    encoding="utf-8"
                )
            )

            job_text = build_document(job)

            result.semantic_matches = (
                matcher.explain_match(
                    candidate_text,
                    job_text,
                    top_n=top_terms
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

    candidate_terms = set(
        tokenize_document(candidate_text)
    )

    indexed_terms = (
        candidate_terms
        & set(matcher.vocabulary)
    )

    candidate_vector = matcher.embed_text(
        candidate_text
    )

    warnings = []

    if not indexed_terms:

        warnings.append(
            "No candidate terms found "
            "in Word2Vec vocabulary"
        )

    elif not np.any(candidate_vector):

        warnings.append(
            "Candidate embedding is zero"
        )

    if explanation_errors:

        warnings.append(
            f"{explanation_errors} jobs could "
            "not be explained"
        )

    vocabulary_coverage = (
        len(indexed_terms) / len(candidate_terms)
        if candidate_terms
        else 0.0
    )

    report = {
        "algorithm": "word2vec",

        "metric": "cosine_similarity",

        "indexed_jobs": len(
            matcher.job_metadata
        ),

        "vector_size":
            matcher.config.vector_size,

        "candidate_unique_terms": len(
            candidate_terms
        ),

        "candidate_indexed_terms": len(
            indexed_terms
        ),

        "vocabulary_coverage":
            vocabulary_coverage,

        "returned_jobs": len(results),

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
            time.perf_counter() - start_time,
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
        f"{candidate_path.stem}_word2vec.json"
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
    print("WORD2VEC MATCHING RESULTS")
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

        print("Semantic associations:")

        for association in item.semantic_matches:

            print(
                f"  {association.candidate_term}"
                f" <-> {association.job_term}"
                f" : {association.similarity:.4f}"
            )

    print("\nWORD2VEC MATCHING SUMMARY")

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
        description="Word2Vec semantic matching"
    )

    parser.add_argument(
        "--candidate",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--word",
        type=str,
        default=None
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

    if (
        args.candidate is None
        and args.word is None
    ):

        parser.error(
            "Provide --candidate or --word"
        )

    if args.top_k <= 0 or args.top_terms <= 0:

        parser.error(
            "Limits must be positive"
        )

    if not args.index_dir.is_dir():

        parser.error(
            "Word2Vec index not found"
        )

    if args.word is not None:

        matcher = Word2VecMatcher.load(
            args.index_dir
        )

        explore_word(
            matcher,
            args.word,
            top_n=args.top_k
        )

    if args.candidate is not None:

        if not args.candidate.is_file():

            parser.error(
                "Candidate text file not found"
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
