
import argparse
import json
import time

from pathlib import Path

from .tfidf_matcher import TfidfMatcher

from ai_engine.nlp.section_detector import (
    SectionDetector
)

from ai_engine.nlp.section_models import (
    SectionType
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes/tfidf"
)

REPORT_DIR = (
    ROOT_DIR / "reports/matching/tfidf"
)


PROFESSIONAL_SECTIONS = {
    SectionType.SUMMARY,
    SectionType.EXPERIENCE,
    SectionType.EDUCATION,
    SectionType.SKILLS,
    SectionType.PROJECTS,
    SectionType.CERTIFICATIONS
}


def prepare_candidate_text(text, language="en"):

    detector = SectionDetector()

    result = detector.detect(
        text,
        language
    )

    contents = [
        section.content
        for section in result.sections
        if (
            section.section_type
            in PROFESSIONAL_SECTIONS
            and section.content.strip()
        )
    ]

    if not contents:

        raise ValueError(
            "No professional candidate sections "
            "could be identified"
        )

    return "\n".join(contents)


def run_matching(
    candidate_path,
    index_dir,
    language="en",
    top_k=10,
    top_terms=10
):

    start_time = time.perf_counter()

    candidate_path = Path(candidate_path)

    candidate_text = candidate_path.read_text(
        encoding="utf-8"
    )

    candidate_text = prepare_candidate_text(
        candidate_text,
        language
    )

    print("Loading TF-IDF index...")

    matcher = TfidfMatcher.load(
        index_dir
    )

    loading_time = (
        time.perf_counter() - start_time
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

    candidate_vector = (
        matcher.transform_candidate(
            candidate_text
        )
    )

    warnings = []

    if candidate_vector.nnz == 0:

        warnings.append(
            "No candidate terms found "
            "in the indexed vocabulary"
        )

    elif not results:

        warnings.append(
            "No positive lexical similarity found"
        )

    report = {
        "algorithm": "tfidf",
        "metric": "cosine_similarity",
        "indexed_jobs": len(
            matcher.job_metadata
        ),
        "candidate_vector_terms": int(
            candidate_vector.nnz
        ),
        "returned_jobs": len(results),
        "index_loading_time": round(
            loading_time, 4
        ),
        "matching_time": round(
            matching_time, 4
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
        f"{candidate_path.stem}_tfidf.json"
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
    print("TF-IDF MATCHING RESULTS")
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

    print("\nTF-IDF MATCHING SUMMARY")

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
        description="TF-IDF job recommendation"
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
            "TF-IDF index not found. "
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
