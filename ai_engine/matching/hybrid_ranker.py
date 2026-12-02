
import argparse
import json
import time

from pathlib import Path
from dataclasses import asdict

from .hybrid_models import HybridConfig
from .hybrid_matcher import HybridMatcher
from .tfidf_ranker import prepare_candidate_text

from ai_engine.recommendations.recommendation_engine import (
    RecommendationEngine
)


ROOT_DIR = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    ROOT_DIR / "reports/matching/hybrid"
)

CONFIG_PATH = (
    ROOT_DIR / "configs/hybrid_weights.json"
)


def load_config():

    if not CONFIG_PATH.is_file():

        return HybridConfig()

    values = json.loads(
        CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    return HybridConfig(**values)


def run_matching(
    candidate_path,
    profile_path,
    language="en",
    device="cpu",
    top_k=10,
    use_qdrant=True
):

    start_time = time.perf_counter()

    candidate_path = Path(candidate_path)

    profile_path = Path(profile_path)

    candidate_text = prepare_candidate_text(
        candidate_path.read_text(
            encoding="utf-8"
        ),
        language
    )

    candidate_profile = json.loads(
        profile_path.read_text(
            encoding="utf-8"
        )
    )

    config = load_config()

    loading_start = time.perf_counter()

    matcher = HybridMatcher(
        config=config,
        device=device,
        use_qdrant=use_qdrant
    )

    loading_time = (
        time.perf_counter() - loading_start
    )

    print("\nPerforming hybrid matching...")

    results = matcher.rank(
        candidate_text,
        candidate_profile,
        top_k=top_k
    )

    recommender = RecommendationEngine()

    results = recommender.enrich(
        candidate_profile,
        results
    )

    report = {
        "algorithm": "weighted_rrf_hybrid",

        "config": asdict(config),

        "vector_backend": (
            "qdrant"
            if use_qdrant
            else "numpy"
        ),

        "loading_time_s": round(
            loading_time, 4
        ),

        **matcher.last_statistics,

        "execution_time_s": round(
            time.perf_counter() - start_time,
            4
        ),

        "results": [
            result.to_dict()
            for result in results
        ]
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = REPORT_DIR / (
        f"{candidate_path.stem}_hybrid.json"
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
    print("HYBRID MATCHING RESULTS")
    print("=" * 70)

    for result in results:

        print(
            f"\n#{result.rank} "
            f"{result.job_title}"
        )

        print(
            f"Company: "
            f"{result.company or 'Unknown'}"
        )

        print(
            f"Hybrid RRF score: "
            f"{result.hybrid_score:.6f}"
        )

        print(
            f"Algorithm ranks: "
            f"{result.algorithm_ranks}"
        )

        if result.required_coverage is not None:

            print(
                f"Required skill coverage: "
                f"{result.required_coverage:.2%}"
            )

        else:

            print(
                "Required skill coverage: Unknown"
            )

        print(
            f"Assessment: "
            f"{result.recommendation['assessment']}"
        )

        print("Matched skills:")

        for skill in recommender.get_skill_labels(
            result.matched_skills
        ):

            print(f"  + {skill}")

        print("Missing required skills:")

        for skill in recommender.get_skill_labels(
            result.missing_required_skills
        ):

            print(f"  - {skill}")

    print("\nHYBRID MATCHING SUMMARY")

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


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--candidate",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--profile",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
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
        "--no-qdrant",
        action="store_true"
    )

    args = parser.parse_args()

    run_matching(
        candidate_path=args.candidate,
        profile_path=args.profile,
        language=args.language,
        device=args.device,
        top_k=args.top_k,
        use_qdrant=not args.no_qdrant
    )
