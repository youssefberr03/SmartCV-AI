
import argparse
import gc
import json
import random
import time

from pathlib import Path
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .run_benchmark import MatchingBenchmark
from .ranking_metrics import evaluate_ranking

from ai_engine.matching.hybrid_matcher import (
    weighted_rrf
)

from ai_engine.matching.hybrid_models import (
    HybridConfig
)


ROOT_DIR = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    ROOT_DIR / "reports/evaluation/hybrid"
)

CONFIG_PATH = (
    ROOT_DIR / "configs/hybrid_weights.json"
)

BASELINE_REPORT = (
    ROOT_DIR
    / "reports/evaluation/matching_benchmark"
    / "candidates_100/seed_42"
    / "benchmark_summary.json"
)

ALGORITHMS = (
    "tfidf",
    "bm25",
    "word2vec",
    "transformer",
    "jaccard"
)

DEPTH = 200


def build_configurations():

    return {
        "initial_hybrid": {
            "tfidf": 0.30,
            "bm25": 0.30,
            "jaccard": 0.25,
            "word2vec": 0.05,
            "transformer": 0.10
        },

        "equal_weights": {
            name: 0.20
            for name in ALGORITHMS
        },

        "lexical_dominant": {
            "tfidf": 0.40,
            "bm25": 0.40,
            "jaccard": 0.15,
            "word2vec": 0.00,
            "transformer": 0.05
        },

        "skills_dominant": {
            "tfidf": 0.20,
            "bm25": 0.20,
            "jaccard": 0.50,
            "word2vec": 0.05,
            "transformer": 0.05
        },

        "semantic_dominant": {
            "tfidf": 0.20,
            "bm25": 0.15,
            "jaccard": 0.15,
            "word2vec": 0.10,
            "transformer": 0.40
        },

        "lexical_only": {
            "tfidf": 0.50,
            "bm25": 0.50,
            "jaccard": 0.00,
            "word2vec": 0.00,
            "transformer": 0.00
        },

        "lexical_and_skills": {
            "tfidf": 0.35,
            "bm25": 0.35,
            "jaccard": 0.30,
            "word2vec": 0.00,
            "transformer": 0.00
        }
    }


def prepare_benchmark(
    test_size,
    device
):

    benchmark = MatchingBenchmark(
        candidate_limit=100,
        seed=42,
        device=device,
        batch_size=16
    )

    if BASELINE_REPORT.is_file():

        previous = json.loads(
            BASELINE_REPORT.read_text(
                encoding="utf-8"
            )
        )

        calibration_ids = list(
            previous["candidate_ids"]
        )

    else:

        calibration_ids = list(
            benchmark.candidate_ids
        )

    remaining = sorted(
        set(benchmark.dataset.relevance)
        - set(calibration_ids)
    )

    if len(remaining) < test_size:

        raise ValueError(
            "Not enough held-out candidates"
        )

    generator = random.Random(2026)

    test_ids = generator.sample(
        remaining,
        test_size
    )

    assert not (
        set(calibration_ids) & set(test_ids)
    )

    all_ids = calibration_ids + test_ids

    benchmark.candidate_ids = all_ids

    benchmark.candidate_texts = {
        candidate_id:
            benchmark.dataset.resume_to_text(
                benchmark.dataset.resumes[
                    candidate_id
                ]
            )
        for candidate_id in all_ids
    }

    benchmark.candidate_profiles = {
        candidate_id:
            benchmark.dataset.candidate_profile(
                benchmark.dataset.resumes[
                    candidate_id
                ]
            )
        for candidate_id in all_ids
    }

    return benchmark, calibration_ids, test_ids


def collect_rankings(benchmark):

    rankings = {
        candidate_id: {}
        for candidate_id in benchmark.candidate_ids
    }

    for algorithm in ALGORITHMS:

        print(f"\nEvaluating {algorithm}...")

        matcher = benchmark.build_engine(
            algorithm
        )

        for position, candidate_id in enumerate(
            benchmark.candidate_ids,
            start=1
        ):

            scores = benchmark.calculate_scores(
                algorithm,
                matcher,
                candidate_id
            )

            # Preserve a full Jaccard ranking so that
            # it can later be restricted to the retrieval pool.
            limit = (
                len(benchmark.job_ids)
                if algorithm == "jaccard"
                else DEPTH
            )

            rankings[candidate_id][algorithm] = (
                benchmark.rank_scores(
                    scores,
                    top_k=limit
                )
            )

            if position % 50 == 0:

                print(
                    f"{position}/"
                    f"{len(benchmark.candidate_ids)}"
                )

        del matcher

        gc.collect()

        if benchmark.device == "cuda":

            import torch

            torch.cuda.empty_cache()

    return rankings


def prepare_hybrid_rankings(
    candidate_rankings
):

    pool = {
        identifier
        for algorithm, ranking in (
            candidate_rankings.items()
        )
        if algorithm != "jaccard"
        for identifier in ranking
    }

    hybrid_rankings = dict(
        candidate_rankings
    )

    hybrid_rankings["jaccard"] = [
        identifier
        for identifier in (
            candidate_rankings["jaccard"]
        )
        if identifier in pool
    ][:DEPTH]

    return hybrid_rankings


def evaluate_configuration(
    benchmark,
    rankings,
    candidate_ids,
    weights,
    constant=60
):

    records = []

    for candidate_id in candidate_ids:

        candidate_rankings = (
            prepare_hybrid_rankings(
                rankings[candidate_id]
            )
        )

        fused = weighted_rrf(
            candidate_rankings,
            weights,
            constant=constant
        )

        ranked_ids = [
            identifier
            for identifier, _ in fused[:20]
        ]

        metrics = evaluate_ranking(
            ranked_ids,
            benchmark.dataset.relevance[
                candidate_id
            ]
        )

        records.append(metrics)

    return pd.DataFrame(
        records
    ).mean().to_dict()


def evaluate_baseline(
    benchmark,
    rankings,
    candidate_ids,
    algorithm
):

    records = []

    for candidate_id in candidate_ids:

        metrics = evaluate_ranking(
            rankings[candidate_id][algorithm],
            benchmark.dataset.relevance[
                candidate_id
            ]
        )

        records.append(metrics)

    return pd.DataFrame(
        records
    ).mean().to_dict()


def evaluate_random(
    benchmark,
    candidate_ids
):

    generator = random.Random(12345)

    records = []

    for candidate_id in candidate_ids:

        random_ranking = generator.sample(
            benchmark.job_ids,
            min(20, len(benchmark.job_ids))
        )

        metrics = evaluate_ranking(
            random_ranking,
            benchmark.dataset.relevance[
                candidate_id
            ]
        )

        records.append(metrics)

    return pd.DataFrame(
        records
    ).mean().to_dict()


def run_evaluation(
    test_size=100,
    device="cuda"
):

    start_time = time.perf_counter()

    (
        benchmark,
        calibration_ids,
        test_ids
    ) = prepare_benchmark(
        test_size,
        device
    )

    print(
        f"Calibration candidates: "
        f"{len(calibration_ids)}"
    )

    print(
        f"Held-out test candidates: "
        f"{len(test_ids)}"
    )

    rankings = collect_rankings(
        benchmark
    )

    configurations = build_configurations()

    calibration_results = []

    for name, weights in configurations.items():

        for constant in (20, 60, 100):

            metrics = evaluate_configuration(
                benchmark,
                rankings,
                calibration_ids,
                weights,
                constant
            )

            calibration_results.append({
                "configuration": name,
                "rrf_constant": constant,
                "weights": weights,
                **metrics
            })

    calibration_results.sort(
        key=lambda result: (
            -result["ndcg@10"],
            -result["recall@20"]
        )
    )

    best = calibration_results[0]

    print("\nBEST CALIBRATION CONFIGURATION")
    print(json.dumps(best, indent=4))

    final_metrics = evaluate_configuration(
        benchmark,
        rankings,
        test_ids,
        best["weights"],
        best["rrf_constant"]
    )

    test_results = [{
        "algorithm": "hybrid",
        **final_metrics
    }]

    for algorithm in ALGORITHMS:

        metrics = evaluate_baseline(
            benchmark,
            rankings,
            test_ids,
            algorithm
        )

        test_results.append({
            "algorithm": algorithm,
            **metrics
        })

    test_results.append({
        "algorithm": "random",
        **evaluate_random(
            benchmark,
            test_ids
        )
    })

    dataframe = pd.DataFrame(
        test_results
    ).sort_values(
        "ndcg@10",
        ascending=False
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe.to_csv(
        REPORT_DIR / "final_test_results.csv",
        index=False
    )

    pd.DataFrame(
        calibration_results
    ).to_csv(
        REPORT_DIR / "calibration_results.csv",
        index=False
    )

    config = replace(
        HybridConfig(),

        tfidf_weight=best["weights"]["tfidf"],

        bm25_weight=best["weights"]["bm25"],

        jaccard_weight=best["weights"]["jaccard"],

        word2vec_weight=best["weights"]["word2vec"],

        transformer_weight=(
            best["weights"]["transformer"]
        ),

        retrieval_k=DEPTH,

        rrf_constant=best["rrf_constant"]
    )

    CONFIG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    CONFIG_PATH.write_text(
        json.dumps(
            asdict(config),
            indent=4
        ),
        encoding="utf-8"
    )

    report = {
        "calibration_candidate_ids":
            calibration_ids,

        "test_candidate_ids":
            test_ids,

        "candidate_overlap": 0,

        "tested_configurations": len(
            calibration_results
        ),

        "retrieval_depth": DEPTH,

        "best_configuration": best,

        "final_test_results": (
            dataframe.to_dict(
                orient="records"
            )
        ),

        "execution_time_s": round(
            time.perf_counter() - start_time,
            3
        ),

        "evaluation_backend": (
            "exact_numpy_retrieval"
        ),

        "status": "success"
    }

    (
        REPORT_DIR / "hybrid_evaluation.json"
    ).write_text(
        json.dumps(
            report,
            indent=4
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FINAL HELD-OUT TEST RESULTS")
    print("=" * 70)

    columns = [
        "algorithm",
        "precision@10",
        "recall@10",
        "mrr@10",
        "ndcg@10",
        "recall@20"
    ]

    print(
        dataframe[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nOPTIMIZED HYBRID CONFIG")

    print(
        json.dumps(
            asdict(config),
            indent=4
        )
    )

    print(
        f"\nExecution time: "
        f"{report['execution_time_s']}s"
    )

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test-size",
        type=int,
        default=100
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda"
    )

    args = parser.parse_args()

    if args.test_size <= 0:

        parser.error(
            "--test-size must be positive"
        )

    run_evaluation(
        test_size=args.test_size,
        device=args.device
    )
