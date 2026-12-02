
import argparse
import gc
import json
import time

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .benchmark_dataset import BenchmarkDataset
from .ranking_metrics import evaluate_ranking

from ai_engine.matching.jaccard_matcher import (
    JaccardMatcher
)

from ai_engine.matching.tfidf_matcher import (
    TfidfMatcher
)

from ai_engine.matching.bm25_matcher import (
    BM25Matcher
)

from ai_engine.matching.word2vec_matcher import (
    Word2VecMatcher
)

from ai_engine.matching.transformer_matcher import (
    TransformerMatcher
)

from ai_engine.matching.transformer_models import (
    TransformerConfig
)


ROOT_DIR = Path(__file__).resolve().parents[2]

INDEX_DIR = (
    ROOT_DIR / "data/processed/indexes"
)

REPORT_DIR = (
    ROOT_DIR
    / "reports/evaluation/matching_benchmark"
)

ALGORITHMS = (
    "jaccard",
    "tfidf",
    "bm25",
    "word2vec",
    "transformer"
)

KS = (5, 10, 20)


class MatchingBenchmark:

    def __init__(
        self,
        candidate_limit=100,
        seed=42,
        device="cpu",
        batch_size=16,
        algorithms=ALGORITHMS
    ):

        self.dataset = (
            BenchmarkDataset().load()
        )

        self.candidate_ids = (
            self.dataset.sample_candidates(
                limit=candidate_limit,
                seed=seed
            )
        )

        self.seed = seed

        self.device = device

        self.batch_size = batch_size

        self.algorithms = tuple(algorithms)

        self.job_ids = sorted(
            self.dataset.jobs
        )

        self.jobs = [
            self.dataset.jobs[job_id]
            for job_id in self.job_ids
        ]

        self.documents = [
            self.dataset.job_to_text(job)
            for job in self.jobs
        ]

        self.metadata = [
            {
                "job_id": job["job_id"],

                "job_title": job.get(
                    "job_title", ""
                ),

                "company": None,

                "language": "en"
            }
            for job in self.jobs
        ]

        self.candidate_texts = {
            candidate_id:
                self.dataset.resume_to_text(
                    self.dataset.resumes[
                        candidate_id
                    ]
                )
            for candidate_id in self.candidate_ids
        }

        self.candidate_profiles = {
            candidate_id:
                self.dataset.candidate_profile(
                    self.dataset.resumes[
                        candidate_id
                    ]
                )
            for candidate_id in self.candidate_ids
        }

        self.job_profiles = [
            self.dataset.job_profile(job)
            for job in self.jobs
        ]

    def build_engine(self, algorithm):

        print(
            f"\nPreparing algorithm: {algorithm}"
        )

        if algorithm == "jaccard":

            return JaccardMatcher()

        if algorithm == "tfidf":

            matcher = TfidfMatcher()

            matcher.fit(
                self.documents,
                self.metadata
            )

            return matcher

        if algorithm == "bm25":

            matcher = BM25Matcher()

            matcher.fit(
                self.documents,
                self.metadata
            )

            return matcher

        if algorithm == "word2vec":

            matcher = Word2VecMatcher.load(
                INDEX_DIR / "word2vec"
            )

            vectors = np.stack([
                matcher.embed_text(document)
                for document in self.documents
            ]).astype(np.float32)

            matcher.job_vectors = vectors

            matcher.job_metadata = list(
                self.metadata
            )

            return matcher

        if algorithm == "transformer":

            config = TransformerConfig(
                device=self.device,
                batch_size=self.batch_size
            )

            local_model = (
                INDEX_DIR
                / "transformer"
                / "model"
            )

            # The full model may not yet be saved
            # while the corpus is being encoded.
            if not local_model.is_dir():

                local_model = (
                    INDEX_DIR
                    / "transformer"
                    / "sample_1000"
                    / "model"
                )

            matcher = TransformerMatcher(
                config=config,

                local_model_path=(
                    local_model
                    if local_model.is_dir()
                    else None
                )
            )

            batches = []

            document_batch_size = 64

            for start in range(
                0,
                len(self.documents),
                document_batch_size
            ):

                end = min(
                    start + document_batch_size,
                    len(self.documents)
                )

                vectors = matcher.embed_documents(
                    self.documents[start:end]
                )

                batches.append(vectors)

            job_vectors = np.concatenate(
                batches,
                axis=0
            ).astype(np.float32)

            matcher.set_index(
                job_vectors,
                self.metadata
            )

            return matcher

        raise ValueError(
            f"Unknown algorithm: {algorithm}"
        )

    def calculate_scores(
        self,
        algorithm,
        matcher,
        candidate_id
    ):

        text = self.candidate_texts[
            candidate_id
        ]

        if algorithm == "jaccard":

            profile = self.candidate_profiles[
                candidate_id
            ]

            scores = []

            for job_profile in self.job_profiles:

                result = matcher.match(
                    profile,
                    job_profile
                )

                score = (
                    result.weighted_coverage_score
                )

                scores.append(
                    score
                    if score is not None
                    else 0.0
                )

            return np.asarray(
                scores,
                dtype=np.float64
            )

        if algorithm == "tfidf":

            vector = matcher.transform_candidate(
                text
            )

            return matcher.calculate_scores(
                vector
            )

        return matcher.calculate_scores(
            text
        )

    def rank_scores(
        self,
        scores,
        top_k=20
    ):

        scores = np.asarray(scores)

        if scores.shape != (
            len(self.job_ids),
        ):

            raise ValueError(
                "Invalid ranking score dimensions"
            )

        if not np.all(np.isfinite(scores)):

            raise ValueError(
                "Non-finite ranking scores"
            )

        indices = np.flatnonzero(
            scores > 0
        )

        order = np.lexsort(
            (
                indices,
                -scores[indices]
            )
        )

        selected = indices[
            order[:top_k]
        ]

        return [
            self.job_ids[int(index)]
            for index in selected
        ]

    def evaluate_algorithm(
        self,
        algorithm
    ):

        preparation_start = time.perf_counter()

        matcher = self.build_engine(
            algorithm
        )

        preparation_time = (
            time.perf_counter()
            - preparation_start
        )

        records = []

        rankings = {}

        # Warm up the engine before measuring latency.
        self.calculate_scores(
            algorithm,
            matcher,
            self.candidate_ids[0]
        )

        start_time = time.perf_counter()

        for position, candidate_id in enumerate(
            self.candidate_ids,
            start=1
        ):

            query_start = time.perf_counter()

            scores = self.calculate_scores(
                algorithm,
                matcher,
                candidate_id
            )

            ranked_ids = self.rank_scores(
                scores,
                top_k=max(KS)
            )

            latency = (
                time.perf_counter()
                - query_start
            )

            relevant_ids = (
                self.dataset.relevance[
                    candidate_id
                ]
            )

            metrics = evaluate_ranking(
                ranked_ids,
                relevant_ids,
                ks=KS
            )

            records.append({
                "algorithm": algorithm,

                "candidate_id": candidate_id,

                "relevant_job_count": len(
                    relevant_ids
                ),

                "returned_job_count": len(
                    ranked_ids
                ),

                "latency_ms": latency * 1000,

                **metrics
            })

            rankings[candidate_id] = (
                ranked_ids
            )

            if position % 20 == 0:

                print(
                    f"{algorithm}: "
                    f"{position}/"
                    f"{len(self.candidate_ids)}"
                )

        evaluation_time = (
            time.perf_counter()
            - start_time
        )

        dataframe = pd.DataFrame(
            records
        )

        summary = {
            "algorithm": algorithm,

            "evaluated_candidates": len(
                records
            ),

            "evaluated_jobs": len(
                self.job_ids
            ),

            "preparation_time_s": (
                preparation_time
            ),

            "evaluation_time_s": (
                evaluation_time
            ),

            "mean_latency_ms": float(
                dataframe["latency_ms"].mean()
            ),

            "median_latency_ms": float(
                dataframe["latency_ms"].median()
            ),

            "p95_latency_ms": float(
                dataframe["latency_ms"].quantile(
                    0.95
                )
            )
        }

        for column in dataframe.columns:

            if "@" in column:

                summary[column] = float(
                    dataframe[column].mean()
                )

        print(
            json.dumps(
                summary,
                indent=4
            )
        )

        del matcher

        gc.collect()

        if self.device == "cuda":

            import torch

            torch.cuda.empty_cache()

        return summary, records, rankings

    @staticmethod
    def generate_charts(
        dataframe,
        directory
    ):

        columns = [
            "precision@10",
            "recall@10",
            "mrr@10",
            "ndcg@10"
        ]

        axis = dataframe.set_index(
            "algorithm"
        )[columns].plot(
            kind="bar",
            figsize=(12, 6)
        )

        axis.set_title(
            "SmartCV AI - Ranking Benchmark"
        )

        axis.set_ylabel("Score")

        axis.set_ylim(0, 1)

        axis.set_xlabel("Algorithm")

        plt.xticks(rotation=0)

        plt.tight_layout()

        plt.savefig(
            directory / "benchmark_metrics.png",
            dpi=200
        )

        plt.close()

        axis = dataframe.plot(
            kind="bar",

            x="algorithm",

            y="mean_latency_ms",

            legend=False,

            figsize=(10, 5)
        )

        axis.set_title(
            "Average Query Latency"
        )

        axis.set_ylabel(
            "Milliseconds - logarithmic scale"
        )

        axis.set_yscale("log")

        plt.xticks(rotation=0)

        plt.tight_layout()

        plt.savefig(
            directory / "benchmark_latency.png",
            dpi=200
        )

        plt.close()

    def run(self):

        start_time = time.perf_counter()

        print("\nDATASET STATISTICS")

        print(
            json.dumps(
                self.dataset.get_statistics(),
                indent=4
            )
        )

        summaries = []

        candidate_records = []

        all_rankings = {}

        failures = {}

        for algorithm in self.algorithms:

            try:

                summary, records, rankings = (
                    self.evaluate_algorithm(
                        algorithm
                    )
                )

                summaries.append(summary)

                candidate_records.extend(
                    records
                )

                all_rankings[algorithm] = (
                    rankings
                )

            except Exception as error:

                failures[algorithm] = str(
                    error
                )

                print(
                    f"Algorithm failed: "
                    f"{algorithm}: {error}"
                )

        if not summaries:

            raise RuntimeError(
                "All benchmark algorithms failed"
            )

        directory = (
            REPORT_DIR
            / f"candidates_{len(self.candidate_ids)}"
            / f"seed_{self.seed}"
        )

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        dataframe = pd.DataFrame(
            summaries
        ).sort_values(
            "ndcg@10",
            ascending=False
        )

        dataframe.to_csv(
            directory / "benchmark_results.csv",
            index=False
        )

        pd.DataFrame(
            candidate_records
        ).to_csv(
            directory / "candidate_metrics.csv",
            index=False
        )

        (
            directory / "rankings.json"
        ).write_text(
            json.dumps(
                all_rankings,
                indent=2
            ),
            encoding="utf-8"
        )

        report = {
            "dataset": "candidate-matching-synthetic",

            "seed": self.seed,

            "candidate_ids": self.candidate_ids,

            "candidate_count": len(
                self.candidate_ids
            ),

            "job_count": len(
                self.job_ids
            ),

            "device": self.device,

            "batch_size": self.batch_size,

            "algorithms_requested": list(
                self.algorithms
            ),

            "algorithms_completed": list(
                all_rankings
            ),

            "failures": failures,

            "k_values": list(KS),

            "results": dataframe.to_dict(
                orient="records"
            ),

            "execution_time_s": (
                time.perf_counter()
                - start_time
            ),

            "status": (
                "partial"
                if failures
                else "success"
            )
        }

        (
            directory / "benchmark_summary.json"
        ).write_text(
            json.dumps(
                report,
                indent=4
            ),
            encoding="utf-8"
        )

        self.generate_charts(
            dataframe,
            directory
        )

        print("\n" + "=" * 70)

        print("FINAL BENCHMARK RESULTS")

        print("=" * 70)

        display_columns = [
            "algorithm",
            "precision@10",
            "recall@10",
            "mrr@10",
            "ndcg@10",
            "mean_latency_ms"
        ]

        print(
            dataframe[
                display_columns
            ].to_string(
                index=False,
                float_format=lambda x: (
                    f"{x:.4f}"
                )
            )
        )

        print(
            f"\nExecution time: "
            f"{report['execution_time_s']:.2f}s"
        )

        print(
            f"Status: {report['status']}"
        )

        print(
            f"Failures: {failures}"
        )

        print(
            f"Reports saved to: {directory}"
        )

        return report


def main():

    parser = argparse.ArgumentParser(
        description="Benchmark SmartCV AI algorithms"
    )

    parser.add_argument(
        "--candidates",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALGORITHMS,
        default=list(ALGORITHMS)
    )

    args = parser.parse_args()

    if args.candidates <= 0:

        parser.error(
            "--candidates must be positive"
        )

    if args.batch_size <= 0:

        parser.error(
            "--batch-size must be positive"
        )

    benchmark = MatchingBenchmark(
        candidate_limit=args.candidates,

        seed=args.seed,

        device=args.device,

        batch_size=args.batch_size,

        algorithms=args.algorithms
    )

    report = benchmark.run()

    if report["failures"]:

        raise SystemExit(1)


if __name__ == "__main__":
    main()
