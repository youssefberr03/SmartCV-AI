
import math


def validate_k(k):

    if k <= 0:

        raise ValueError(
            "k must be positive"
        )


def prepare_ranking(ranked_ids, k):

    validate_k(k)

    ranking = list(ranked_ids)[:k]

    if len(ranking) != len(set(ranking)):

        raise ValueError(
            "Duplicate IDs in ranking"
        )

    return ranking


def precision_at_k(
    ranked_ids,
    relevant_ids,
    k
):

    ranking = prepare_ranking(
        ranked_ids, k
    )

    relevant = set(relevant_ids)

    hits = sum(
        item in relevant
        for item in ranking
    )

    return hits / k


def recall_at_k(
    ranked_ids,
    relevant_ids,
    k
):

    ranking = prepare_ranking(
        ranked_ids, k
    )

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    hits = sum(
        item in relevant
        for item in ranking
    )

    return hits / len(relevant)


def hit_rate_at_k(
    ranked_ids,
    relevant_ids,
    k
):

    ranking = prepare_ranking(
        ranked_ids, k
    )

    relevant = set(relevant_ids)

    return float(
        any(
            item in relevant
            for item in ranking
        )
    )


def reciprocal_rank_at_k(
    ranked_ids,
    relevant_ids,
    k
):

    ranking = prepare_ranking(
        ranked_ids, k
    )

    relevant = set(relevant_ids)

    for position, identifier in enumerate(
        ranking,
        start=1
    ):

        if identifier in relevant:

            return 1.0 / position

    return 0.0


def ndcg_at_k(
    ranked_ids,
    relevant_ids,
    k
):

    ranking = prepare_ranking(
        ranked_ids, k
    )

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    dcg = sum(
        1.0 / math.log2(position + 2)
        for position, identifier in enumerate(
            ranking
        )
        if identifier in relevant
    )

    ideal_count = min(
        k,
        len(relevant)
    )

    idcg = sum(
        1.0 / math.log2(position + 2)
        for position in range(
            ideal_count
        )
    )

    return dcg / idcg if idcg else 0.0


def evaluate_ranking(
    ranked_ids,
    relevant_ids,
    ks=(5, 10, 20)
):

    result = {}

    for k in ks:

        result[f"precision@{k}"] = (
            precision_at_k(
                ranked_ids,
                relevant_ids,
                k
            )
        )

        result[f"recall@{k}"] = (
            recall_at_k(
                ranked_ids,
                relevant_ids,
                k
            )
        )

        result[f"hit_rate@{k}"] = (
            hit_rate_at_k(
                ranked_ids,
                relevant_ids,
                k
            )
        )

        result[f"mrr@{k}"] = (
            reciprocal_rank_at_k(
                ranked_ids,
                relevant_ids,
                k
            )
        )

        result[f"ndcg@{k}"] = (
            ndcg_at_k(
                ranked_ids,
                relevant_ids,
                k
            )
        )

    return result
