from collections.abc import Sequence


def hit_at_k(relevance: Sequence[bool], k: int) -> bool:
    if k <= 0:
        raise ValueError("k must be greater than 0")

    return any(relevance[:k])


def reciprocal_rank(relevance: Sequence[bool]) -> float:
    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            return 1 / rank

    return 0.0


def summarize(
    relevance_by_question: Sequence[Sequence[bool]],
    ks: Sequence[int],
) -> tuple[dict[int, float], float]:
    if not relevance_by_question:
        raise ValueError("cannot summarize an empty question set")

    hit_rates = {
        k: sum(hit_at_k(relevance, k) for relevance in relevance_by_question)
        / len(relevance_by_question)
        for k in ks
    }
    mean_reciprocal_rank = sum(
        reciprocal_rank(relevance) for relevance in relevance_by_question
    ) / len(relevance_by_question)

    return hit_rates, mean_reciprocal_rank
