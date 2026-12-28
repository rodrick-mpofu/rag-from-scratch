from dataclasses import dataclass

from rag.evaluation.dataset import EvalQuestion
from rag.evaluation.metrics import summarize
from rag.retrieval.retriever import RetrievedChunk, RetrieverProtocol


@dataclass(slots=True)
class QuestionResult:
    question_id: str
    category: str
    first_relevant_rank: int | None
    retrieved_ids: list[str]


@dataclass(slots=True)
class EvalReport:
    retriever_name: str
    max_k: int
    hit_at: dict[int, float]
    mrr: float
    per_question: list[QuestionResult]


def is_relevant(chunk: RetrievedChunk, question: EvalQuestion) -> bool:
    if chunk.source != question.expected_source:
        return False

    text = chunk.text.casefold()
    return any(phrase.casefold() in text for phrase in question.expected_contains)


def evaluate_retriever(
    retriever: RetrieverProtocol,
    questions: list[EvalQuestion],
    max_k: int,
) -> EvalReport:
    if max_k < 5:
        raise ValueError("max_k must be at least 5 to score Hit@1/3/5")
    if not questions:
        raise ValueError("cannot evaluate an empty question set")

    per_question: list[QuestionResult] = []
    relevance_by_question: list[list[bool]] = []

    for question in questions:
        chunks = retriever.retrieve(question.question, k=max_k)
        relevance = [is_relevant(chunk, question) for chunk in chunks]
        first_relevant_rank = next(
            (rank for rank, is_match in enumerate(relevance, start=1) if is_match),
            None,
        )
        relevance_by_question.append(relevance)
        per_question.append(
            QuestionResult(
                question_id=question.id,
                category=question.category,
                first_relevant_rank=first_relevant_rank,
                retrieved_ids=[chunk.id for chunk in chunks],
            )
        )

    hit_at, mrr = summarize(relevance_by_question, (1, 3, 5))
    retriever_name = type(retriever).__name__.removesuffix("Retriever").lower()

    return EvalReport(
        retriever_name=retriever_name,
        max_k=max_k,
        hit_at=hit_at,
        mrr=mrr,
        per_question=per_question,
    )
