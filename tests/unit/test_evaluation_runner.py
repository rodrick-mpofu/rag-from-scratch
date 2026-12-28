from rag.evaluation.dataset import EvalQuestion
from rag.evaluation.runner import evaluate_retriever, is_relevant
from rag.retrieval.retriever import RetrievedChunk


def _chunk(
    chunk_id: str,
    text: str,
    source: str = "cs229-notes1.pdf",
) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        text=text,
        source=source,
        chunk_index=None,
        distance=None,
        metadata={},
    )


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.requested_k: list[int] = []

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        self.requested_k.append(k)
        return self.chunks[:k]


def _question() -> EvalQuestion:
    return EvalQuestion(
        id="q001",
        question="What is a natural parameter?",
        expected_source="cs229-notes1.pdf",
        expected_contains=["natural parameter"],
        category="definition",
    )


def test_relevance_requires_expected_source_and_phrase():
    question = _question()

    assert is_relevant(
        _chunk("match", "The NATURAL PARAMETER is eta."),
        question,
    )
    assert not is_relevant(
        _chunk("wrong-source", "The natural parameter is eta.", "other.pdf"),
        question,
    )
    assert not is_relevant(_chunk("wrong-text", "A different concept."), question)


def test_evaluate_retriever_fetches_once_per_question_at_max_k():
    retriever = FakeRetriever(
        [
            _chunk("irrelevant", "Other content"),
            _chunk("relevant", "The natural parameter is eta."),
        ]
    )

    report = evaluate_retriever(retriever, [_question()], max_k=5)

    assert retriever.requested_k == [5]
    assert report.retriever_name == "fake"
    assert report.hit_at == {1: 0.0, 3: 1.0, 5: 1.0}
    assert report.mrr == 0.5
    assert report.per_question[0].first_relevant_rank == 2
    assert report.per_question[0].retrieved_ids == ["irrelevant", "relevant"]
