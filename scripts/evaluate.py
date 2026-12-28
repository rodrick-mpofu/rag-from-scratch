import argparse
import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from rag.evaluation import load_questions
from rag.evaluation.runner import EvalReport, evaluate_retriever
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.retriever import DenseRetriever
from rag.vectorstore.chroma import ChromaVectorStore


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return result.stdout.strip() or None


def _print_report(reports: list[EvalReport]) -> None:
    max_k = reports[0].max_k
    print(f"{'Retriever':<12}{'Hit@1':>8}{'Hit@3':>8}{'Hit@5':>8}{f'MRR@{max_k}':>10}")
    for report in reports:
        print(
            f"{report.retriever_name:<12}"
            f"{report.hit_at[1]:>8.2f}"
            f"{report.hit_at[3]:>8.2f}"
            f"{report.hit_at[5]:>8.2f}"
            f"{report.mrr:>10.2f}"
        )

    print(f"\nMisses (no relevant chunk in top {max_k}):")
    for report in reports:
        misses = [
            result.question_id
            for result in report.per_question
            if result.first_relevant_rank is None
        ]
        print(f"  {report.retriever_name}: {', '.join(misses) or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare dense and BM25 retrieval on labeled questions."
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=5,
        help="Maximum retrieval depth for MRR and failure reporting (minimum 5)",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/eval/questions.jsonl"),
    )
    parser.add_argument("--persist-directory", default="data/eval/chroma")
    parser.add_argument("--collection-name", default="documents")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()

    if args.max_k < 5:
        parser.error("--max-k must be at least 5 to report Hit@1/3/5")

    questions = load_questions(args.questions)
    if not questions:
        parser.error(f"No evaluation questions found in {args.questions}")

    vector_store = ChromaVectorStore(
        persist_directory=args.persist_directory,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
    )
    corpus = vector_store.get_all()
    if len(corpus) < args.max_k:
        parser.error(
            f"--max-k {args.max_k} exceeds the indexed corpus size "
            f"({len(corpus)} chunks)"
        )

    indexed_sources = {
        str(record.metadata["source"])
        for record in corpus
        if record.metadata.get("source") is not None
    }
    missing_sources = sorted(
        {
            question.expected_source
            for question in questions
            if question.expected_source not in indexed_sources
        }
    )
    if missing_sources:
        parser.error(
            "The indexed corpus is missing expected sources: "
            + ", ".join(missing_sources)
        )

    reports = [
        evaluate_retriever(DenseRetriever(vector_store), questions, args.max_k),
        evaluate_retriever(BM25Retriever(vector_store), questions, args.max_k),
    ]
    _print_report(reports)

    now = datetime.now().astimezone()
    results_directory = Path("results")
    results_directory.mkdir(parents=True, exist_ok=True)
    results_path = results_directory / f"eval-{now:%Y%m%d-%H%M}.json"
    results = {
        "run_metadata": {
            "date": now.isoformat(),
            "corpus_chunk_count": len(corpus),
            "corpus_sources": sorted(indexed_sources),
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "embedding_model": args.embedding_model,
            "max_k": args.max_k,
            "git_commit": _git_commit(),
        },
        "question_count": len(questions),
        "reports": {report.retriever_name: asdict(report) for report in reports},
    }
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nFull results: {results_path}")


if __name__ == "__main__":
    main()
