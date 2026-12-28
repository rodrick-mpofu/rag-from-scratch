# RAG From Scratch

An evaluation-driven Retrieval-Augmented Generation project built
to understand and experiment with the components of a RAG system
without hiding the core pipeline behind high-level frameworks.

## Motivation

The goal of this project is not simply to build a "chat with your
PDF" application.

Instead, the project explores how changes to retrieval,
chunking, ranking, and query processing affect RAG quality.

The development approach is:

Baseline → Evaluate → Analyze Failures → Change One Component →
Evaluate Again

## Current Pipeline

Documents
    ↓
Text extraction
    ↓
Sentence-aware chunking
    ↓
Embeddings
    ↓
ChromaDB

User Query
    ↓
Retriever
    ↓
Top-k document chunks
    ↓
Context construction
    ↓
Qwen3 4B via Ollama
    ↓
Grounded response

## Current Stack

- Python 3.12
- uv
- ChromaDB
- Sentence Transformers
- Ollama
- Qwen3 4B
- Hydra
- FastAPI
- pytest

## Retrieval Experiments

### Dense Retrieval Baseline

The initial implementation uses `all-MiniLM-L6-v2` embeddings
with ChromaDB semantic search.

One observed failure involved the query:

> What is a natural parameter?

The correct definition existed in the corpus but was not ranked
inside the top retrieved chunks.

Expanding the query to include "definition" and
"exponential family distribution" caused the relevant chunk to
rank first.

This motivated comparison against lexical retrieval.

### BM25

Dense and BM25 were compared over 20 labeled questions from all three
CS229 notes (319 chunks, 500-character chunks with 50-character
overlap). Dense retrieval used `all-MiniLM-L6-v2`.

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|-----------|------:|------:|------:|------:|
| dense     | 0.40  | 0.60  | 0.65  | 0.50  |
| bm25      | 0.35  | 0.55  | 0.55  | 0.43  |

This is the initial retrieval-only baseline; question-level ranks and
retrieved chunk IDs are saved in the ignored `results/` output. The
failure analysis is recorded in [the learning log](docs/learning_log.md).

To index all three source documents into an isolated local collection and
run the comparison:

```bash
uv run python scripts/ingest.py data/raw/cs229-notes1.pdf data/raw/cs229-notes2.pdf data/raw/cs229-notes3.pdf --persist-directory data/eval/chroma
uv run python scripts/evaluate.py
```

## Evaluation Philosophy

RAG failures are separated into:

1. Retrieval failure
2. Context insufficiency
3. Generation failure

A generated answer is not considered evidence that retrieval is
working correctly.

Retrieval is evaluated independently before generation quality.

## Project Structure

[add tree here]

## Running the Project

Install dependencies:

```bash
uv sync