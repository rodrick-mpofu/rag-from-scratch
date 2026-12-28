# Retrieval baseline — 2026-12-28

Corpus: `cs229-notes1.pdf`, `cs229-notes2.pdf`, and `cs229-notes3.pdf`;
319 chunks using 500-character chunks and 50-character overlap.
Evaluation used 20 phrase-labeled questions and dense embeddings from
`all-MiniLM-L6-v2`.

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|-----------|------:|------:|------:|------:|
| dense     | 0.40  | 0.60  | 0.65  | 0.50  |
| bm25      | 0.35  | 0.55  | 0.55  | 0.43  |

Dense missed two exact-term, one definition, two paraphrase, and two
conceptual questions. BM25 missed three definitions, three exact terms,
and three paraphrases. Dense performed better at every measured cutoff in
this run; the small labeled set and phrase-based relevance make this a
baseline for follow-up experiments, not a general claim about either
method.
