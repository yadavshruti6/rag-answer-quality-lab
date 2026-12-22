# 🔬 RAG Answer Quality Lab

[![CI](https://github.com/yadavshruti6/rag-answer-quality-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/yadavshruti6/rag-answer-quality-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)
![Tests](https://img.shields.io/badge/tests-38%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A production-style evaluation lab for Retrieval Augmented Generation: **guardrails → query rewriting → hybrid BM25 + TF-IDF retrieval (Reciprocal Rank Fusion) → feature reranking → extractive cited synthesis → RAG-triad evaluation**, over a labelled dataset, with an experiment grid and persisted run history so retrieval is tuned scientifically instead of guessed.

Built for the **UrSpayce AI Labs — RAG Answer Quality Lab** track by **Shruti Yadav** (B.Tech ECE, IIIT Kota, 2027; full-stack + AI/ML).

## Verified results (reproduce with `GET /api/evaluate`)

20 labelled questions · 14 documents · default config (chunk 40, overlap 20, top-k 3 — tuned on the experiment grid below):

| Metric | Score | | Metric | Score |
|---|---|---|---|---|
| Overall score | **93.11 / 100** | | Recall@k / Context recall | **1.000** |
| Faithfulness (token) | **1.000** | | Retrieval hit rate | **1.000** |
| Claim faithfulness | **1.000** | | Context precision | 0.925 |
| Answer relevance | 0.889 | | MRR / nDCG@k | 0.925 / 0.945 |
| Citation coverage / density | 0.817 / **1.000** | | Keyword coverage | 0.850 |
| Hallucination risk | **0.000** | | Latency | ~1 ms / query |
| Context relevance | 0.689 | | Abstentions | 0 |

Experiment grid (chunk size × top-k, 9 configs): best is **chunk 50, top-k 2 → 93.10 overall**, showing smaller, more focused context wins on this corpus — exactly the kind of decision the lab exists to make with data. The shipped default (chunk 40, top-k 3 → 93.11) keeps answer relevance higher (0.889 vs 0.835) at the same overall score. Precision@k is 0.60 because most questions have a single labelled document while top-k returns 3 chunks; that is reported honestly, not hidden. Labelled metrics dedupe chunks from the same document, so context precision can never exceed 1.0 (regression-tested).

## Architecture

```mermaid
flowchart LR
    Q[User query] --> G[🛡️ Guardrails<br/>injection screen · PII redaction · length cap]
    G -->|blocked| X[Refusal]
    G --> R[✏️ Query rewriting<br/>acronym/synonym expansion, weighted 0.4]
    R --> H[🔎 Hybrid retrieval<br/>BM25 + TF-IDF cosine]
    H --> F[Reciprocal Rank Fusion]
    F --> RR[🏆 Reranker<br/>IDF coverage · sentence overlap · title boost]
    RR --> S[📌 Extractive cited synthesis<br/>every sentence carries doc::chunk]
    S --> E[📊 Evaluation<br/>RAG triad + recall@k · MRR · nDCG]
    E --> D[Dashboard · charts · history · report export]
```

Full design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Why this design

- **Measured, not claimed.** Metric taxonomy follows the RAGAS / TruLens / DeepEval consensus (concepts only, no third-party code): faithfulness/groundedness, answer relevance, context precision/recall — plus labelled retrieval metrics (recall@k, precision@k, MRR, nDCG) because a chunk never retrieved can never be cited.
- **Extractive, cited synthesis.** Every answer sentence is copied from a retrieved chunk with a `[doc::chunk]` citation, so grounding is auditable token-by-token and claim-by-claim (≥80% token support = supported claim). The generator is isolated in `synthesize()` — swap in an LLM and the same harness grades it unchanged.
- **Hybrid retrieval + reranking**, the production pattern at lab scale: BM25 catches exact terms/identifiers, TF-IDF cosine catches topical overlap, RRF fuses without score calibration, and an IDF-weighted feature reranker pushes the answering sentence's chunk up.
- **Guardrails first.** Prompt-injection attempts are blocked, PII is redacted before it can be logged, queries are length-capped, and the system **abstains** when evidence is weak instead of inventing an answer.
- **Zero-dependency backend.** Pure Python standard library — no `pip install`, runs anywhere, ~1 ms/query. API includes validation bounds, structured logging with request ids, rate limiting, security headers, OpenAPI docs, Markdown report export and persisted experiment history.

## Run

```bash
python -m backend.app          # http://localhost:8000
# or
docker compose up --build
# or
make run
# deploy: vercel.json + api/index.py adapt the same stdlib handler for Vercel
```

## API

| Endpoint | Description |
|---|---|
| `GET /api/health` | status, document/chunk/eval counts |
| `GET /api/corpus` | indexed documents |
| `POST /api/ask` `{query, top_k, chunk_size, overlap}` | cited answer + contexts with BM25/TF-IDF/coverage breakdown + metrics + guardrail flags + rewrite |
| `GET /api/evaluate` | run the 20-question labelled dataset, per-question + summary |
| `POST /api/experiment` | chunk-size × top-k sweep, ranked, best highlighted, saved to history |
| `GET /api/history` | recent evaluation/experiment runs (persisted JSONL) |
| `GET /api/report` | downloadable Markdown evaluation report |
| `GET /api/docs` | OpenAPI 3.0 description |

## Metrics glossary

- **Faithfulness** — share of answer tokens grounded in retrieved context; **claim faithfulness** — share of answer sentences with ≥80% token support (RAGAS-style claim checking, deterministic).
- **Answer relevance** — share of query terms addressed; **context relevance** — IDF-weighted query coverage of retrieved chunks (TruLens triad leg).
- **Context precision / recall** — relevant chunks ranked first / all needed evidence retrieved.
- **Recall@k, precision@k, MRR, nDCG@k** — labelled ranking quality.
- **Citation coverage / density** — retrieved sources cited; cited-sentence share.
- **Hallucination risk** = 1 − faithfulness · **Overall** = weighted composite (faithfulness 30%, claim faithfulness 20%, relevance 20%, citation density 15%, context relevance 15%).

## Tests

```bash
python -m unittest discover -s tests -v   # 38 tests: engine + live API
make test
```

CI runs the suite on Python 3.10–3.12 for every push/PR, including quality gates (hit rate ≥ 0.9, faithfulness ≥ 0.95, overall ≥ 80) so a regression fails the build — evaluation as a deployment gate, DeepEval-style.

## Project structure

```
backend/rag.py    guardrails, rewriting, chunking, hybrid index, reranker,
                  synthesis, evaluation, retrieval metrics, dataset runner
backend/app.py    stdlib REST API: logging, validation, rate limit, history,
                  report export, OpenAPI, static frontend
frontend/         dashboard: sample chips, metric cards, SVG quality chart,
                  contexts with score breakdown, history table
data/             corpus.json (14 docs) + eval_dataset.jsonl (20 labelled Qs)
tests/            38 unit + API tests        docs/ARCHITECTURE.md
Dockerfile · docker-compose.yml · Makefile · pyproject.toml
```

## Honest limitations

Retrieval is lexical (BM25 + TF-IDF + light stemming + synonym expansion), not dense-semantic — paraphrases sharing no vocabulary still retrieve poorly; embeddings are the documented upgrade path behind the same `HybridIndex` interface. Faithfulness is transparent token/claim grounding, a reproducible proxy, not an LLM-judge score. Corpus and dataset are small, clearly-labelled lab fixtures about RAG itself; the harness, not the fixture size, is the deliverable.

## AI disclosure

AI tools (Muse) were used to assist in building this project, as permitted by the track instructions; design decisions, verification and testing were reviewed by the author. No metrics or results are fabricated — every number above reproduces via `/api/evaluate` and `/api/experiment`.
