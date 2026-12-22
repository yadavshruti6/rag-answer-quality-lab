# Architecture

## Pipeline

```
query
 └─ guardrails        injection screen · PII redaction · 500-char cap
     └─ rewriting     acronym/synonym expansion (weight 0.4 vs 1.0 original)
         └─ hybrid retrieval
         │    ├─ BM25 (k1=1.5, b=0.75)      exact terms, length-normalised
         │    └─ TF-IDF cosine               topical overlap, light stemming
         │    fused by Reciprocal Rank Fusion  Σ 1/(60+rank)
         └─ reranking  IDF-weighted coverage · best-sentence overlap ·
         │             title boost · exact-phrase boost
             └─ synthesis   extractive, cited [doc::chunk], subject-first,
             │              abstains when no chunk covers the query
                 └─ evaluation
                      generation: faithfulness (token + claim), answer
                                  relevance, citation coverage/density,
                                  hallucination risk, latency
                      retrieval:  context precision/recall, recall@k,
                                  precision@k, MRR, nDCG@k (labelled set)
```

## Key decisions

1. **Extractive synthesis as the generator.** It makes grounding auditable:
   every sentence traces to a chunk, so faithfulness is a measurement, not an
   opinion. `synthesize()` is the single seam where an LLM generator would be
   swapped in; the evaluation harness grades either identically. This mirrors
   how RAGAS/TruLens/DeepEval separate the system under test from the judge.
2. **Retrieval and generation scored separately.** Recall@k is a ceiling on
   answer quality; MRR/nDCG/context-precision expose ranking problems that
   generation metrics hide. The experiment grid exists because chunk size and
   top-k trade precision against recall and latency — on this corpus
   chunk 50 / top-k 2 (93.10) beats the default (91.22), a decision made from
   data, not intuition.
3. **Hybrid + RRF + rerank** reproduces the production retrieval stack
   (sparse + dense → fusion → cross-encoder) with sparse signals only, keeping
   the zero-dependency guarantee. Dense embeddings slot into `HybridIndex` as
   a third ranking without touching fusion, reranking or evaluation.
4. **Guardrails before retrieval.** Injection patterns are blocked, PII is
   redacted before logging, and weak-evidence queries abstain. Defence in
   depth: input screening, grounded synthesis, citation-density checks.
5. **Determinism.** No randomness, no external calls, ~1 ms/query. Every
   number in the README reproduces exactly via the API, and CI enforces
   quality gates (hit rate, faithfulness, overall) on Python 3.10–3.12.

## API / ops layer (`backend/app.py`)

Standard-library `ThreadingHTTPServer` with: structured request logging
(request id + latency), input validation with bounds and a consistent error
shape, per-IP rate limiting, security headers, lab-instance caching per
(chunk_size, overlap), experiment/evaluation history persisted as JSONL,
Markdown report export, and an OpenAPI 3.0 description at `/api/docs`.

## Upgrade path

Dense embeddings (third RRF ranking) → cross-encoder reranker → LLM generator
behind `synthesize()` → LLM-judge faithfulness alongside the deterministic
proxy → larger labelled dataset with graded relevance for true nDCG.
