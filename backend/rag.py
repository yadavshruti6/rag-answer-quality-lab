"""RAG Answer Quality Lab — core engine (zero-dependency, deterministic).

Pipeline
--------
guardrails -> query rewriting -> hybrid retrieval (BM25 + TF-IDF, fused with
Reciprocal Rank Fusion) -> feature reranking -> extractive cited synthesis ->
claim-level evaluation.

Design choices, informed by RAGAS / TruLens / DeepEval metric taxonomies
(concepts only; no third-party code):

* The RAG triad is measured explicitly: context relevance/precision,
  groundedness (faithfulness) and answer relevance.
* Retrieval is scored separately from generation (recall@k, precision@k,
  MRR, nDCG) because a chunk that is never retrieved can never be cited.
* Synthesis is extractive on purpose: every answer sentence is copied from a
  retrieved chunk and carries a ``[doc::chunk]`` citation, so faithfulness is
  auditable token-by-token instead of being an opaque judge score.  The
  generator is isolated in :func:`synthesize` — swap in an LLM and the same
  evaluation harness still applies unchanged.
* Abstention beats invention: with no relevant context the system refuses.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

STOP = set(
    "a an the is are was were be been being to of in on for and or with as by "
    "at from that this it its into over under what how why when which who does "
    "do can should would could".split()
)

# Domain synonym map used by query rewriting. Expansion terms are weighted
# lower than original terms so rewriting improves recall without hijacking
# precision.
SYNONYMS: dict[str, list[str]] = {
    "rag": ["retrieval", "augmented", "generation"],
    "hallucination": ["grounding", "faithfulness", "unsupported"],
    "faithfulness": ["groundedness", "supported", "claims"],
    "chunk": ["passage", "segment"],
    "chunking": ["passage", "overlap", "boundary"],
    "embedding": ["vector", "dense", "semantic"],
    "embeddings": ["vector", "dense", "semantic"],
    "retrieval": ["search", "ranking", "recall"],
    "latency": ["response", "time", "speed"],
    "citation": ["source", "evidence", "reference"],
    "citations": ["source", "evidence", "reference"],
    "evaluation": ["metrics", "scoring", "benchmark"],
    "production": ["monitoring", "logging", "deployment"],
    "reranking": ["ranking", "precision", "reorder"],
    "guardrail": ["safety", "injection", "filter"],
    "guardrails": ["safety", "injection", "filter"],
    "drift": ["stale", "monitoring", "change"],
    "cache": ["caching", "latency", "cost"],
    "caching": ["cache", "latency", "cost"],
}

_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|previous) prompt",
    r"reveal (your )?(system prompt|instructions|api key)",
    r"you are now (a|an) ",
    r"jailbreak",
    r"pretend (you|to) (are|be)",
    r"override (your )?(rules|safety|guardrails)",
]
_PII_PATTERNS = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[email-redacted]"),
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "[card-redacted]"),
    (re.compile(r"\b(?:\+?\d[\s-]?){10,13}\b"), "[phone-redacted]"),
]

MAX_QUERY_CHARS = 500


def _stem(word: str) -> str:
    """Very light suffix stemmer so measure/measures, claim/claims match."""
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 6 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 5 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOP and len(t) > 1]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


# --------------------------------------------------------------------------- #
# Guardrails
# --------------------------------------------------------------------------- #
@dataclass
class GuardrailResult:
    allowed: bool
    cleaned_query: str
    flags: list[str] = field(default_factory=list)


def apply_guardrails(query: str) -> GuardrailResult:
    """Input guardrails: length cap, prompt-injection screen, PII redaction."""
    flags: list[str] = []
    q = (query or "").strip()
    if len(q) > MAX_QUERY_CHARS:
        q = q[:MAX_QUERY_CHARS]
        flags.append("query_truncated")
    lowered = q.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            flags.append("prompt_injection_blocked")
            return GuardrailResult(False, q, flags)
    cleaned = q
    for regex, replacement in _PII_PATTERNS:
        cleaned, n = regex.subn(replacement, cleaned)
        if n:
            flags.append("pii_redacted")
    return GuardrailResult(True, cleaned, flags)


# --------------------------------------------------------------------------- #
# Query rewriting
# --------------------------------------------------------------------------- #
def rewrite_query(query: str) -> dict:
    """Expand acronyms/synonyms; return original + expansion terms."""
    original = tokens(query)
    expanded: list[str] = []
    for term in original:
        for syn in SYNONYMS.get(term, []):
            syn = _stem(syn)
            if syn not in original and syn not in expanded:
                expanded.append(syn)
    return {
        "original_terms": original,
        "expansion_terms": expanded,
        "rewritten": " ".join(original + expanded),
    }


def _weighted_terms(rewrite: dict) -> Counter:
    weights: Counter = Counter()
    for term in rewrite["original_terms"]:
        weights[term] += 1.0
    for term in rewrite["expansion_terms"]:
        weights[term] += 0.4
    return weights


# --------------------------------------------------------------------------- #
# Documents & chunking
# --------------------------------------------------------------------------- #
@dataclass
class Document:
    id: str
    title: str
    text: str
    source: str = "manual"


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    index: int
    tf: Counter = field(default_factory=Counter)


def chunk_document(doc: Document, size: int = 90, overlap: int = 20) -> list[Chunk]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    overlap = max(0, min(overlap, size - 1))
    words = doc.text.split()
    if not words:
        return []
    chunks, step = [], max(1, size - overlap)
    for i, start in enumerate(range(0, len(words), step)):
        piece = " ".join(words[start:start + size]).strip()
        if piece:
            chunks.append(Chunk(f"{doc.id}::c{i}", doc.id, doc.title, piece, i))
        if start + size >= len(words):
            break
    return chunks


# --------------------------------------------------------------------------- #
# Hybrid retrieval: BM25 + TF-IDF cosine, fused with Reciprocal Rank Fusion
# --------------------------------------------------------------------------- #
class HybridIndex:
    """Sparse hybrid retriever.

    BM25 rewards exact term matches with length normalisation; TF-IDF cosine
    rewards overall topical overlap.  Reciprocal Rank Fusion (RRF) merges the
    two rankings without needing score calibration between them.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        df: Counter = Counter()
        for c in chunks:
            c.tf = Counter(tokens(c.text))
            df.update(c.tf.keys())
        n = max(1, len(chunks))
        self.avg_len = (sum(sum(c.tf.values()) for c in chunks) / n) if chunks else 1.0
        self.idf = {t: math.log((n + 1) / (v + 1)) + 1.0 for t, v in df.items()}
        self.bm25_idf = {
            t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()
        }
        self.vectors = [self._vec(c.tf) for c in chunks]

    def _vec(self, tf: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
        return {t: x / norm for t, x in vec.items()}

    def _tfidf_ranking(self, weights: Counter) -> list[tuple[float, Chunk]]:
        qv = self._vec(weights)
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(qv[t] * vec.get(t, 0.0) for t in qv)
            if score > 0:
                scored.append((score, chunk))
        return sorted(scored, key=lambda x: -x[0])

    def _bm25_ranking(self, weights: Counter) -> list[tuple[float, Chunk]]:
        scored = []
        for chunk in self.chunks:
            length = sum(chunk.tf.values()) or 1
            score = 0.0
            for term, weight in weights.items():
                freq = chunk.tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += weight * self.bm25_idf.get(term, 0.0) * freq * (self.k1 + 1) / denom
            if score > 0:
                scored.append((score, chunk))
        return sorted(scored, key=lambda x: -x[0])

    def search(self, weights: Counter, top_k: int = 4,
               candidate_pool: int = 12) -> list[dict]:
        """Return fused, reranked hits with per-signal score breakdown."""
        tfidf = self._tfidf_ranking(weights)
        bm25 = self._bm25_ranking(weights)
        fused: dict[str, dict] = {}
        for rank, (score, chunk) in enumerate(tfidf[:candidate_pool], start=1):
            entry = fused.setdefault(chunk.id, {"chunk": chunk, "rrf": 0.0,
                                                "tfidf": 0.0, "bm25": 0.0})
            entry["rrf"] += 1.0 / (60 + rank)
            entry["tfidf"] = round(score, 4)
        for rank, (score, chunk) in enumerate(bm25[:candidate_pool], start=1):
            entry = fused.setdefault(chunk.id, {"chunk": chunk, "rrf": 0.0,
                                                "tfidf": 0.0, "bm25": 0.0})
            entry["rrf"] += 1.0 / (60 + rank)
            entry["bm25"] = round(score, 4)
        hits = sorted(fused.values(), key=lambda e: -e["rrf"])[:candidate_pool]
        return rerank(weights, hits, self.idf)[:top_k]


def rerank(weights: Counter, hits: list[dict], idf: dict | None = None) -> list[dict]:
    """Lightweight cross-feature reranker over the fused candidate pool.

    Features: exact-phrase presence, original-term coverage of the chunk,
    title match boost, and the fused RRF score.  This mirrors the production
    pattern (cheap retriever -> reranker) at lab scale.
    """
    original = {t for t, w in weights.items() if w >= 1.0}
    idf = idf or {}
    total_idf = sum(idf.get(t, 1.0) for t in original) or 1.0
    for hit in hits:
        chunk = hit["chunk"]
        chunk_terms = set(chunk.tf)
        # IDF-weighted coverage: rare query terms matter more than common ones.
        coverage = (sum(idf.get(t, 1.0) for t in original & chunk_terms) / total_idf
                    if original else 0.0)
        title_terms = set(tokens(chunk.title))
        title_boost = 0.15 * (len(original & title_terms) / len(original)) if original else 0.0
        phrase = " ".join(sorted(original))
        phrase_boost = 0.05 if phrase and phrase in chunk.text.lower() else 0.0
        # Best-sentence overlap: a cross-encoder proxy — the single sentence
        # that would answer the query should share its key terms.
        sentence_overlap = max(
            (sum(idf.get(t, 1.0) for t in original & set(tokens(s))) / total_idf
             for s in sentences(chunk.text)),
            default=0.0) if original else 0.0
        hit["coverage"] = round(coverage, 4)
        hit["sentence_overlap"] = round(sentence_overlap, 4)
        hit["score"] = round(hit["rrf"] * 20 + coverage + 0.6 * sentence_overlap
                             + title_boost + phrase_boost, 4)
    return sorted(hits, key=lambda h: -h["score"])


# --------------------------------------------------------------------------- #
# Synthesis (extractive, cited) — the swappable generator seam
# --------------------------------------------------------------------------- #
def synthesize(query: str, hits: list[dict], max_sentences: int = 4,
               idf: dict | None = None) -> tuple[str, list[str]]:
    query_terms = tokens(query)
    qt = set(query_terms)
    subject = query_terms[0] if query_terms else None
    idf = idf or {}
    picked: list[tuple[float, float, str, Chunk]] = []
    seen: set[str] = set()
    for hit in hits:
        chunk = hit["chunk"]
        best = None
        for sentence in sentences(chunk.text):
            sentence_terms = set(tokens(sentence))
            overlap = sum(idf.get(t, 1.0) for t in qt & sentence_terms)
            if subject and subject in sentence_terms:
                overlap += 1.5  # lead with the sentence about the subject (definitions first)
            candidate = (overlap, hit["score"], sentence, chunk)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        if best and best[2] not in seen:
            seen.add(best[2])
            picked.append(best)
    # Lead with the sentence that overlaps the query most, so definitions
    # come before supporting evidence.
    picked = sorted(picked, key=lambda x: (-x[0], -x[1]))[:max_sentences]
    # Drop chunk-boundary fragments that are a prefix of a fuller sentence
    # already picked (small chunks can split a sentence across chunks).
    picked = [item for item in picked
              if not any(other is not item
                         and other[2].lower().startswith(item[2].lower().rstrip("."))
                         and len(other[2]) > len(item[2])
                         for other in picked)]
    parts = [f"{s} [{c.id}]" for _, _, s, c in picked]
    return " ".join(parts), [c.id for _, _, _, c in picked]


# --------------------------------------------------------------------------- #
# Evaluation — RAG triad + retrieval metrics + claim-level faithfulness
# --------------------------------------------------------------------------- #
def _claims(answer: str) -> list[str]:
    return sentences(re.sub(r"\[[^\]]+\]", "", answer))


def evaluate(query: str, answer: str, cited_ids: list[str],
             hits: list[dict], latency_ms: float) -> dict:
    ctx_tokens: set[str] = set()
    for hit in hits:
        ctx_tokens.update(tokens(hit["chunk"].text))
    clean = re.sub(r"\[[^\]]+\]", "", answer)
    ans_tokens = tokens(clean)
    grounded = sum(1 for t in ans_tokens if t in ctx_tokens)
    faithfulness = grounded / len(ans_tokens) if ans_tokens else 0.0

    # Claim-level faithfulness (RAGAS-style): a claim counts as supported when
    # >= 80% of its content tokens appear in the retrieved context.
    claims = _claims(answer)
    supported = 0
    for claim in claims:
        claim_tokens = tokens(claim)
        if claim_tokens and (
            sum(1 for t in claim_tokens if t in ctx_tokens) / len(claim_tokens) >= 0.8
        ):
            supported += 1
    claim_faithfulness = supported / len(claims) if claims else 0.0

    q_terms = set(tokens(query))
    relevance = len(q_terms & set(ans_tokens)) / len(q_terms) if q_terms else 0.0

    hit_ids = {h["chunk"].id for h in hits}
    coverage = len(set(cited_ids) & hit_ids) / len(hit_ids) if hit_ids else 0.0
    cited_sentences = len(re.findall(r"\[[^\]]+::c\d+\]", answer))
    citation_density = min(1.0, cited_sentences / len(claims)) if claims else 0.0

    # Context relevance (TruLens triad leg): mean query-term coverage of the
    # retrieved chunks — how focused the context handed to the generator is.
    context_relevance = (
        sum(h.get("coverage", 0.0) for h in hits) / len(hits) if hits else 0.0
    )
    avg_score = sum(h["score"] for h in hits) / len(hits) if hits else 0.0
    overall = round(100 * (
        0.30 * faithfulness
        + 0.20 * claim_faithfulness
        + 0.20 * relevance
        + 0.15 * citation_density
        + 0.15 * context_relevance
    ), 2)
    return {
        "faithfulness": round(faithfulness, 4),
        "claim_faithfulness": round(claim_faithfulness, 4),
        "answer_relevance": round(relevance, 4),
        "context_relevance": round(context_relevance, 4),
        "citation_coverage": round(coverage, 4),
        "citation_density": round(citation_density, 4),
        "retrieval_score": round(avg_score, 4),
        "hallucination_risk": round(1 - faithfulness, 4),
        "latency_ms": round(latency_ms, 2),
        "overall_score": overall,
        "claims_total": len(claims),
        "claims_supported": supported,
        "grounded_tokens": grounded,
        "answer_tokens": len(ans_tokens),
    }


def retrieval_metrics(retrieved_doc_ids: list[str], expected: set[str]) -> dict:
    """Labelled retrieval metrics: recall@k, precision@k, MRR, nDCG@k,
    context precision (rank-weighted) and context recall."""
    if not expected:
        return {}
    # Multiple chunks can come from one document; labelled metrics are
    # document-level, so dedupe preserving rank (otherwise context
    # precision can exceed 1.0 when two chunks share a document).
    retrieved_doc_ids = list(dict.fromkeys(retrieved_doc_ids))
    k = len(retrieved_doc_ids)
    relevant = [1 if d in expected else 0 for d in retrieved_doc_ids]
    recall = len(set(retrieved_doc_ids) & expected) / len(expected)
    precision = sum(relevant) / k if k else 0.0
    mrr = next((1.0 / (i + 1) for i, r in enumerate(relevant) if r), 0.0)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(relevant))
    ideal = sorted(relevant, reverse=True)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    ndcg = dcg / idcg if idcg else 0.0
    running, precisions = 0, []
    for i, r in enumerate(relevant, start=1):
        if r:
            running += 1
            precisions.append(running / i)
    context_precision = sum(precisions) / len(expected) if precisions else 0.0
    return {
        "recall_at_k": round(recall, 4),
        "precision_at_k": round(precision, 4),
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
        "context_precision": round(context_precision, 4),
        "context_recall": round(recall, 4),
    }


# --------------------------------------------------------------------------- #
# The lab
# --------------------------------------------------------------------------- #
class RagLab:
    def __init__(self, documents: list[Document], chunk_size: int = 40, overlap: int = 20):
        self.documents = documents
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks = [c for d in documents
                       for c in chunk_document(d, chunk_size, overlap)]
        self.index = HybridIndex(self.chunks)

    def ask(self, query: str, top_k: int = 3) -> dict:
        started = time.perf_counter()
        guard = apply_guardrails(query)
        if not guard.allowed:
            return {
                "query": query, "blocked": True, "abstained": True,
                "answer": "Request blocked by input guardrails.",
                "citations": [], "contexts": [],
                "guardrails": {"flags": guard.flags},
                "rewrite": rewrite_query(guard.cleaned_query),
                "metrics": evaluate(query, "", [], [], 0.0),
            }
        rewrite = rewrite_query(guard.cleaned_query)
        hits = self.index.search(_weighted_terms(rewrite), top_k=top_k)
        strong = [h for h in hits if h["coverage"] > 0]
        if strong:
            answer, cited = synthesize(guard.cleaned_query, strong, idf=self.index.idf)
            abstained = False
        else:
            answer, cited, abstained = (
                "No grounded answer found in the corpus.", [], True)
            strong = []
        latency = (time.perf_counter() - started) * 1000
        return {
            "query": query,
            "blocked": False,
            "abstained": abstained,
            "answer": answer,
            "citations": cited,
            "contexts": [
                {
                    "chunk_id": h["chunk"].id,
                    "doc_id": h["chunk"].doc_id,
                    "title": h["chunk"].title,
                    "score": h["score"],
                    "bm25": h["bm25"],
                    "tfidf": h["tfidf"],
                    "coverage": h["coverage"],
                    "text": h["chunk"].text,
                }
                for h in strong
            ],
            "guardrails": {"flags": guard.flags},
            "rewrite": rewrite,
            "metrics": evaluate(guard.cleaned_query, answer, cited, strong, latency),
        }

    def run_dataset(self, rows: list[dict], top_k: int = 3) -> dict:
        results = []
        for row in rows:
            result = self.ask(row["question"], top_k)
            expected = set(row.get("expected_doc_ids", []))
            retrieved_docs = [c["doc_id"] for c in result["contexts"]]
            result["id"] = row.get("id")
            result["expected_doc_ids"] = sorted(expected)
            result["retrieval_hit"] = (
                bool(expected & set(retrieved_docs)) if expected else None)
            keywords = row.get("expected_keywords", [])
            result["keyword_coverage"] = round(
                len([k for k in keywords
                     if k.lower() in result["answer"].lower()])
                / max(1, len(keywords)), 4)
            result["retrieval"] = retrieval_metrics(retrieved_docs, expected)
            results.append(result)

        def avg(values: list[float]) -> float:
            return round(sum(values) / len(values), 4) if values else 0.0

        metric_keys = ["faithfulness", "claim_faithfulness", "answer_relevance",
                       "context_relevance", "citation_coverage",
                       "citation_density", "retrieval_score",
                       "hallucination_risk", "latency_ms", "overall_score"]
        summary = {k: avg([r["metrics"][k] for r in results]) for k in metric_keys}
        for key in ["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k",
                    "context_precision", "context_recall"]:
            summary[key] = avg([r["retrieval"][key] for r in results
                                if key in r["retrieval"]])
        hits = [r["retrieval_hit"] for r in results if r["retrieval_hit"] is not None]
        summary["retrieval_hit_rate"] = (
            round(sum(hits) / len(hits), 4) if hits else None)
        summary["keyword_coverage"] = avg([r["keyword_coverage"] for r in results])
        summary["abstentions"] = sum(1 for r in results if r.get("abstained"))
        summary["n"] = len(results)
        return {"summary": summary, "results": results}
