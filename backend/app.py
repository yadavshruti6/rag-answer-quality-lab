"""REST API using only the Python standard library (runs anywhere).

Production concerns handled here: structured request logging with request
ids, input validation with bounds, consistent JSON error shape, security
headers, a simple per-IP rate limit, experiment-history persistence, a
Markdown report export, and a machine-readable OpenAPI description.
"""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from backend.rag import Document, RagLab

ROOT = Path(__file__).resolve().parent.parent
HISTORY_FILE = Path(os.environ.get(
    "RAG_HISTORY_FILE", ROOT / "data" / "experiment_history.jsonl"))
RATE_LIMIT = int(os.environ.get("RAG_RATE_LIMIT", "120"))  # requests / minute / IP

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("rag-lab")

_docs = [Document(**d) for d in json.loads((ROOT / "data/corpus.json").read_text())]
DATASET = [json.loads(line) for line in
           (ROOT / "data/eval_dataset.jsonl").read_text().splitlines() if line.strip()]
_lab_cache: dict[tuple[int, int], RagLab] = {}


def load_lab(chunk_size: int = 40, overlap: int = 20) -> RagLab:
    key = (chunk_size, overlap)
    if key not in _lab_cache:
        _lab_cache[key] = RagLab(_docs, chunk_size, overlap)
    return _lab_cache[key]


LAB = load_lab()
_hits: dict[str, deque] = defaultdict(deque)


def rate_limited(ip: str) -> bool:
    now = time.time()
    window = _hits[ip]
    while window and window[0] < now - 60:
        window.popleft()
    window.append(now)
    return len(window) > RATE_LIMIT


def record_history(kind: str, payload: dict) -> None:
    entry = {"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, **payload}
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY_FILE.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError as exc:  # history must never break a request
        log.warning("history write failed: %s", exc)


def read_history(limit: int = 20) -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    lines = HISTORY_FILE.read_text().splitlines()[-limit:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(out))


def markdown_report(summary: dict, results: list[dict]) -> str:
    lines = [
        "# RAG Answer Quality Lab — Evaluation Report",
        "",
        f"Generated {datetime.now(timezone.utc).isoformat()} · "
        f"{summary.get('n', 0)} labelled questions",
        "",
        "| Metric | Score |",
        "|---|---|",
    ]
    for key, value in summary.items():
        lines.append(f"| {key.replace('_', ' ')} | {value} |")
    lines += ["", "## Per-question results", "",
              "| ID | Hit | Overall | Faithfulness | MRR | Latency ms |",
              "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| {r.get('id')} | {r.get('retrieval_hit')} | "
            f"{r['metrics']['overall_score']} | {r['metrics']['faithfulness']} | "
            f"{r.get('retrieval', {}).get('mrr', '-')} | "
            f"{r['metrics']['latency_ms']} |")
    lines += ["", "_Reproduce: `GET /api/evaluate` on a running instance._"]
    return "\n".join(lines) + "\n"


OPENAPI = {
    "openapi": "3.0.3",
    "info": {"title": "RAG Answer Quality Lab API", "version": "2.0.0",
             "description": "Grounded cited answers + RAG-triad evaluation."},
    "paths": {
        "/api/health": {"get": {"summary": "Status, document/chunk counts"}},
        "/api/corpus": {"get": {"summary": "Indexed documents"}},
        "/api/ask": {"post": {"summary": "Ask a question",
                              "requestBody": {"content": {"application/json": {
                                  "schema": {"type": "object", "required": ["query"],
                                             "properties": {
                                                 "query": {"type": "string"},
                                                 "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
                                                 "chunk_size": {"type": "integer", "minimum": 30, "maximum": 300},
                                                 "overlap": {"type": "integer", "minimum": 0, "maximum": 100}}}}}}}},
        "/api/evaluate": {"get": {"summary": "Run labelled dataset"}},
        "/api/experiment": {"post": {"summary": "Chunk-size x top-k sweep, ranked; persisted to history"}},
        "/api/history": {"get": {"summary": "Recent experiment/evaluation runs"}},
        "/api/report": {"get": {"summary": "Markdown evaluation report download"}},
        "/api/docs": {"get": {"summary": "This OpenAPI description"}},
    },
}

STATIC = {"/": ("frontend/index.html", "text/html; charset=utf-8"),
          "/index.html": ("frontend/index.html", "text/html; charset=utf-8"),
          "/app.js": ("frontend/app.js", "text/javascript"),
          "/styles.css": ("frontend/styles.css", "text/css")}


def _bounded_int(value, default: int, low: int, high: int, name: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer")
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


class Handler(BaseHTTPRequestHandler):
    server_version = "RagLab/2.0"

    # -- plumbing ---------------------------------------------------------- #
    def _send(self, obj, code: int = 200, ctype: str = "application/json",
              extra: dict | None = None):
        body = obj if isinstance(obj, bytes) else (
            obj.encode() if isinstance(obj, str) else json.dumps(obj).encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Request-Id", getattr(self, "request_id", "-"))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code: int, message: str):
        self._send({"error": message, "request_id": self.request_id}, code)

    def _begin(self) -> bool:
        self.request_id = uuid.uuid4().hex[:12]
        self.started = time.perf_counter()
        if rate_limited(self.client_address[0]):
            self._error(429, "rate limit exceeded, retry in a minute")
            return False
        return True

    def _finish(self, route: str):
        ms = (time.perf_counter() - self.started) * 1000
        log.info("rid=%s %s %s %.1fms", self.request_id, self.command, route, ms)

    # -- routes ------------------------------------------------------------ #
    def do_GET(self):
        if not self._begin():
            return
        parsed = urlparse(self.path)
        path, query = parsed.path, parse_qs(parsed.query)
        try:
            if path == "/api/health":
                self._send({"status": "ok", "version": "2.0.0",
                            "documents": len(LAB.documents),
                            "chunks": len(LAB.chunks),
                            "eval_questions": len(DATASET)})
            elif path == "/api/corpus":
                self._send([{"id": d.id, "title": d.title, "source": d.source,
                             "words": len(d.text.split())} for d in LAB.documents])
            elif path == "/api/evaluate":
                top_k = _bounded_int(query.get("top_k", [3])[0], 3, 1, 8, "top_k")
                result = LAB.run_dataset(DATASET, top_k)
                record_history("evaluate", {"top_k": top_k,
                                            "summary": result["summary"]})
                self._send(result)
            elif path == "/api/history":
                limit = _bounded_int(query.get("limit", [20])[0], 20, 1, 100, "limit")
                self._send({"history": read_history(limit)})
            elif path == "/api/report":
                result = LAB.run_dataset(DATASET)
                self._send(markdown_report(result["summary"], result["results"]),
                           ctype="text/markdown; charset=utf-8",
                           extra={"Content-Disposition":
                                  "attachment; filename=rag-evaluation-report.md"})
            elif path == "/api/docs":
                self._send(OPENAPI)
            elif path in STATIC:
                rel, ctype = STATIC[path]
                self._send((ROOT / rel).read_bytes(), ctype=ctype)
            else:
                self._error(404, "not found")
        except ValueError as exc:
            self._error(400, str(exc))
        except Exception:  # never leak stack traces to clients
            log.exception("rid=%s unhandled error", self.request_id)
            self._error(500, "internal error")
        self._finish(path)

    def do_POST(self):
        if not self._begin():
            return
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 64_000:
                return self._error(413, "payload too large")
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._error(400, "invalid json")
            if not isinstance(payload, dict):
                return self._error(400, "json object required")

            if path == "/api/ask":
                query = str(payload.get("query", "")).strip()
                if not query:
                    return self._error(400, "query required")
                top_k = _bounded_int(payload.get("top_k", 3), 3, 1, 8, "top_k")
                chunk_size = _bounded_int(payload.get("chunk_size", 40), 40, 30, 300,
                                          "chunk_size")
                overlap = _bounded_int(payload.get("overlap", 20), 20, 0, 100,
                                       "overlap")
                result = load_lab(chunk_size, overlap).ask(query, top_k)
                result["request_id"] = self.request_id
                self._send(result)
            elif path == "/api/experiment":
                chunk_sizes = payload.get("chunk_sizes", [50, 90, 140])
                top_ks = payload.get("top_ks", [2, 4, 6])
                if not (isinstance(chunk_sizes, list) and isinstance(top_ks, list)
                        and 1 <= len(chunk_sizes) <= 6 and 1 <= len(top_ks) <= 6):
                    return self._error(400, "chunk_sizes/top_ks must be lists of 1-6")
                rows = []
                for cs in chunk_sizes:
                    cs = _bounded_int(cs, 90, 30, 300, "chunk_size")
                    for k in top_ks:
                        k = _bounded_int(k, 4, 1, 8, "top_k")
                        summary = load_lab(cs, 20).run_dataset(DATASET, k)["summary"]
                        rows.append({"chunk_size": cs, "top_k": k, **summary})
                rows.sort(key=lambda r: -r["overall_score"])
                record_history("experiment", {"best": rows[0], "runs": len(rows)})
                self._send({"experiments": rows, "best": rows[0]})
            else:
                self._error(404, "not found")
        except ValueError as exc:
            self._error(400, str(exc))
        except Exception:
            log.exception("rid=%s unhandled error", self.request_id)
            self._error(500, "internal error")
        self._finish(path)

    def log_message(self, *args):  # structured logging replaces default
        pass


def main():
    port = int(os.environ.get("PORT", "8000"))
    log.info("RAG Answer Quality Lab on http://localhost:%d (%d docs, %d chunks)",
             port, len(LAB.documents), len(LAB.chunks))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
