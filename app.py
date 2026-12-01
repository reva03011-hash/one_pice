"""Lightweight WSGI web entrypoint for Vercel and local preview."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
from collections import Counter
from typing import Callable
from wsgiref.simple_server import make_server

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_QUERY = "How does a transistor work?"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DOCUMENTS = [
    "The MOSFET gate voltage controls the channel drain current.",
    "A capacitor stores electrostatic energy inside an electric field.",
    "Python uses indentation cleanly to delimit code blocks.",
]
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _tfidf_search(query: str, docs: list[str], top_k: int = 3) -> list[dict]:
    """Compute lightweight TF-IDF cosine distance without heavy ML dependencies."""
    doc_tokens = [_tokenize(d) for d in docs]
    q_tokens = _tokenize(query)
    if not q_tokens:
        return [{"document": d, "distance": 1.0} for d in docs[:top_k]]

    n_docs = len(docs)
    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        df.update(set(tokens))

    def vectorize(tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        vec: dict[str, float] = {}
        for term, count in tf.items():
            # Smooth IDF keeps terms present in all docs non-zero while down-weighting them.
            idf = math.log((1 + n_docs) / (1 + df.get(term, 0))) + 1.0
            vec[term] = (count / total) * idf
        return vec

    q_vec = vectorize(q_tokens)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored: list[dict] = []
    for doc, tokens in zip(docs, doc_tokens):
        d_vec = vectorize(tokens)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        similarity = dot / (q_norm * d_norm)
        scored.append({"document": doc, "distance": round(1.0 - similarity, 4)})

    scored.sort(key=lambda item: item["distance"])
    return scored[:top_k]


def _chromadb_available() -> bool:
    return importlib.util.find_spec("chromadb") is not None


def search_documents(query: str) -> dict:
    """Search sample ECE sentences using ChromaDB if installed, else TF-IDF."""
    cleaned = query.strip() or DEFAULT_QUERY
    if _chromadb_available():
        try:
            import chromadb

            client = chromadb.Client()
            collection = client.get_or_create_collection("day1_semantic_demo")
            collection.upsert(
                documents=DOCUMENTS,
                ids=[f"doc{i + 1}" for i in range(len(DOCUMENTS))],
            )
            res = collection.query(
                query_texts=[cleaned],
                n_results=len(DOCUMENTS),
                include=["documents", "distances"],
            )
            matches = [
                {"document": doc, "distance": round(float(dist), 4)}
                for doc, dist in zip(res["documents"][0], res["distances"][0])
            ]
            return {"query": cleaned, "backend": "chromadb", "results": matches}
        except Exception:
            pass

    return {
        "query": cleaned,
        "backend": "tfidf-lite",
        "results": _tfidf_search(cleaned, DOCUMENTS, top_k=len(DOCUMENTS)),
    }


def check_groq(prompt: str = "Say hello in 1 word.") -> dict:
    """Check Groq API connectivity using GROQ_API_KEY from environment."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    if not api_key or api_key == "gsk_replace_with_your_real_key":
        return {
            "connected": False,
            "model": model,
            "message": "GROQ_API_KEY is not configured in environment variables.",
        }

    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt.strip() or "Say hello in 1 word."}],
            "max_tokens": 64,
        },
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    reply = data["choices"][0]["message"]["content"].strip()
    return {"connected": True, "model": model, "reply": reply}


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Agentic AI VAP — Day 1 Lab</title>
  <style>
    :root { color-scheme: dark; --bg: #0b1020; --card: #131b31; --border: #243252; --text: #e6ecff; --muted: #93a4cc; --accent: #60a5fa; --ok: #34d399; --warn: #fbbf24; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 2rem 1rem; }
    main { max-width: 780px; margin: 0 auto; display: grid; gap: 1.25rem; }
    h1 { margin: 0; font-size: 1.6rem; }
    p.sub { margin: 0.35rem 0 0; color: var(--muted); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 1.25rem; }
    .row { display: flex; gap: 0.6rem; margin-top: 0.75rem; }
    input { flex: 1; background: #0b1020; border: 1px solid var(--border); border-radius: 8px; padding: 0.65rem 0.85rem; color: var(--text); font-size: 0.95rem; }
    button { background: var(--accent); color: #071022; border: none; border-radius: 8px; padding: 0.65rem 1rem; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
    ul { list-style: none; padding: 0; margin: 1rem 0 0; display: grid; gap: 0.5rem; }
    li { background: #0d1428; border: 1px solid var(--border); border-radius: 8px; padding: 0.65rem 0.85rem; display: flex; justify-content: space-between; gap: 1rem; }
    .badge { font-family: ui-monospace, monospace; font-size: 0.85rem; color: var(--ok); white-space: nowrap; }
    .meta { margin-top: 0.65rem; font-size: 0.88rem; color: var(--muted); }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Agentic AI VAP — Day 1 Lab</h1>
      <p class="sub">Lightweight semantic document search &amp; Groq API verification deployed on Vercel.</p>
    </header>

    <section class="card">
      <h2>Document Search</h2>
      <form id="search-form" class="row">
        <input id="query" type="text" value="How does a transistor work?" placeholder="Enter a search query..." />
        <button type="submit">Search</button>
      </form>
      <div id="search-meta" class="meta"></div>
      <ul id="results"></ul>
    </section>

    <section class="card">
      <h2>Groq API Verification</h2>
      <div class="row">
        <input id="prompt" type="text" value="Say hello in 1 word." placeholder="Prompt for Groq..." />
        <button id="verify-btn" type="button">Test Groq</button>
      </div>
      <div id="verify-out" class="meta">Click "Test Groq" to check GROQ_API_KEY connectivity.</div>
    </section>
  </main>

  <script>
    const resultsEl = document.getElementById("results");
    const metaEl = document.getElementById("search-meta");
    const queryEl = document.getElementById("query");

    async function runSearch(e) {
      if (e) e.preventDefault();
      metaEl.textContent = "Searching...";
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: queryEl.value }),
      });
      const data = await res.json();
      metaEl.textContent = `Backend: ${data.backend} | Query: "${data.query}"`;
      resultsEl.replaceChildren(
        ...data.results.map((r) => {
          const li = document.createElement("li");
          const docSpan = document.createElement("span");
          docSpan.textContent = r.document;
          const badge = document.createElement("span");
          badge.className = "badge";
          badge.textContent = `dist=${r.distance.toFixed(3)}`;
          li.append(docSpan, badge);
          return li;
        })
      );
    }

    document.getElementById("search-form").addEventListener("submit", runSearch);
    document.getElementById("verify-btn").addEventListener("click", async () => {
      const out = document.getElementById("verify-out");
      out.textContent = "Checking Groq API...";
      const res = await fetch("/api/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: document.getElementById("prompt").value }),
      });
      const data = await res.json();
      out.textContent = data.connected
        ? `Connected (${data.model}): ${data.reply}`
        : `Not connected (${data.model}): ${data.message}`;
    });

    runSearch();
  </script>
</body>
</html>
"""


def _read_json_body(environ: dict) -> dict:
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError as exc:
        raise ValueError("Invalid Content-Length header") from exc
    if length <= 0:
        return {}
    raw = environ["wsgi.input"].read(length)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid JSON request body") from exc
    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object")
    return payload


def _respond(
    start_response: Callable,
    status: str,
    body: bytes,
    content_type: str,
) -> list[bytes]:
    headers = [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
    ]
    start_response(status, headers)
    return [body]


def _json_response(start_response: Callable, status: str, payload: dict) -> list[bytes]:
    body = json.dumps(payload).encode("utf-8")
    return _respond(start_response, status, body, "application/json; charset=utf-8")


def app(environ: dict, start_response: Callable) -> list[bytes]:
    """PEP 3333 WSGI entrypoint recognized by Vercel's Python runtime."""
    method = environ.get("REQUEST_METHOD", "GET").upper()
    path = environ.get("PATH_INFO", "/") or "/"

    if method == "GET" and path == "/":
        return _respond(
            start_response,
            "200 OK",
            _INDEX_HTML.encode("utf-8"),
            "text/html; charset=utf-8",
        )

    if method == "GET" and path == "/api/health":
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        return _json_response(
            start_response,
            "200 OK",
            {
                "status": "ok",
                "chromadb_available": _chromadb_available(),
                "groq_configured": bool(api_key and api_key != "gsk_replace_with_your_real_key"),
            },
        )

    if method == "POST" and path == "/api/search":
        try:
            body = _read_json_body(environ)
        except ValueError as exc:
            return _json_response(start_response, "400 Bad Request", {"error": str(exc)})
        query = str(body.get("query", DEFAULT_QUERY))
        return _json_response(start_response, "200 OK", search_documents(query))

    if method == "POST" and path == "/api/verify":
        try:
            body = _read_json_body(environ)
        except ValueError as exc:
            return _json_response(start_response, "400 Bad Request", {"error": str(exc)})
        prompt = str(body.get("prompt", "Say hello in 1 word."))
        try:
            return _json_response(start_response, "200 OK", check_groq(prompt))
        except requests.RequestException as exc:
            return _json_response(
                start_response,
                "502 Bad Gateway",
                {"connected": False, "message": str(exc)},
            )

    return _json_response(start_response, "404 Not Found", {"error": "Not found"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    with make_server("127.0.0.1", port, app) as server:
        print(f"Serving on http://127.0.0.1:{port}")
        server.serve_forever()
