"""Unit tests for app.py WSGI routes and lightweight search fallback."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import app as app_module


def _call_wsgi(method: str, path: str, body: bytes | None = None) -> tuple[str, dict, bytes]:
    captured: dict = {}

    def start_response(status: str, headers: list[tuple[str, str]]) -> None:
        captured["status"] = status
        captured["headers"] = dict(headers)

    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "CONTENT_LENGTH": str(len(body)) if body is not None else "0",
        "wsgi.input": io.BytesIO(body or b""),
    }
    chunks = app_module.app(environ, start_response)
    return captured["status"], captured["headers"], b"".join(chunks)


def test_index_serves_html() -> None:
    status, headers, body = _call_wsgi("GET", "/")
    assert status == "200 OK"
    assert "text/html" in headers["Content-Type"]
    assert b"Agentic AI VAP" in body


def test_health_endpoint() -> None:
    status, _, body = _call_wsgi("GET", "/api/health")
    assert status == "200 OK"
    data = json.loads(body)
    assert data["status"] == "ok"
    assert isinstance(data["chromadb_available"], bool)
    assert isinstance(data["groq_configured"], bool)


def test_search_tfidf_fallback_ranks_relevant_doc_first() -> None:
    payload = json.dumps({"query": "MOSFET gate voltage drain current"}).encode("utf-8")
    with patch.object(app_module, "_chromadb_available", return_value=False):
        status, _, body = _call_wsgi("POST", "/api/search", payload)
    assert status == "200 OK"
    data = json.loads(body)
    assert data["backend"] == "tfidf-lite"
    assert "MOSFET" in data["results"][0]["document"]


def test_search_falls_back_when_chromadb_import_errors() -> None:
    payload = json.dumps({"query": "capacitor electric field"}).encode("utf-8")
    with patch.object(app_module, "_chromadb_available", return_value=True), patch.dict(
        "sys.modules", {"chromadb": None}
    ):
        status, _, body = _call_wsgi("POST", "/api/search", payload)
    assert status == "200 OK"
    data = json.loads(body)
    assert data["backend"] == "tfidf-lite"
    assert "capacitor" in data["results"][0]["document"]


def test_search_rejects_invalid_json() -> None:
    status, _, body = _call_wsgi("POST", "/api/search", b"{bad json")
    assert status == "400 Bad Request"
    assert "error" in json.loads(body)


def test_verify_handles_missing_key(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    status, _, body = _call_wsgi("POST", "/api/verify", b"{}")
    assert status == "200 OK"
    data = json.loads(body)
    assert data["connected"] is False


def test_verify_mocked_groq_success(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_value")

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "Hello!"}}]}

    with patch.object(app_module.requests, "post", return_value=FakeResp()):
        status, _, body = _call_wsgi("POST", "/api/verify", json.dumps({"prompt": "Hi"}).encode())

    assert status == "200 OK"
    data = json.loads(body)
    assert data["connected"] is True
    assert data["reply"] == "Hello!"


def test_not_found() -> None:
    status, _, _ = _call_wsgi("GET", "/missing")
    assert status == "404 Not Found"
