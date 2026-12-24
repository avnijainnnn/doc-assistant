import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.api import create_app
from app.graph import build_graph, cost_usd
from app.llm import MockModel, NvidiaModel, load_model
from app.pages import MARKER
from tests.conftest import CHUNKS


@pytest.fixture(scope="session")
def client(searcher):
    with TestClient(create_app((searcher, MockModel()))) as c:
        yield c


@pytest.mark.parametrize("method", ["keyword", "vector", "hybrid"])
def test_ask_returns_exactly_the_agreed_shape(client, method):
    reply = client.post("/ask", json={"question": "How long must employees retain receipts?", "config": method})
    body = reply.json()
    assert reply.status_code == 200
    assert set(body) == {"answer", "found", "citations", "retrieved", "usage", "latency_ms"}
    assert set(body["citations"][0]) == {"doc_id", "page", "quote"}
    assert set(body["retrieved"][0]) == {"doc_id", "page", "text", "score"}
    assert set(body["usage"]) == {"input_tokens", "output_tokens", "cost_usd"}
    assert body["found"] is True and isinstance(body["latency_ms"], int)


def test_unanswerable_question(client):
    body = client.post("/ask", json={"question": "Who won the cricket world cup?", "config": "hybrid"}).json()
    assert body["found"] is False and body["citations"] == []


@pytest.mark.parametrize("bad", [{"question": "", "config": "hybrid"}, {"question": "   ", "config": "hybrid"},
                                 {"question": "x", "config": "magic"}, {"config": "hybrid"},
                                 {"question": "x" * 1001, "config": "hybrid"}])
def test_bad_requests_are_refused(client, bad):
    assert client.post("/ask", json=bad).status_code == 422


def test_model_failure_gives_502_without_details(searcher):
    class Broken:
        name = "broken"

        def draft(self, *args):
            raise ConnectionError("secret detail")

    app = create_app()
    app.state.graph = build_graph(searcher, Broken())
    reply = TestClient(app).post("/ask", json={"question": "receipts", "config": "keyword"})
    assert reply.status_code == 502 and "secret" not in reply.text


def test_health_says_it_is_a_mock(client):
    assert client.get("/health").json()["is_mock"] is True


def test_missing_key_is_a_clear_error_not_a_silent_mock(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "nvidia")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        load_model()


def test_real_model_code_against_a_local_stand_in_server(monkeypatch):
    """Checks our request and how we read the reply. It says nothing about NVIDIA's service."""
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            seen["path"], seen["auth"] = self.path, self.headers["Authorization"]
            content = json.dumps({"found": True, "answer": "3 years", "citations": [
                {"passage": 3, "quote": "retain original receipts for 3 years"}]})
            body = json.dumps({"id": "1", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(config, "LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-value")
    try:
        draft, usage = NvidiaModel().draft("How long?", CHUNKS)
    finally:
        server.shutdown()
    assert draft.citations[0].passage == 3 and usage == (50, 7)
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer test-value"
    assert seen["response_format"]["type"] == "json_schema"
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["model"] == config.LLM_MODEL and 'page="3"' in seen["messages"][1]["content"]


def test_cost(monkeypatch):
    assert cost_usd(1000, 1000) == 0  # no price set
    monkeypatch.setattr(config, "PRICE_IN", 1.0)
    monkeypatch.setattr(config, "PRICE_OUT", 2.0)
    assert cost_usd(1_000_000, 500_000) == 2.0


def test_the_page_and_its_files_are_served(client):
    assert "Policy document assistant" in client.get("/").text
    assert client.get("/app.js").status_code == client.get("/style.css").status_code == 200


def test_page_image_marks_the_quote(client):
    plain = client.get("/page/expenses/3.png")
    marked = client.get("/page/expenses/3.png", params={"quote": "retain original receipts for compliance and audit purposes"})
    assert plain.headers["content-type"] == marked.headers["content-type"] == "image/png"

    def lime(reply):
        colours = Image.open(io.BytesIO(reply.content)).getcolors(1 << 24)
        return sum(count for count, colour in colours if colour == MARKER)

    assert lime(plain) == 0 and lime(marked) > 1000


@pytest.mark.parametrize("path", ["/page/expenses/0.png", "/page/expenses/999.png", "/page/nothing/1.png",
                                  "/page/..%2F..%2Frequirements/1.png"])
def test_unknown_pages_give_404(client, path):
    assert client.get(path).status_code == 404
