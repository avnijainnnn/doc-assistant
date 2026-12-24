"""Step 5: the web API, which also serves the page in web/. API docs are at /docs."""
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.graph import build_graph, cost_usd
from app.pages import draw_page

log = logging.getLogger("uvicorn.error")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    config: Literal["keyword", "vector", "hybrid"] = "hybrid"


class Citation(BaseModel):
    doc_id: str
    page: int
    quote: str


class Passage(BaseModel):
    doc_id: str
    page: int
    text: str
    score: float


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cost_usd: float


class Answer(BaseModel):
    answer: str
    found: bool
    citations: list[Citation]
    retrieved: list[Passage]
    usage: Usage
    latency_ms: int


def load_parts():
    """Load the index (building it on first use) and the language model."""
    from app import ingest
    from app.embed import Embedder
    from app.llm import load_model
    from app.search import Searcher

    model = load_model()  # first, so a missing key fails straight away
    if not (config.INDEX_DIR / "chunks.json").exists():
        ingest.main()
    return Searcher(config.INDEX_DIR, Embedder()), model


def create_app(parts=None) -> FastAPI:
    """Tests pass in their own (searcher, model); normally they are loaded at start."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.searcher, app.state.model = parts or load_parts()
        app.state.graph = build_graph(app.state.searcher, app.state.model)
        yield
        app.state.searcher.db.close()

    app = FastAPI(title="Policy document assistant", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": app.state.model.name,
                "is_mock": app.state.model.name.startswith("mock"),
                "documents": sorted({c["doc_id"] for c in app.state.searcher.chunks})}

    @app.post("/ask")
    def ask(body: Question) -> Answer:
        start = time.perf_counter()
        try:
            result = app.state.graph.invoke({"question": body.question, "config": body.config})
        except Exception:
            log.exception("Could not answer a question")
            raise HTTPException(502, "The search or the language model failed. See the server log.")
        tokens_in, tokens_out = result["input_tokens"], result["output_tokens"]
        return Answer(
            answer=result["answer"], found=result["found"],
            citations=result["citations"], retrieved=result["retrieved"],
            usage=Usage(input_tokens=tokens_in, output_tokens=tokens_out, cost_usd=cost_usd(tokens_in, tokens_out)),
            latency_ms=round((time.perf_counter() - start) * 1000))

    @app.get("/page/{doc_id}/{page}.png")
    def page_image(doc_id: str, page: int, quote: str = Query("", max_length=2000)):
        # Compare with the real file names, so a made-up doc_id cannot reach other files
        pdf = next((p for p in config.PDF_DIR.glob("*.pdf") if p.stem == doc_id), None)
        image = draw_page(pdf, page, quote) if pdf else None
        if image is None:
            raise HTTPException(404, "No such page.")
        return Response(image, media_type="image/png")

    app.mount("/pdfs", StaticFiles(directory=config.PDF_DIR), name="pdfs")
    app.mount("/", StaticFiles(directory=config.ROOT / "web", html=True), name="web")
    return app


app = create_app()
