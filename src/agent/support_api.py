"""Read-only manual lookup. Bind to loopback for a local deployment.

Use SUPPORT_REFERENCE_DIR for the trusted, prebuilt reference directory.
Opt in with SUPPORT_ENABLE_LLM=true for local models. A remote model also
requires SUPPORT_ALLOW_EXTERNAL=true, HTTPS and an operator-provided key. No client-provided endpoint or automatic retries.
"""
import logging
import os
import sqlite3
import time
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from support_cache import cache_key, lookup, remember
from support_facts import exact_fact
from support_llm import PRIVATE, RISK, optional_answer, review_answer, rewrite_question
from support_search import catalog, retrieve
from support_sources import router

REPO = Path(__file__).resolve().parents[2]
DIST = REPO / "src" / "support-web" / "dist"
DEFAULT_ROOT = REPO.parent / "reference" / "OmniDocQA"
app = FastAPI(title="OmniDocQA 产品手册", version="1.0", docs_url="/docs", redoc_url=None)


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    mode: Literal["ask", "search"] = "ask"
    product: str = Field(min_length=1, max_length=128)
    release: str | None = Field(default=None, min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=2000)


class Evidence(BaseModel):
    title: str
    page: str
    url: str
    source_url: str = ""
    excerpt: str
    file: str
    issue_id: str | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class Answer(BaseModel):
    answer: str
    status: Literal["answered", "evidence_only", "no_evidence"]
    evidence: list[Evidence]
    mode: Literal["local", "llm", "fact"] = "local"
    pending: Literal["generating", "verifying"] | None = None
    cached: bool = False
    model: str | None = None
    retrieval: dict | None = None
    verification: Literal["verified", "rejected", "not_run"] = "not_run"


def reference_dir() -> Path:
    return Path(os.environ.get("SUPPORT_REFERENCE_DIR") or DEFAULT_ROOT).resolve()


def unavailable() -> HTTPException:
    return HTTPException(503, "手册索引暂不可用，请检查资料目录与索引是否已构建。")


def products_at(root: Path) -> list[dict]:
    try:
        return catalog(root)
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        raise unavailable() from exc


@app.get("/agent/health")
def health():
    return {"status": "ok"}


@app.get("/agent/api/support/products")
def products():
    return {"products": products_at(reference_dir())}


def warmup():
    # Read local files only. Keep the lexical fallback available on small installations.
    if os.getenv("SUPPORT_PREWARM", "true").strip().lower() != "true":
        return
    try:
        if catalog(reference_dir()):
            from support_encoders import encode_query, rerank
            encode_query("manual")
            rerank("manual", ["product manual"])
    except Exception as exc:
        logging.warning("Retrieval prewarm incomplete (%s)", type(exc).__name__)


@app.post("/agent/api/support/ask", response_model=Answer)
def ask(q: Question, accept: Annotated[str, Header()] = ""):
    # Fetch once before sending headers so errors keep their HTTP status.
    steps = _answers(q)
    result = next(steps)
    if q.mode == "ask" and "application/x-ndjson" in accept:
        lines = (item.model_dump_json() + "\n" for item in chain([result], steps))
        return StreamingResponse(lines, media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
    for result in steps:
        pass
    return result


def _answers(q: Question) -> Iterator[Answer]:
    start = time.perf_counter()
    root = reference_dir()
    selected = next((p for p in products_at(root) if p["name"] == q.product), None)
    if selected is None:
        raise HTTPException(404, "未找到该产品，请从产品目录选择。")
    empty = Answer(
        answer="该范围内没有匹配证据。请确认产品型号、版本，或提供原始报错和事件编号。",
        status="no_evidence", evidence=[],
    )
    if q.release is not None and q.release not in selected["releases"]:
        yield empty
        return
    try:
        hits = retrieve(root, q.product, q.release, q.question, expand=q.mode == "ask")
        if not hits and q.mode == "ask":
            phrase = rewrite_question(q.question)
            if phrase:
                hits = retrieve(root, q.product, q.release, phrase)
    except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
        raise unavailable() from exc
    def elapsed(since):
        return round((time.perf_counter() - since) * 1000, 2)

    timing = {"retrieval": elapsed(start)}

    def trace():
        return {**(getattr(hits, "trace", None) or {}), "timing_ms": {**timing, "total": elapsed(start)}}

    if not hits:
        empty.retrieval = trace()
        yield empty
        return
    evidence = [Evidence.model_validate(hit) for hit in hits]
    if q.mode == "search":
        yield Answer(
            answer="仅展示检索到的手册片段，请核对原文和适用版本。",
            status="evidence_only", evidence=evidence, retrieval=trace(),
        )
        return

    key = None
    model = os.environ.get("SUPPORT_LLM_MODEL")
    if not (PRIVATE.search(q.question) or RISK.search(q.question)):
        fact = exact_fact(q.question, hits, q.release)
        if fact:
            yield Answer(answer=fact, status="answered", evidence=evidence, mode="fact", retrieval=trace())
            return
        # Bind citations to current evidence, including its order and full model context.
        key = cache_key("verified", root, q.model_dump(), hits)
        cached = lookup(key)
        if cached:
            yield Answer(answer=cached, status="answered", evidence=evidence, mode="llm",
                         model=model, retrieval=trace(), verification="verified", cached=True)
            return

    yield Answer(answer="", status="evidence_only", evidence=evidence, retrieval=trace(), pending="generating")
    before = time.perf_counter()
    draft = optional_answer(q.product, q.release, q.question, hits)
    timing["generation"] = elapsed(before)
    if draft:
        yield Answer(answer="", status="evidence_only", evidence=evidence, retrieval=trace(), pending="verifying")
        before = time.perf_counter()
        generated = review_answer(q.question, draft, hits)
        timing["verification"] = elapsed(before)
        if generated:
            remember(key, generated)
            yield Answer(answer=generated, status="answered", evidence=evidence, mode="llm",
                         model=model, retrieval=trace(), verification="verified")
            return
    first = evidence[0]
    location = f"第 {first.page} 页" if first.page.isdigit() else first.page
    yield Answer(
        answer=(
            f"请先核对《{first.title}》{location} [1] 的适用条件与原文。"
            "已找到相关片段，暂时无法生成可靠答复。请核对资料或补充型号、软件版本和报错。"
        ),
        status="evidence_only", evidence=evidence, retrieval=trace(),
        verification="rejected" if draft else "not_run",
    )


app.include_router(router)

# Only expose compiled web assets, never the reference directory or source tree.
if (DIST / "index.html").is_file():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="support-web")
