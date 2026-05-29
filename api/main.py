"""
api/main.py
-----------
FastAPI server for the Diamond RAG agent.

Start:
    pip install fastapi uvicorn[standard]
    uvicorn api.main:app --reload --port 8000

Endpoints:
    POST /query            — ask the agent a question
    GET  /health           — liveness / readiness check
    GET  /index/stats      — Pinecone index statistics
    POST /index/refresh    — re-build KB and re-upsert all vectors
"""

import os
import sys
import subprocess
import threading
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# ── Path setup ─────────────────────────────────────────────────────────────────
# api/ sits inside the project root; add root to sys.path so we can import
# query_agent, prepare_kb, and embed_and_upsert from the parent directory.
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from query_agent import DiamondAgentWithTexts          # noqa: E402
from api.models import (                               # noqa: E402
    QueryRequest, QueryResponse, SourceDocument,
    IndexStats, RefreshResponse, HealthResponse,
)

# ── CORS origins ───────────────────────────────────────────────────────────────
# Comma-separated list in CORS_ORIGINS env var, or defaults to Next.js dev port.
_raw_origins = os.environ.get("CORS_ORIGINS", "http://localhost:3000")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

# ── Shared state ───────────────────────────────────────────────────────────────
_refresh_lock   = threading.Lock()
_refresh_status = {"status": "idle", "message": "No refresh has run yet.", "docs_indexed": None}

# ── Agent singleton ────────────────────────────────────────────────────────────
agent: DiamondAgentWithTexts | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    print("Loading Diamond RAG agent...")
    agent = DiamondAgentWithTexts()
    print("Agent ready.")
    yield
    # nothing to tear down


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Diamond RAG API",
    description="Agentic retrieval-augmented generation over diamond inventory and industry knowledge.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── POST /query ────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialised.")

    # Run the two-stage pipeline
    extracted       = agent.extract_filters(req.question) if req.use_filters else {}
    pinecone_filter = agent.build_pinecone_filter(extracted)
    matches         = agent.retrieve(req.question, pinecone_filter)
    answer          = agent.answer(req.question, matches)

    # Build source list from match objects
    sources: list[SourceDocument] = []
    for m in matches:
        md       = m.metadata or {}
        doc_type = md.get("doc_type", "unknown")

        sources.append(SourceDocument(
            id          = m.id,
            score       = round(m.score, 4),
            doc_type    = doc_type,
            supplier    = md.get("supplier"),
            stone_id    = md.get("stone_id"),
            shape       = md.get("shape"),
            carat       = md.get("carat"),
            color       = md.get("color"),
            clarity     = md.get("clarity"),
            cut         = md.get("cut"),
            price_per_carat = md.get("price_per_carat"),
            price       = md.get("price"),
            topic       = md.get("topic"),
            section     = md.get("section"),
        ))

    return QueryResponse(
        answer          = answer,
        sources         = sources,
        filters_applied = pinecone_filter,
    )


# ── GET /health ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    pinecone_status = "error"
    index_name      = os.environ.get("PINECONE_INDEX", "diamond-kb")

    try:
        from pinecone import Pinecone
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        pc.Index(index_name).describe_index_stats()
        pinecone_status = "connected"
    except Exception:
        pass

    model_status = "loaded" if agent is not None else "error"
    overall      = "ok" if pinecone_status == "connected" and model_status == "loaded" else "degraded"

    return HealthResponse(
        status     = overall,
        pinecone   = pinecone_status,
        model      = model_status,
        index_name = index_name,
    )


# ── GET /index/stats ───────────────────────────────────────────────────────────

@app.get("/index/stats", response_model=IndexStats)
def index_stats():
    index_name = os.environ.get("PINECONE_INDEX", "diamond-kb")
    try:
        from pinecone import Pinecone
        pc    = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        stats = pc.Index(index_name).describe_index_stats()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Pinecone error: {e}")

    # Count doc types from local JSONL (fast, avoids full Pinecone scan)
    import json
    kb_path        = ROOT / "kb_documents.jsonl"
    diamond_count  = 0
    domain_count   = 0
    if kb_path.exists():
        with open(kb_path, encoding="utf-8") as fh:
            for line in fh:
                doc = json.loads(line)
                if doc["metadata"].get("doc_type") == "diamond_record":
                    diamond_count += 1
                else:
                    domain_count += 1

    return IndexStats(
        index_name      = index_name,
        total_vectors   = stats["total_vector_count"],
        dimension       = stats["dimension"],
        diamond_records = diamond_count,
        domain_chunks   = domain_count,
    )


# ── POST /index/refresh ────────────────────────────────────────────────────────

def _run_refresh():
    """Runs in a background thread: prepare_kb → embed_and_upsert."""
    global agent
    import json

    _refresh_status.update({"status": "running", "message": "Building knowledge base..."})

    try:
        # Step 1 — rebuild kb_documents.jsonl
        result = subprocess.run(
            [sys.executable, str(ROOT / "prepare_kb.py")],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        if result.returncode != 0:
            raise RuntimeError(f"prepare_kb.py failed:\n{result.stderr}")

        _refresh_status["message"] = "Embedding and upserting vectors..."

        # Step 2 — re-embed and upsert
        result = subprocess.run(
            [sys.executable, str(ROOT / "embed_and_upsert.py")],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        if result.returncode != 0:
            raise RuntimeError(f"embed_and_upsert.py failed:\n{result.stderr}")

        # Step 3 — count docs
        kb_path = ROOT / "kb_documents.jsonl"
        doc_count = sum(1 for _ in open(kb_path, encoding="utf-8"))

        # Step 4 — reload agent so it picks up new document texts
        agent = DiamondAgentWithTexts()

        _refresh_status.update({
            "status":       "done",
            "message":      "Refresh complete.",
            "docs_indexed": doc_count,
        })

    except Exception as e:
        _refresh_status.update({
            "status":  "error",
            "message": str(e),
        })


@app.post("/index/refresh", response_model=RefreshResponse)
def index_refresh():
    if not _refresh_lock.acquire(blocking=False):
        return RefreshResponse(
            status  = "running",
            message = "A refresh is already in progress.",
        )

    def run_and_release():
        try:
            _run_refresh()
        finally:
            _refresh_lock.release()

    thread = threading.Thread(target=run_and_release, daemon=True)
    thread.start()

    return RefreshResponse(
        status  = "started",
        message = "Refresh started in background. Poll GET /index/stats to see updated vector count.",
    )


@app.get("/index/refresh/status", response_model=RefreshResponse)
def refresh_status():
    return RefreshResponse(**_refresh_status)