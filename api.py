"""
api.py
======
FastAPI REST API — for when you want to call the pipeline programmatically
or connect a custom frontend.

Run:  uvicorn api:app --reload --port 8000
Docs: http://localhost:8000/docs
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="Public Service AI — API",
    description="LLM-powered government scheme finder & grievance router",
    version="1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class SchemeResult(BaseModel):
    name       : str
    sector     : str
    level      : str
    ministry   : str
    description: str
    tags       : str
    url        : str
    score      : float

class QueryResponse(BaseModel):
    response     : str
    intent       : str
    intent_conf  : float
    profile      : dict
    top_schemes  : list[SchemeResult]
    elapsed_ms   : float


# ─────────────────────────────────────────────────────────
# PIPELINE SINGLETON
# ─────────────────────────────────────────────────────────
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from src.pipeline import PublicServicePipeline
        _pipeline = PublicServicePipeline.get()
    return _pipeline


# ─────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    get_pipeline()


@app.get("/")
def root():
    return {"status": "ok", "message": "Public Service AI API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}

from fastapi import UploadFile, File
import tempfile
import os
from src.voice_input import transcribe

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...), language: str = None):
    """Accept uploaded audio file, return transcribed text."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(await file.read())
    tmp.close()
    
    try:
        result = transcribe(tmp.name, language=language)
        return {"text": result["text"], "language": result["language"]}
    finally:
        os.unlink(tmp.name)
        
@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")

    pipe = get_pipeline()
    t0   = time.time()

    try:
        result = pipe.run(req.query)
    except Exception as e:
        raise HTTPException(500, str(e))

    elapsed = (time.time() - t0) * 1000

    schemes = []
    for s in result.top_schemes:
        schemes.append(SchemeResult(
            name        = s.get("name", ""),
            sector      = s.get("sector", ""),
            level       = s.get("level", ""),
            ministry    = s.get("ministry", ""),
            description = s.get("description", ""),
            tags        = s.get("tags", ""),
            url         = s.get("url", ""),
            score       = round(s.get("final_score", 0), 4),
        ))

    return QueryResponse(
        response    = result.response,
        intent      = result.intent,
        intent_conf = round(result.intent_conf, 4),
        profile     = result.profile,
        top_schemes = schemes,
        elapsed_ms  = round(elapsed, 1),
    )


@app.get("/schemes/search")
def search_schemes(q: str, top_k: int = 10):
    """Direct semantic search without LLM generation."""
    pipe = get_pipeline()
    results = pipe.retriever.search(q, top_k=top_k)
    return {"results": results, "count": len(results)}

