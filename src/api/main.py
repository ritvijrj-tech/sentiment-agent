"""
FastAPI service exposing the Sentiment Analysis AI Agent.

Run locally:
    uvicorn src.api.main:app --reload --port 8000

Docs: http://localhost:8000/docs
"""
import logging
from fastapi import FastAPI, HTTPException

from src.agent.sentiment_agent import get_agent
from src.api.schemas import (
    AnalyzeRequest, BatchRequest, DocumentRequest, AnalyzeResponse, HealthResponse,
)
from src.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sentiment_agent.api")

app = FastAPI(
    title="Sentiment Analysis AI Agent",
    description="Open-source, Hugging Face-powered sentiment + emotion + aspect analysis agent.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        sentiment_model=settings.SENTIMENT_MODEL,
        emotion_model=settings.EMOTION_MODEL,
    )


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    try:
        agent = get_agent()
        result = agent.analyze(
            text=req.text,
            include_emotion=req.include_emotion,
            include_aspects=req.include_aspects,
            aspects=req.aspects,
        )
        return result
    except Exception as e:
        logger.exception("analyze failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/batch")
def analyze_batch(req: BatchRequest):
    if len(req.texts) > settings.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Batch too large (max {settings.MAX_BATCH_SIZE}, got {len(req.texts)})",
        )
    try:
        agent = get_agent()
        return {"results": agent.analyze_batch(req.texts, include_emotion=req.include_emotion)}
    except Exception as e:
        logger.exception("analyze_batch failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/document")
def analyze_document(req: DocumentRequest):
    try:
        agent = get_agent()
        return agent.analyze_document(req.text)
    except Exception as e:
        logger.exception("analyze_document failed")
        raise HTTPException(status_code=500, detail=str(e))
