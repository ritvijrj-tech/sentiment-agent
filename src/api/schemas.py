from typing import List, Optional, Dict
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to analyze")
    include_emotion: bool = True
    include_aspects: bool = False
    aspects: Optional[List[str]] = Field(
        default=None, description="Custom aspect candidates, e.g. ['battery life', 'shipping']"
    )


class BatchRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)
    include_emotion: bool = False


class DocumentRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Multi-sentence text, e.g. a review")


class AnalyzeResponse(BaseModel):
    text: str
    sentiment: Dict
    emotion: Optional[Dict] = None
    aspects: Optional[List[Dict]] = None
    explanation: str
    meta: Dict


class HealthResponse(BaseModel):
    status: str
    sentiment_model: str
    emotion_model: str
