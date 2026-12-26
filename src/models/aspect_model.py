"""
Aspect-Based Sentiment support using a zero-shot NLI classifier (BART-MNLI).
Given free-text and a list of candidate aspects (e.g. "price", "delivery"),
scores how relevant each aspect is to the text. Combined with sentence-level
sentiment, the agent can report sentiment *per aspect* for review-style text.
"""
from functools import lru_cache
from typing import Dict, List

from transformers import pipeline

from src.config import settings


class AspectModel:
    def __init__(self, model_name: str = None, device: int = None):
        self.model_name = model_name or settings.ZERO_SHOT_MODEL
        self.device = settings.DEVICE if device is None else device
        self._pipe = pipeline(
            task="zero-shot-classification",
            model=self.model_name,
            device=self.device,
        )

    def classify(self, text: str, candidate_aspects: List[str] = None, top_k: int = 3) -> List[Dict]:
        aspects = candidate_aspects or settings.DEFAULT_ASPECTS
        result = self._pipe(text, candidate_labels=aspects, multi_label=True)
        pairs = sorted(
            zip(result["labels"], result["scores"]), key=lambda x: x[1], reverse=True
        )
        return [{"aspect": label, "relevance": round(score, 4)} for label, score in pairs[:top_k]]


@lru_cache(maxsize=1)
def get_aspect_model() -> AspectModel:
    return AspectModel()
