"""Secondary model: fine-grained emotion classification (joy, anger, sadness, fear,
surprise, disgust, neutral). Used by the agent to enrich a plain positive/negative
sentiment call with *why* it reads that way.
"""
from functools import lru_cache
from typing import Dict

from transformers import pipeline

from src.config import settings


class EmotionModel:
    def __init__(self, model_name: str = None, device: int = None):
        self.model_name = model_name or settings.EMOTION_MODEL
        self.device = settings.DEVICE if device is None else device
        self._pipe = pipeline(
            task="text-classification",
            model=self.model_name,
            device=self.device,
            top_k=None,
        )

    def predict(self, text: str) -> Dict:
        raw = self._pipe(text, truncation=True)[0]
        scores = {item["label"].lower(): round(item["score"], 4) for item in raw}
        top_label, top_score = max(scores.items(), key=lambda kv: kv[1])
        return {"label": top_label, "score": top_score, "scores": scores}


@lru_cache(maxsize=1)
def get_emotion_model() -> EmotionModel:
    return EmotionModel()
