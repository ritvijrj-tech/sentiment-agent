"""
Thin, cached wrapper around a Hugging Face sentiment-analysis pipeline.
Loaded once per process (singleton) so repeated calls don't reload weights.
"""
from functools import lru_cache
from typing import List, Dict

from transformers import pipeline

from src.config import settings


class SentimentModel:
    def __init__(self, model_name: str = None, device: int = None):
        self.model_name = model_name or settings.SENTIMENT_MODEL
        self.device = settings.DEVICE if device is None else device
        self._pipe = pipeline(
            task="sentiment-analysis",
            model=self.model_name,
            device=self.device,
            top_k=None,  # return all class scores, we pick the max ourselves
        )

    def predict(self, text: str) -> Dict:
        """Return {label, score, scores: {label: score, ...}}"""
        raw = self._pipe(text, truncation=True)[0]
        # raw is a list of {label, score} for every class
        scores = {item["label"].lower(): round(item["score"], 4) for item in raw}
        best_label, best_score = max(scores.items(), key=lambda kv: kv[1])
        label = best_label
        if best_score < settings.CONFIDENCE_THRESHOLD:
            label = "uncertain"
        return {
            "label": label,
            "raw_label": best_label,
            "score": best_score,
            "scores": scores,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        raw_batch = self._pipe(texts, truncation=True, batch_size=16)
        results = []
        for raw in raw_batch:
            scores = {item["label"].lower(): round(item["score"], 4) for item in raw}
            best_label, best_score = max(scores.items(), key=lambda kv: kv[1])
            label = best_label if best_score >= settings.CONFIDENCE_THRESHOLD else "uncertain"
            results.append({
                "label": label,
                "raw_label": best_label,
                "score": best_score,
                "scores": scores,
            })
        return results


@lru_cache(maxsize=1)
def get_sentiment_model() -> SentimentModel:
    """Process-wide singleton so the model is only loaded once."""
    return SentimentModel()
