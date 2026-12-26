"""
Central configuration for the Sentiment Analysis AI Agent.
All model names point to open-source checkpoints hosted on Hugging Face —
no paid API keys are required to run the core pipeline.
"""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # --- Core sentiment model ---
    # 3-class (negative / neutral / positive), trained on ~124M tweets,
    # robust to informal / social-media style text.
    SENTIMENT_MODEL: str = os.getenv(
        "SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest"
    )

    # --- Secondary emotion model (adds nuance: joy, anger, sadness, etc.) ---
    EMOTION_MODEL: str = os.getenv(
        "EMOTION_MODEL", "j-hartmann/emotion-english-distilroberta-base"
    )

    # --- Zero-shot model, used for aspect / topic classification ---
    ZERO_SHOT_MODEL: str = os.getenv(
        "ZERO_SHOT_MODEL", "facebook/bart-large-mnli"
    )

    # --- Small generative model used to produce a human-readable explanation ---
    EXPLAINER_MODEL: str = os.getenv("EXPLAINER_MODEL", "google/flan-t5-base")

    # Device: -1 = CPU, 0 = first GPU. Auto-detected unless overridden.
    DEVICE: int = int(os.getenv("DEVICE", "-1"))

    # Confidence below this => label is reported as "uncertain"
    CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))

    # Default aspect candidates used for aspect-based sentiment (customizable per-request)
    DEFAULT_ASPECTS = [
        "price", "quality", "customer service", "delivery",
        "usability", "performance", "design",
    ]

    MAX_BATCH_SIZE: int = int(os.getenv("MAX_BATCH_SIZE", "64"))


settings = Settings()
