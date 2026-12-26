"""
SentimentAgent - the orchestration layer.

This is a *deterministic* planning agent: given an input, it decides which
tools to invoke (sentiment, emotion, aspect extraction) based on the request
type and text characteristics, then merges their outputs into one structured,
explainable result. This avoids depending on a heavyweight LLM just to decide
"call tool A then B" - the plan itself is cheap and transparent.

A true LLM-driven ReAct-style agent (LangChain AgentExecutor) is provided in
`langchain_agent.py` for cases where you *do* want free-form tool selection
driven by a local or hosted LLM.
"""
import re
import time
from typing import Dict, List, Optional

from src.models.sentiment_model import get_sentiment_model
from src.models.emotion_model import get_emotion_model
from src.models.aspect_model import get_aspect_model
from src.models.reply_generator import get_reply_generator


def _split_sentences(text: str) -> List[str]:
    # Lightweight sentence splitter (no extra NLTK download required)
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


class SentimentAgent:
    def __init__(self):
        # Models are lazy singletons - first call downloads weights, later
        # calls reuse the cached, already-loaded pipeline.
        self._sentiment = None
        self._emotion = None
        self._aspect = None
        self._reply_generator = None

    # --- lazy accessors so a bare health check doesn't force all 3 models to load ---
    @property
    def sentiment(self):
        if self._sentiment is None:
            self._sentiment = get_sentiment_model()
        return self._sentiment

    @property
    def emotion(self):
        if self._emotion is None:
            self._emotion = get_emotion_model()
        return self._emotion

    @property
    def aspect(self):
        if self._aspect is None:
            self._aspect = get_aspect_model()
        return self._aspect

    @property
    def reply_generator(self):
        if self._reply_generator is None:
            self._reply_generator = get_reply_generator()
        return self._reply_generator

    def analyze(
        self,
        text: str,
        include_emotion: bool = True,
        include_aspects: bool = False,
        aspects: Optional[List[str]] = None,
        include_reply: bool = False,
        sender_name: str = "the Support Team",
        recipient_role: str = "customer support representative",
    ) -> Dict:
        t0 = time.time()
        steps_run = ["sentiment"]

        sentiment_result = self.sentiment.predict(text)

        emotion_result = None
        if include_emotion:
            steps_run.append("emotion")
            emotion_result = self.emotion.predict(text)

        aspect_results = None
        if include_aspects:
            steps_run.append("aspect")
            aspect_results = self.aspect.classify(text, candidate_aspects=aspects)

        explanation = self._explain(sentiment_result, emotion_result)

        reply_draft = None
        if include_reply:
            steps_run.append("reply_draft")
            reply_draft = self.draft_reply(
                original_text=text,
                sentiment_result=sentiment_result,
                emotion_result=emotion_result,
                aspect_results=aspect_results,
                sender_name=sender_name,
                recipient_role=recipient_role,
            )

        return {
            "text": text,
            "sentiment": sentiment_result,
            "emotion": emotion_result,
            "aspects": aspect_results,
            "explanation": explanation,
            "reply_draft": reply_draft,
            "meta": {
                "steps_run": steps_run,
                "latency_ms": round((time.time() - t0) * 1000, 1),
            },
        }

    def draft_reply(
        self,
        original_text: str,
        sentiment_result: Dict,
        emotion_result: Optional[Dict] = None,
        aspect_results: Optional[List[Dict]] = None,
        sender_name: str = "the Support Team",
        recipient_role: str = "customer support representative",
    ) -> Dict:
        """Generate a draft reply email grounded in an already-computed
        sentiment (and optionally emotion/aspect) result. Exposed separately
        so a client can re-draft a reply without re-running classification."""
        aspect_names = [a["aspect"] for a in aspect_results] if aspect_results else None
        return self.reply_generator.generate(
            original_text=original_text,
            sentiment_label=sentiment_result["label"],
            emotion_label=emotion_result["label"] if emotion_result else None,
            aspects=aspect_names,
            sender_name=sender_name,
            recipient_role=recipient_role,
        )

    def analyze_batch(self, texts: List[str], include_emotion: bool = False) -> List[Dict]:
        sentiments = self.sentiment.predict_batch(texts)
        results = []
        for text, sentiment_result in zip(texts, sentiments):
            emotion_result = self.emotion.predict(text) if include_emotion else None
            results.append({
                "text": text,
                "sentiment": sentiment_result,
                "emotion": emotion_result,
                "explanation": self._explain(sentiment_result, emotion_result),
            })
        return results

    def analyze_document(self, text: str) -> Dict:
        """Sentence-level breakdown + an overall rollup - useful for reviews,
        feedback forms, or multi-sentence support tickets."""
        sentences = _split_sentences(text)
        per_sentence = self.analyze_batch(sentences, include_emotion=False)

        counts = {"positive": 0, "neutral": 0, "negative": 0, "uncertain": 0}
        for s in per_sentence:
            label = s["sentiment"]["label"]
            counts[label] = counts.get(label, 0) + 1

        overall = self.sentiment.predict(text)
        return {
            "overall": overall,
            "sentence_breakdown": per_sentence,
            "label_counts": counts,
        }

    @staticmethod
    def _explain(sentiment_result: Dict, emotion_result: Optional[Dict]) -> str:
        """Template-based, fast, zero-cost explanation (no extra model call).
        Swap this for src/models/explainer.py's generative version if you want
        free-text explanations from a small seq2seq model instead.
        """
        label = sentiment_result["label"]
        score = sentiment_result["score"]
        conf_word = "high" if score >= 0.85 else "moderate" if score >= settings_threshold() else "low"
        base = f"Classified as '{label}' with {conf_word} confidence ({score:.0%})."
        if emotion_result:
            base += f" Dominant emotion detected: {emotion_result['label']} ({emotion_result['score']:.0%})."
        return base


def settings_threshold():
    from src.config import settings
    return settings.CONFIDENCE_THRESHOLD


_agent_singleton: Optional[SentimentAgent] = None


def get_agent() -> SentimentAgent:
    global _agent_singleton
    if _agent_singleton is None:
        _agent_singleton = SentimentAgent()
    return _agent_singleton