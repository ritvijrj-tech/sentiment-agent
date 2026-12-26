"""
Generates a draft reply email based on a sentiment-analysis result.

Uses the same small open-source seq2seq model already configured as
EXPLAINER_MODEL (google/flan-t5-base by default) - instruction-tuned, so it
follows a "write a reply" prompt reasonably well without any fine-tuning.

This is template-guided generation: we build a structured prompt from the
sentiment label, dominant emotion, and (optionally) detected aspects, so the
output stays grounded in what the agent actually found rather than free-form
hallucination.
"""
from functools import lru_cache
from typing import Dict, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.config import settings


_TONE_BY_SENTIMENT = {
    "positive": "warm and appreciative",
    "negative": "empathetic, apologetic, and solution-focused",
    "neutral": "professional and informative",
    "uncertain": "polite and clarifying",
}


class ReplyGenerator:
    def __init__(self, model_name: str = None, device: int = None):
        self.model_name = model_name or settings.EXPLAINER_MODEL
        device_setting = settings.DEVICE if device is None else device
        self._torch_device = (
            "cuda" if device_setting >= 0 and torch.cuda.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.to(self._torch_device)
        self.model.eval()

    def _run_model(self, prompt: str, max_new_tokens: int = 180) -> str:
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        ).to(self._torch_device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def _build_prompt(
        self,
        original_text: str,
        sentiment_label: str,
        emotion_label: Optional[str],
        aspects: Optional[List[str]],
        sender_name: str,
        recipient_role: str,
    ) -> str:
        tone = _TONE_BY_SENTIMENT.get(sentiment_label, "professional")
        aspect_note = f" The message specifically mentions: {', '.join(aspects)}." if aspects else ""
        emotion_note = f" The customer's tone reads as {emotion_label}." if emotion_label else ""

        return (
            f"Write a short, {tone} email reply from a {recipient_role} to a customer. "
            f"Sign it as {sender_name}. "
            f"The customer's original message was: \"{original_text}\". "
            f"Overall sentiment detected: {sentiment_label}.{emotion_note}{aspect_note} "
            f"Keep it under 120 words, acknowledge their specific point, and end with a clear next step."
        )

    def generate(
        self,
        original_text: str,
        sentiment_label: str,
        emotion_label: Optional[str] = None,
        aspects: Optional[List[str]] = None,
        sender_name: str = "the Support Team",
        recipient_role: str = "customer support representative",
    ) -> Dict:
        prompt = self._build_prompt(
            original_text, sentiment_label, emotion_label, aspects, sender_name, recipient_role
        )
        raw = self._run_model(prompt)
        subject = self._build_subject(sentiment_label)
        return {
            "subject": subject,
            "body": raw,
            "tone": _TONE_BY_SENTIMENT.get(sentiment_label, "professional"),
        }

    @staticmethod
    def _build_subject(sentiment_label: str) -> str:
        return {
            "positive": "Thank you for your feedback!",
            "negative": "We're sorry to hear about your experience",
            "neutral": "Following up on your message",
            "uncertain": "Thanks for reaching out",
        }.get(sentiment_label, "Re: Your recent feedback")


@lru_cache(maxsize=1)
def get_reply_generator() -> ReplyGenerator:
    return ReplyGenerator()