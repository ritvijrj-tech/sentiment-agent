"""
These tests download real Hugging Face model weights on first run, so the
first invocation will be slow (~1-2 min) and needs internet access.
"""
import pytest
from src.agent.sentiment_agent import get_agent


@pytest.fixture(scope="module")
def agent():
    return get_agent()


def test_positive_sentiment(agent):
    result = agent.analyze("I absolutely love this product, it works perfectly!", include_emotion=False)
    assert result["sentiment"]["label"] == "positive"


def test_negative_sentiment(agent):
    result = agent.analyze("This is the worst experience I've ever had, totally broken.", include_emotion=False)
    assert result["sentiment"]["label"] == "negative"


def test_batch_analysis(agent):
    texts = ["Great service!", "Terrible, never again.", "It was okay, nothing special."]
    results = agent.analyze_batch(texts)
    assert len(results) == 3
    assert all("label" in r["sentiment"] for r in results)


def test_document_breakdown(agent):
    doc = "The delivery was fast. However, the product arrived damaged. Support fixed it quickly though."
    result = agent.analyze_document(doc)
    assert "sentence_breakdown" in result
    assert len(result["sentence_breakdown"]) == 3


def test_explanation_present(agent):
    result = agent.analyze("Meh, it's fine I guess.")
    assert isinstance(result["explanation"], str)
    assert len(result["explanation"]) > 0
