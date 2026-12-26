"""
Optional: a genuine LLM-driven tool-calling agent built with LangChain, for
cases where you want free-form reasoning ("the user wants X, so call tool Y")
rather than the deterministic pipeline in sentiment_agent.py.

Uses a local, open-source instruction-tuned model (google/flan-t5-base by
default) as the reasoning LLM via HuggingFacePipeline, so it stays fully
open-source / no API key required. Swap `llm` for a hosted HF Inference
Endpoint or any other LangChain-compatible chat model if you need stronger
reasoning.

This module is intentionally optional — the FastAPI/CLI entry points default
to the deterministic SentimentAgent, which is faster and cheaper for a task
this well-defined. Use this when you want to demonstrate/extend true agentic
tool selection.
"""
from langchain.agents import AgentType, initialize_agent, Tool
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline as hf_pipeline

from src.config import settings
from src.models.sentiment_model import get_sentiment_model
from src.models.emotion_model import get_emotion_model
from src.models.aspect_model import get_aspect_model


def _build_tools() -> list:
    sentiment_model = get_sentiment_model()
    emotion_model = get_emotion_model()
    aspect_model = get_aspect_model()

    return [
        Tool(
            name="sentiment_classifier",
            func=lambda text: str(sentiment_model.predict(text)),
            description="Classifies text as positive, negative, neutral, or "
                        "uncertain. Input: raw text. Use this first for any "
                        "sentiment question.",
        ),
        Tool(
            name="emotion_classifier",
            func=lambda text: str(emotion_model.predict(text)),
            description="Detects the dominant emotion (joy, anger, sadness, "
                        "fear, surprise, disgust, neutral) in a piece of text. "
                        "Use this when the user asks *why* something feels "
                        "positive/negative, not just the polarity.",
        ),
        Tool(
            name="aspect_classifier",
            func=lambda text: str(aspect_model.classify(text)),
            description="Finds which topics/aspects (price, quality, delivery, "
                        "etc.) a review or feedback text is about. Use this for "
                        "multi-topic reviews or feedback forms.",
        ),
    ]


def build_langchain_agent():
    gen_pipe = hf_pipeline(
        "text2text-generation",
        model=settings.EXPLAINER_MODEL,
        device=settings.DEVICE,
        max_new_tokens=256,
    )
    llm = HuggingFacePipeline(pipeline=gen_pipe)
    tools = _build_tools()
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
    )
    return agent


if __name__ == "__main__":
    agent = build_langchain_agent()
    print(agent.run(
        "The checkout flow was fast but customer support never replied to my email."
    ))
