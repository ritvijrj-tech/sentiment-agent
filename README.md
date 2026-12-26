# Sentiment Analysis AI Agent

An end-to-end, fully open-source sentiment analysis agent built on Hugging Face
`transformers` models — no paid API keys required anywhere in the core pipeline.

## What it does

Given a piece of text, the agent:
1. **Classifies sentiment** (positive / negative / neutral / uncertain) using a
   RoBERTa model fine-tuned on ~124M tweets (`cardiffnlp/twitter-roberta-base-sentiment-latest`).
2. **Detects the dominant emotion** (joy, anger, sadness, fear, surprise, disgust)
   using `j-hartmann/emotion-english-distilroberta-base`, to explain *why* the
   text reads the way it does.
3. Optionally runs **aspect-based sentiment** via zero-shot classification
   (`facebook/bart-large-mnli`) — e.g. splitting a product review into
   "price", "delivery", "customer service" relevance.
4. Produces a **human-readable explanation** and structured JSON output.
5. Can break a **multi-sentence document** (review, support ticket, survey
   response) into a sentence-by-sentence breakdown plus an overall rollup.
6. Optionally **drafts a reply email** (subject + body, tone matched to the
   detected sentiment) that the user can review, edit, and send — using
   `google/flan-t5-base`, grounded in the detected sentiment, emotion, and
   aspects so it doesn't hallucinate unrelated content.

It ships in two agent flavors:
- `src/agent/sentiment_agent.py` — a fast, deterministic orchestrator (no LLM
  needed to decide which tool to call). This is what the API/CLI use by default.
- `src/agent/langchain_agent.py` — an optional true ReAct-style LangChain agent
  that uses an open-source LLM (`google/flan-t5-base`) to reason about which
  tool to call, for demonstrating/extending free-form agentic tool use.

## Architecture

```mermaid
flowchart LR
    subgraph Client
        CLI[CLI]
        UI[Streamlit UI]
        API_CLIENT[API Client]
    end

    CLI --> AGENT
    UI --> AGENT
    API_CLIENT --> FASTAPI[FastAPI Service]
    FASTAPI --> AGENT[SentimentAgent Orchestrator]

    AGENT --> SENT[Sentiment Model<br/>RoBERTa-Twitter]
    AGENT --> EMO[Emotion Model<br/>DistilRoBERTa]
    AGENT --> ASP[Aspect Model<br/>BART-MNLI Zero-Shot]
    AGENT --> EXP[Explanation Generator]
    AGENT --> REPLY[Reply Draft Generator<br/>Flan-T5]

    SENT -.->|HF Hub| HF[(Hugging Face<br/>Model Hub)]
    EMO -.->|HF Hub| HF
    ASP -.->|HF Hub| HF
    REPLY -.->|HF Hub| HF
```

## Project layout

```
sentiment_agent/
├── src/
│   ├── config.py                 # model names, thresholds, env overrides
│   ├── models/
│   │   ├── sentiment_model.py    # core sentiment pipeline (singleton)
│   │   ├── emotion_model.py      # emotion classifier
│   │   ├── aspect_model.py       # zero-shot aspect classifier
│   │   └── reply_generator.py    # draft reply email generator
│   ├── agent/
│   │   ├── sentiment_agent.py    # deterministic orchestrator (default)
│   │   └── langchain_agent.py    # optional LLM-driven ReAct agent
│   ├── api/
│   │   ├── main.py               # FastAPI endpoints
│   │   └── schemas.py            # request/response models
│   └── cli.py                    # command-line interface
├── streamlit_app.py               # visual demo UI
├── tests/
│   ├── test_agent.py
│   └── test_api.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # optional, defaults work out of the box
```

First run downloads model weights (~500MB-1.5GB total) from the Hugging Face
Hub and caches them under `~/.cache/huggingface`. No API key needed.

## Usage

### CLI
```bash
python -m src.cli "I absolutely loved the new update!"
python -m src.cli --doc "Shipping was slow. But the product itself is great."
python -m src.cli --file reviews.txt --batch
```

### API
```bash
uvicorn src.api.main:app --reload --port 8000
# Interactive docs: http://localhost:8000/docs
```
```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "The app crashes constantly, very frustrating.", "include_aspects": true, "include_reply": true, "sender_name": "Priya from Support"}'
```

To re-draft a reply without re-running classification (e.g. after a human
edits the detected emotion/aspects):
```bash
curl -X POST http://localhost:8000/reply \
  -H "Content-Type: application/json" \
  -d '{"text": "The app crashes constantly.", "sentiment_label": "negative", "emotion_label": "anger"}'
```

### Streamlit demo
```bash
streamlit run streamlit_app.py
```

### Docker (API + UI together)
```bash
docker compose up --build
# API:  http://localhost:8000/docs
# UI:   http://localhost:8501
```

### Tests
```bash
pytest tests/ -v
```

## Sample response

```json
{
  "text": "The checkout flow was fast but customer support never replied to my email.",
  "sentiment": {
    "label": "negative",
    "raw_label": "negative",
    "score": 0.71,
    "scores": {"positive": 0.08, "neutral": 0.21, "negative": 0.71}
  },
  "emotion": {"label": "anger", "score": 0.52, "scores": {"...": "..."}},
  "aspects": [
    {"aspect": "customer service", "relevance": 0.91},
    {"aspect": "performance", "relevance": 0.44}
  ],
  "explanation": "Classified as 'negative' with moderate confidence (71%). Dominant emotion detected: anger (52%).",
  "reply_draft": {
    "subject": "We're sorry to hear about your experience",
    "body": "Hi, thank you for letting us know. I'm sorry the checkout flow worked well but our support team missed your email — that's on us. I've flagged this for a follow-up today and you'll hear back within 24 hours. Best, the Support Team",
    "tone": "empathetic, apologetic, and solution-focused"
  },
  "meta": {"steps_run": ["sentiment", "emotion", "aspect", "reply_draft"], "latency_ms": 184.2}
}
```

## Design notes / extension points

- **Swap models freely** via `.env` or `src/config.py` — e.g. a multilingual
  model (`cardiffnlp/twitter-xlm-roberta-base-sentiment`) for non-English text.
- **Confidence thresholding**: low-confidence predictions are labeled
  `"uncertain"` rather than forced into a class — tune `CONFIDENCE_THRESHOLD`.
- **Scaling**: `/analyze/batch` uses pipeline batching; for high throughput,
  front the API with a queue (Celery/RQ) and run inference workers with GPU.
- **True agentic mode**: `langchain_agent.py` shows how to let an LLM pick
  tools dynamically instead of the fixed pipeline — useful if you expand the
  tool set (e.g. add a summarizer, a translator, a sarcasm detector) and want
  the agent to decide what's relevant per request.
- **Feedback loop**: log `(text, predicted_label, user_correction)` tuples and
  periodically fine-tune the sentiment model with `Trainer` from `transformers`
  for domain adaptation (e.g. your own product review style).
- **Observability**: `meta.latency_ms` and `meta.steps_run` are returned on
  every call — wire these into Prometheus/Grafana for production monitoring.

## License note

All models used are open-source and hosted on the Hugging Face Hub. Check each
model card's license before commercial use (`cardiffnlp/*`: MIT-ish custom,
`facebook/bart-large-mnli`: MIT, `google/flan-t5-base`: Apache 2.0,
`j-hartmann/emotion-english-distilroberta-base`: Apache 2.0, as of this writing —
always re-verify on the model's Hugging Face page).
