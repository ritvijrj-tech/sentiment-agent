FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download model weights at build time so the first request isn't slow.
# Comment out to defer downloads to first request instead.
RUN python -c "\
from src.models.sentiment_model import get_sentiment_model; get_sentiment_model(); \
from src.models.emotion_model import get_emotion_model; get_emotion_model()"

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
