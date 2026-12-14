
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serving.txt .

RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src/serving/ ./src/serving/
COPY models/ ./models/

RUN mkdir -p logs

ENV MODEL_PATH=models/champion/best.pt
ENV MODEL_NAME=TrafficSignDetector
ENV MODEL_ALIAS=champion
ENV MODEL_VERSION=1
ENV LOG_PATH=logs/predictions.jsonl

EXPOSE 8000

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
