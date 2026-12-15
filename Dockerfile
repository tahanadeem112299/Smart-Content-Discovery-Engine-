FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NEXATHON_LIVE_MODEL=0 \
    PORT=8000

WORKDIR /app

# Light image: no PyTorch. MiniLM vectors come from embeddings.npz
# (made once with precompute_embeddings.py). Without that file the
# engine still runs in tag mode.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# Single worker so all requests share one in-memory engine state.
# Most hosts set PORT themselves; 8000 is the local default.
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
