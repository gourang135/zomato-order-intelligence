# Container image for the Zomato Order Intelligence API (Part E task 2).
#   Build:  docker build -t zomato-api .
#   Run:    docker run --rm -p 8000:8000 zomato-api
#   Check:  curl http://localhost:8000/health
# The Chroma store (chroma_store/, gitignored) and the Hugging Face models are not in the image, so
# inside the container /support/ask returns the refusal with refused true. The prediction endpoints
# work fully.

# Slim Debian image with the same Python version as the development environment.
FROM python:3.12.16-slim

# PYTHONDONTWRITEBYTECODE: no .pyc files. PYTHONUNBUFFERED: log lines appear at once.
# PIP_NO_CACHE_DIR: no pip download cache left inside the image.
# PYTHONPATH: "from src import features" resolves from /app, as PYTHONPATH=. does locally.
# HF_HUB_OFFLINE: the container never downloads a model while it runs.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HF_HUB_OFFLINE=1

WORKDIR /app

# 1. Dependencies first. Docker caches this layer and reuses it until requirements.txt changes, so a
#    code change does not reinstall the libraries. requirements.txt names PyTorch's CPU index, so
#    torch installs as the CPU build.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2. Then the code and the files the API reads at start-up (relative paths, read from /app).
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY prompts/ prompts/
COPY models/eta_pipeline.joblib models/cancel_pipeline.joblib models/cancel_threshold.json \
     models/eta_confidence.json models/
COPY data/restaurants.csv data/help_center.json data/

# 3. Run as an unprivileged user. It owns only logs/, where the prediction log is written.
RUN useradd --create-home appuser && mkdir logs && chown appuser logs
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
