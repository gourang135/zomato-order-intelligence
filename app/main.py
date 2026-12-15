"""The Zomato Order Intelligence API (Part E, task 1).

Run it from the repository root:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
and open http://localhost:8000/docs for a page that lists every endpoint and lets you try it.

GET  /                     welcome message and the list of endpoints
GET  /health               {"status": "ok"} while the service is up
GET  /info                 model names, versions and feature lists
POST /predict/eta          delivery-time estimate in minutes
POST /predict/cancel-risk  probability of cancellation, and the flag at the saved threshold
POST /support/ask          the support assistant's answer, its sources and every guardrail decision

The models are loaded once, at start-up (lifespan below): the two pipelines by app/serving.py, which
also checks them, and the support assistant's store and models by app/support.py, which marks the
assistant unavailable (every question refused) if any of them is missing.

Every prediction runs the saved pipeline as a whole, so its first step, build_features, builds the
features exactly as in training (see app/serving.py). Request bodies are validated by the Pydantic
models of app/schemas.py: a body that breaks a rule gets status 422 before any model runs.

Every request to a prediction endpoint is timed, counted and written as one JSON line to
logs/predictions.jsonl, never with its body (monitor_predictions below and mlops/monitoring.py).
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app import rag, serving, support
from app.schemas import (CancelRiskRequest, CancelRiskResponse, EtaRequest, EtaResponse, SupportRequest,
                         SupportResponse)
from mlops import monitoring
from src import cancel_models, eta_models

ENDPOINTS = ["GET /", "GET /health", "GET /info", "POST /predict/eta", "POST /predict/cancel-risk",
             "POST /support/ask"]
SUPPORT_CHAIN = ["content policy", "input guard level 1", "retrieval and threshold guard",
                 "answer from the local model", "output guard"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start-up: load and check the models once. Everything before yield runs before the first request."""
    app.state.models = serving.load_models()
    app.state.support = support.load()
    app.state.monitor = monitoring.PredictionMonitor()
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


def models(request: Request) -> serving.Models:
    return request.app.state.models


@app.middleware("http")
async def monitor_predictions(request: Request, call_next):
    """Time every request to a prediction endpoint, count it and write its log line.

    The endpoint leaves its prediction and confidence in request.state.outcome. An invalid body (422)
    never reaches the endpoint and an exception leaves none, so both are recorded without one. The
    request body is never read here.
    """
    if request.method != "POST" or not request.url.path.startswith("/predict/"):
        return await call_next(request)
    start = time.perf_counter()
    status = 500  # what the client gets if the endpoint raises
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        served = {"/predict/eta": models(request).eta,
                  "/predict/cancel-risk": models(request).cancel}.get(request.url.path)
        if served:
            prediction, confidence = getattr(request.state, "outcome", (None, None))
            request.app.state.monitor.record(request.url.path, served.version, status,
                                             1000 * (time.perf_counter() - start), prediction, confidence)


def describe(served: serving.ServedModel) -> dict:
    """What /info says about one model."""
    return {"name": served.name, "version": served.version, "file": served.file, "target": served.target,
            "first_step": served.pipeline.steps[0][1].func.__name__,
            "restaurant_counts_from_training": served.restaurant_counts(),
            "input_fields": served.input_columns, "features": served.feature_lists(),
            "encoded_columns": served.encoded_columns()}


@app.get("/")
def welcome() -> dict:
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs to try every endpoint.",
            "endpoints": ENDPOINTS}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info(request: Request) -> dict:
    m = models(request)
    return {"service": app.title, "api_version": app.version,
            "models": {"eta": describe(m.eta),
                       "cancel_risk": {**describe(m.cancel), "threshold": m.threshold,
                                       "threshold_rule": m.threshold_rule}},
            "support_assistant": {"available": request.app.state.support.available,
                                  "unavailable_because": request.app.state.support.reason,
                                  **support.models(), "chain": SUPPORT_CHAIN,
                                  "input_guard_level2": support.LEVEL2, "similarity_threshold": rag.THRESHOLD,
                                  "context_policies": rag.CONTEXT_K}}


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(order: EtaRequest, request: Request) -> EtaResponse:
    m = models(request)
    eta = float(m.eta.pipeline.predict(eta_models.model_input(order.to_frame()))[0])
    request.state.outcome = (eta, m.eta_confidence(order.distance_km))
    return EtaResponse(eta_minutes=eta, model_version=m.eta.version)


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(order: CancelRiskRequest, request: Request) -> CancelRiskResponse:
    m = models(request)
    probability = float(m.cancel.pipeline.predict_proba(cancel_models.model_input(order.to_frame()))[0, 1])
    flag = probability >= m.threshold
    request.state.outcome = (int(flag), m.flag_confidence(probability))
    return CancelRiskResponse(cancel_probability=probability, flag=flag,
                              threshold=m.threshold, model_version=m.cancel.version)


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(body: SupportRequest, request: Request) -> SupportResponse:
    return SupportResponse(**support.ask(body.question, request.app.state.support))
