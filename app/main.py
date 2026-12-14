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
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app import rag, serving, support
from app.schemas import (CancelRiskRequest, CancelRiskResponse, EtaRequest, EtaResponse, SupportRequest,
                         SupportResponse)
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
    yield


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


def models(request: Request) -> serving.Models:
    return request.app.state.models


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
    served = models(request).eta
    eta = served.pipeline.predict(eta_models.model_input(order.to_frame()))[0]
    return EtaResponse(eta_minutes=float(eta), model_version=served.version)


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(order: CancelRiskRequest, request: Request) -> CancelRiskResponse:
    m = models(request)
    probability = float(m.cancel.pipeline.predict_proba(cancel_models.model_input(order.to_frame()))[0, 1])
    return CancelRiskResponse(cancel_probability=probability, flag=probability >= m.threshold,
                              threshold=m.threshold, model_version=m.cancel.version)


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(body: SupportRequest, request: Request) -> SupportResponse:
    return SupportResponse(**support.ask(body.question, request.app.state.support))
