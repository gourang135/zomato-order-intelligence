"""Loading the saved models for the API (Part E, task 1): once, at start-up, with checks.

load_models() reads the two pipelines, the cancellation threshold and the ETA confidence shares from
models/. Before the API accepts a single request, it checks for each pipeline that:
1. its first step is build_features, the function used in training, carrying the training-set
   restaurant counts. The API calls the whole pipeline, so the features are built by the same code
   with the same counts as offline: no training-serving skew;
2. the request model asks for exactly the columns the pipeline was trained on (stored by the first
   step as feature_names_in_), and Part B's model_input() selects exactly those columns;
3. the cities, weathers and payment modes a request may carry (app/schemas.py) are exactly the
   categories the pipeline's encoder learned.
It also checks that the confidence shares (decision D21) were measured for the ETA model it loaded.
If any check fails, load_models() raises and the API does not start.

A model's version is the file name plus the first 12 hex digits of the SHA-256 hash of the file. The
same file always gives the same version, and any change to it (a retrained model) gives a new one.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.schemas import CancelRiskRequest, EtaRequest
from src import cancel_models, eta_models, features

ROOT = Path(__file__).resolve().parents[1]
ETA_FILE = "models/eta_pipeline.joblib"
CANCEL_FILE = "models/cancel_pipeline.joblib"
THRESHOLD_FILE = "models/cancel_threshold.json"
ETA_CONFIDENCE_FILE = "models/eta_confidence.json"  # written by scripts/partE_confidence.py

# The request fields restricted to a fixed list of values (Literal in app/schemas.py); each list must
# equal the categories the encoder learned for that column.
REQUEST_CATEGORY_FIELDS = ["city", "weather", "payment_mode"]


@dataclass(frozen=True)
class ServedModel:
    file: str  # relative to the repository root
    version: str
    pipeline: Pipeline
    target: str

    @property
    def name(self) -> str:
        """The estimator at the end of the pipeline, for example LinearRegression."""
        return type(self.pipeline.named_steps["model"]).__name__

    @property
    def input_columns(self) -> list[str]:
        """The raw columns the pipeline was trained on, as its first step stored them."""
        return list(self.pipeline.steps[0][1].feature_names_in_)

    def feature_lists(self) -> dict[str, list[str]]:
        """The columns each part of the column transformer uses (the dropped remainder left out)."""
        transformer = self.pipeline.named_steps["preprocess"]
        return {name: list(columns) for name, _, columns in transformer.transformers_ if name != "remainder"}

    def encoded_columns(self) -> int:
        """How many columns reach the model after scaling and one-hot encoding."""
        return len(self.pipeline.named_steps["preprocess"].get_feature_names_out())

    def restaurant_counts(self) -> int:
        """How many training-set restaurant counts the first step carries."""
        return len(self.pipeline.steps[0][1].kw_args["freq_counts"])


@dataclass(frozen=True)
class Models:
    eta: ServedModel
    cancel: ServedModel
    threshold: float
    threshold_rule: str
    eta_confidence_by_band: dict[str, float]

    def eta_confidence(self, distance_km: float) -> float:
        """How likely an ETA is to be at most 10 minutes off: the share of training orders in the
        same distance band whose ETA was (decision D21)."""
        band = pd.cut([distance_km], bins=features.DISTANCE_BAND_EDGES,
                      labels=features.DISTANCE_BAND_LABELS, right=False)[0]
        return self.eta_confidence_by_band[band]

    def flag_confidence(self, probability: float) -> float:
        """How likely the flag is to be right: p for a flagged order, 1 - p for one not flagged."""
        return probability if probability >= self.threshold else 1 - probability


def file_version(path: Path) -> str:
    """'eta_pipeline@' plus the first 12 hex digits of the file's SHA-256 hash."""
    return f"{path.stem}@{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"


def load_model(file: str, target: str) -> ServedModel:
    path = ROOT / file
    return ServedModel(file=file, version=file_version(path), pipeline=joblib.load(path), target=target)


def check_model(served: ServedModel, request_model, model_input) -> None:
    """Checks 1 to 3 of the module docstring for one pipeline; raises RuntimeError on the first failure."""
    first_name, first_step = served.pipeline.steps[0]
    if getattr(first_step, "func", None) is not features.build_features:
        raise RuntimeError(f"{served.file}: the first step ({first_name}) is not build_features")
    if not (first_step.kw_args or {}).get("freq_counts"):
        raise RuntimeError(f"{served.file}: the first step carries no restaurant counts")

    fields = list(request_model.model_fields)
    if sorted(fields) != sorted(served.input_columns):
        raise RuntimeError(f"{served.file}: the request fields {fields} differ from the training "
                           f"columns {served.input_columns}")
    selected = list(model_input(pd.DataFrame(columns=fields)).columns)
    if selected != served.input_columns:
        raise RuntimeError(f"{served.file}: model_input() selects {selected}, the pipeline was "
                           f"trained on {served.input_columns}")

    transformer = served.pipeline.named_steps["preprocess"]
    encoder = transformer.named_transformers_["categorical"][-1]
    learned = dict(zip(served.feature_lists()["categorical"], encoder.categories_))
    for column in REQUEST_CATEGORY_FIELDS:
        allowed = sorted(get_args(request_model.model_fields[column].annotation))
        if allowed != sorted(learned[column]):
            raise RuntimeError(f"{served.file}: the request allows {column} values {allowed}, "
                               f"the model learned {sorted(learned[column])}")


def load_threshold() -> dict:
    return json.loads((ROOT / THRESHOLD_FILE).read_text(encoding="utf-8"))


def load_eta_confidence(eta: ServedModel) -> dict[str, float]:
    """The share of each distance band; raises RuntimeError if it was measured for another model."""
    saved = json.loads((ROOT / ETA_CONFIDENCE_FILE).read_text(encoding="utf-8"))
    shares = saved["share_by_distance_band"]
    if saved["eta_model"] != eta.version or list(shares) != features.DISTANCE_BAND_LABELS:
        raise RuntimeError(f"{ETA_CONFIDENCE_FILE} was measured for {saved['eta_model']}, the loaded model "
                           f"is {eta.version}: run scripts/partE_confidence.py")
    return shares


def load_models() -> Models:
    """Load both pipelines and the threshold once, and check them (see the module docstring)."""
    eta = load_model(ETA_FILE, target=features.TARGET)
    cancel = load_model(CANCEL_FILE, target=cancel_models.TARGET)
    check_model(eta, EtaRequest, eta_models.model_input)
    check_model(cancel, CancelRiskRequest, cancel_models.model_input)
    saved = load_threshold()
    return Models(eta=eta, cancel=cancel, threshold=float(saved["threshold"]), threshold_rule=saved["rule"],
                  eta_confidence_by_band=load_eta_confidence(eta))
