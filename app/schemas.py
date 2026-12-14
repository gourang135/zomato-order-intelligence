"""Request and response bodies of the API (Part E, task 1), validated by Pydantic.

A prediction request carries only the raw order fields the saved pipelines read: the serving input
columns of Part B (src.features.SERVING_INPUT_COLUMNS) for the delivery-time estimate, plus rider_load
for the cancellation risk (decision D8). Each field accepts only the values Part A's cleaning allows
(at least one item, a positive distance) or the categories the models were trained on. FastAPI answers
a body that breaks a rule with status 422 and a list of what is wrong, before any model runs.

Any field not listed is rejected too (extra="forbid"). So a client cannot send a customer id, a name or
a phone number, even by mistake: the service never receives personal data it does not need.
"""
import functools
from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import features

# The categories the pipelines learned from data/train.csv. app/main.py checks at start-up that these
# lists equal the categories inside the loaded pipelines, so the two can never differ silently.
City = Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
Weather = Literal["clear", "rain", "heavy_rain"]
PaymentMode = Literal["card", "cod", "upi", "wallet"]


@functools.lru_cache(maxsize=1)
def known_restaurants() -> frozenset[int]:
    """The restaurant ids in data/restaurants.csv, the table build_features joins on."""
    return frozenset(pd.read_csv(features.RESTAURANTS_PATH)["restaurant_id"].astype(int))


class EtaRequest(BaseModel):
    """One order at checkout: what the delivery-time model needs."""
    model_config = ConfigDict(extra="forbid")

    restaurant_id: int = Field(description="A restaurant listed in data/restaurants.csv")
    order_ts: datetime = Field(description="Order time, for example 2026-02-11 13:47:00")
    city: City
    items: int = Field(ge=1, description="Number of items in the basket, at least 1")
    order_value_inr: float = Field(gt=0, description="Basket value in INR")
    distance_km: float = Field(gt=0, description="Restaurant to delivery address, in km")
    weather: Weather
    payment_mode: PaymentMode
    promo_used: int = Field(ge=0, le=1, description="1 if a promo code was used, else 0")

    @field_validator("restaurant_id")
    @classmethod
    def restaurant_is_known(cls, value: int) -> int:
        # An unknown id would join to empty restaurant columns, and the model would silently guess them.
        if value not in known_restaurants():
            raise ValueError("unknown restaurant_id: not in data/restaurants.csv")
        return value

    def to_frame(self) -> pd.DataFrame:
        """The request as a one-row data frame shaped like a row of data/test.csv: the order time as
        the same text ("2026-02-11 13:47:00"), every other field as it is."""
        row = self.model_dump()
        row["order_ts"] = self.order_ts.isoformat(sep=" ")
        return pd.DataFrame([row])


class CancelRiskRequest(EtaRequest):
    """One placed order with its rider assigned: what the cancellation-risk model needs."""
    rider_load: int = Field(ge=0, description="Orders the assigned rider is already carrying")


class SupportRequest(BaseModel):
    """A customer's message to the support assistant (at most 1,000 characters, so a prompt stays short)."""
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=1000)


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: bool = Field(description="True if cancel_probability is at least the threshold")
    threshold: float
    model_version: str


class OutputGuardCounts(BaseModel):
    links_removed: int
    emails_masked: int
    phones_masked: int
    cards_masked: int


class GuardrailDecisions(BaseModel):
    """What each step of the chain in app/support.py decided ("not run" if an earlier step refused)."""
    assistant_available: bool
    content_policy: str = Field(description="allow, support, block or not run")
    content_category: str | None = Field(description="self-harm, violence, hate or harassment; None if none found")
    input_guard_level1: str = Field(description="pass, flagged or not run")
    input_guard_phrases: list[str] = Field(description="the listed phrases found in the message")
    input_guard_level2: str = Field(description="off: the model level is not run (decision D20)")
    threshold_guard: str = Field(description="pass, refused or not run")
    top_similarity: float | None = Field(description="best dense cosine similarity to any policy")
    threshold: float
    output_guard: OutputGuardCounts
    refused_by: str | None = Field(description="the step that refused; None if the question was answered")


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str] = Field(description="doc_ids of the policies in the answer's context, best first")
    guardrails: GuardrailDecisions
