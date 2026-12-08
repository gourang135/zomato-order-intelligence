"""Part B, Stage 1: features and data split for the delivery-time (ETA) model.

Everything that turns order rows into model inputs lives here, so that the script, the saved
pipeline and (later) the Part E API all share one code path.

build_features() is a plain function: it learns nothing from the data it receives. The only
thing it needs from the training set, the restaurant frequency counts, is passed in as
freq_counts. In every saved pipeline it is the first step,
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}), so the counts are
stored inside the pickled pipeline and never recomputed from new data.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.cleaning import value_fences

SEED = 42
TARGET = "delivery_time_min"
RESTAURANTS_PATH = Path(__file__).resolve().parents[1] / "data" / "restaurants.csv"

PEAK_HOURS = (19, 21)                      # 19:00 to 21:59, both ends included
RAIN_WEATHERS = ("rain", "heavy_rain")
# Fixed cut points, chosen from domain sense rather than learned from data, so that
# build_features stays a plain function. Each band includes its left edge: [0, 2), [2, 5), ...
DISTANCE_BAND_EDGES = [0, 2, 5, 10, np.inf]
DISTANCE_BAND_LABELS = ["under 2 km", "2-5 km", "5-10 km", "10 km and over"]

# The model's inputs, chosen after the leakage register below (decision D3: option A).
NUMERIC_FEATURES = [
    "distance_km", "items", "order_value_inr", "promo_used",          # from orders.csv
    "rating", "avg_prep_min", "price_tier",                           # joined restaurants.csv
    "is_peak_hour", "hour_sin", "hour_cos", "restaurant_freq",        # built from the order
    "distance_x_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine"]  # categories learned
BAND_FEATURE = "distance_band"  # its categories are fixed by DISTANCE_BAND_LABELS, in order

# The one cross-validation splitter of Stage 1: 5 folds of the training set, shuffled, seed 42.
CV_FOLDS = KFold(n_splits=5, shuffle=True, random_state=SEED)

# Every column of data/train.csv (orders.csv plus Part A's outlier flag) and of
# restaurants.csv, with what Stage 1 does with it and why. The question for each column:
# is the value known at the moment the estimate is shown (at checkout, before the order is
# placed)?
LEAKAGE_REGISTER = [
    # (column, source, status, reason)
    ("order_id", "orders.csv", "Excluded",
     "Identifier. Its value says nothing about delivery time; a model could only memorise rows."),
    ("customer_id", "orders.csv", "Excluded",
     "Identifier of 1,800 customers. As a number it has no meaning, and one dummy per customer "
     "would memorise individuals instead of learning patterns."),
    ("restaurant_id", "orders.csv", "Transformed",
     "Not used as a raw number. It is the key for joining restaurants.csv and becomes "
     "restaurant_freq (number of training orders of the restaurant)."),
    ("order_ts", "orders.csv", "Transformed",
     "Known at checkout. The raw text is not used; it becomes is_peak_hour, hour_sin and hour_cos."),
    ("city", "orders.csv", "Kept", "Known at checkout."),
    ("items", "orders.csv", "Kept", "Known at checkout (the basket)."),
    ("order_value_inr", "orders.csv", "Kept", "Known at checkout (the basket)."),
    ("distance_km", "orders.csv", "Kept",
     "Known at checkout (restaurant and delivery address are known). Also gives distance_x_rain "
     "and distance_band."),
    ("prep_time_min", "orders.csv", "Excluded (D3)",
     "Not known when the estimate is shown: the kitchen's actual preparation time exists only "
     "once the order has been placed and cooked. avg_prep_min stands in for it."),
    ("rider_load", "orders.csv", "Excluded (D3)",
     "Not known when the estimate is shown: a rider is assigned only after the order is placed."),
    ("weather", "orders.csv", "Kept", "Known at checkout (current weather). Also gives distance_x_rain."),
    ("payment_mode", "orders.csv", "Kept", "Known at checkout (chosen while paying)."),
    ("promo_used", "orders.csv", "Kept", "Known at checkout."),
    ("delivery_time_min", "orders.csv", "Excluded", "The target: the value the model predicts."),
    ("cancelled", "orders.csv", "Excluded",
     "Outcome recorded after the order (the Stage 2 target); not known at checkout."),
    ("refund_issued", "orders.csv", "Excluded",
     "Recorded after the order outcome; refunded orders were slower on average, so the flag "
     "carries information about the answer."),
    ("is_value_outlier", "added in Part A", "Excluded",
     "A flag computed from order_value_inr with training fences: no information beyond "
     "order_value_inr, which is kept."),
    ("cuisine", "restaurants.csv", "Kept", "Property of the restaurant, known before any order."),
    ("rating", "restaurants.csv", "Kept", "Property of the restaurant, known before any order."),
    ("avg_prep_min", "restaurants.csv", "Kept",
     "Property of the restaurant, known before any order. Assumption: it is computed from past "
     "orders only; if it included the test orders' own prep times it would leak slightly."),
    ("price_tier", "restaurants.csv", "Kept", "Property of the restaurant, known before any order."),
]

# The raw order fields a request must carry at serving time (Part E): the orders.csv columns
# that are kept or transformed. Nothing else is needed, so nothing else can leak in.
SERVING_INPUT_COLUMNS = [col for col, source, status, _ in LEAKAGE_REGISTER
                         if source == "orders.csv" and status in ("Kept", "Transformed")]


def eta_validation_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the training set into an 80 percent fit part and the 20 percent ETA validation split.

    This is the one validation split of Stage 1. Every val_rmse in the experiment log, the
    random-forest out-of-bag comparison and the XGBoost early stopping use it. The test set is
    never part of it. The target is continuous, so the split is not stratified.
    """
    fit_part, validation = train_test_split(train, test_size=0.2, random_state=SEED)
    return fit_part, validation


def restaurant_frequency_counts(train: pd.DataFrame) -> dict:
    """{restaurant_id: number of training orders}, computed once from the training set.

    The counts use no target, so computing them once on the whole training set (rather than
    inside each cross-validation fold) leaks nothing about delivery times.
    """
    return train["restaurant_id"].value_counts().to_dict()


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Turn order rows into model features; returns a new data frame.

    (a) join restaurants.csv; (b) hour and peak-hour flag from order_ts; (c) hour as sine and
    cosine; (d) restaurant frequency from freq_counts (an unseen restaurant gets 0);
    (e) an interaction (distance times rain) and a binned feature (distance band).
    The input's own columns are kept; the column transformer that follows picks the
    features by name. Missing values are left missing for the pipeline's imputers.
    """
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    out = df.merge(restaurants, on="restaurant_id", how="left", validate="many_to_one")  # (a)
    out.index = df.index

    hour = pd.to_datetime(out["order_ts"], format="ISO8601").dt.hour                    # (b)
    out["hour"] = hour
    out["is_peak_hour"] = hour.between(*PEAK_HOURS).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)                                      # (c)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)            # (d)

    # Missing weather counts as "not rain", consistent with the imputer, which fills missing
    # weather with the training mode ("clear").
    is_rain = out["weather"].isin(RAIN_WEATHERS).astype(int)                            # (e)
    out["distance_x_rain"] = out["distance_km"] * is_rain
    out["distance_band"] = pd.cut(out["distance_km"], bins=DISTANCE_BAND_EDGES,
                                  labels=DISTANCE_BAND_LABELS, right=False).astype(object)
    return out


class OrderValueCap(TransformerMixin, BaseEstimator):
    """Stage 2 only (decision D10): lower every order_value_inr above the upper outlier fence of
    Part A to that fence.

    About 1 percent of orders are giant baskets worth up to 40,000 INR. Left as they are, they
    decide the slope that logistic regression learns for order value, and it comes out with the
    wrong sign for normal orders. The fence is learned in fit, so on training data only.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.cap_ = value_fences(X)["Upper fence"]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.assign(order_value_inr=X["order_value_inr"].clip(upper=self.cap_))


def make_preprocessor(linear: bool, numeric: list[str] = NUMERIC_FEATURES) -> ColumnTransformer:
    """The column transformer that follows build_features. Every statistic is learned in fit.

    Numeric columns: fill gaps with the training median, then scale to mean 0, sd 1.
    Categorical columns: fill gaps with the training mode, then one-hot encode; a category
    never seen in training becomes all zeros (handle_unknown="ignore").
    linear=True drops the first category of each variable (drop="first"), which becomes the
    baseline category of the linear-family models; with every dummy kept next to an intercept,
    the dummies of one variable would sum to 1 and the design matrix would be rank-deficient.
    Tree-based models (linear=False) keep the full one-hot encoding.
    """
    drop = "first" if linear else None
    numeric_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical_steps = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=False))
    # The bands get their categories in distance order, so that "under 2 km" is dropped
    # (the baseline), not "10 km and over", which comes first alphabetically.
    band_steps = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(categories=[DISTANCE_BAND_LABELS], drop=drop, handle_unknown="ignore",
                      sparse_output=False))
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, CATEGORICAL_FEATURES),
        ("band", band_steps, [BAND_FEATURE]),
    ])


def make_eta_pipeline(model, freq_counts: dict, linear: bool,
                      numeric: list[str] = NUMERIC_FEATURES) -> Pipeline:
    """build_features, then the column transformer, then the model: the single code path.

    freq_counts travels inside the first step through kw_args, so a saved pipeline carries the
    training counts with it.
    """
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", make_preprocessor(linear, numeric)),
        ("model", model),
    ])
