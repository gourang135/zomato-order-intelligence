"""Part B, Stage 1: scoring the ETA pipelines and reading their coefficients.

Every candidate is scored the same two ways, both inside the training set:
- cv_rmse: 5-fold cross-validation on the whole training set (features.CV_FOLDS);
- val_rmse: a fresh copy fitted on the 80 percent fit part and scored on the ETA validation
  split (features.eta_validation_split).
The test set is not used here.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_validate

from src.features import BAND_FEATURE, CATEGORICAL_FEATURES, CV_FOLDS, SERVING_INPUT_COLUMNS, TARGET

SCORING = "neg_root_mean_squared_error"  # scikit-learn maximises scores, so RMSE comes negated


def model_input(df: pd.DataFrame) -> pd.DataFrame:
    """The columns a pipeline receives: the serving input columns of the leakage register."""
    return df[SERVING_INPUT_COLUMNS]


def cv_rmse(pipeline, train: pd.DataFrame) -> np.ndarray:
    """RMSE of each of the 5 cross-validation folds of the training set."""
    scores = cross_validate(clone(pipeline), model_input(train), train[TARGET], cv=CV_FOLDS,
                            scoring=SCORING)
    return -scores["test_score"]  # "test_score" = the held-out fold, not the test set


def val_rmse(pipeline, fit_part: pd.DataFrame, validation: pd.DataFrame) -> float:
    """Fit a fresh copy on the 80 percent fit part; RMSE on the ETA validation split."""
    fitted = clone(pipeline).fit(model_input(fit_part), fit_part[TARGET])
    return root_mean_squared_error(validation[TARGET], fitted.predict(model_input(validation)))


def search_runs(search, fit_part: pd.DataFrame, validation: pd.DataFrame) -> list[dict]:
    """One result per configuration tried by a fitted GridSearchCV or RandomizedSearchCV.

    The CV figures come from the search itself; val_rmse refits each configuration on the fit
    part. Returned in the order the search tried them.
    """
    results = search.cv_results_
    runs = []
    for i, params in enumerate(results["params"]):
        candidate = clone(search.estimator).set_params(**params)
        runs.append({"params": params, "pipeline": candidate,
                     "cv_rmse_mean": -results["mean_test_score"][i],
                     "cv_rmse_std": results["std_test_score"][i],
                     "val_rmse": val_rmse(candidate, fit_part, validation)})
    return runs


#: Model families from simplest to most complex, for the one-standard-error rule (decision D6).
#: The baseline is a reference, not a candidate, so it is not listed.
MODEL_COMPLEXITY = {"LinearRegression": 1, "Ridge": 2, "Lasso": 2, "ElasticNet": 2,
                    "KNeighborsRegressor": 3, "RandomForestRegressor": 4, "XGBRegressor": 4}


def one_standard_error_choice(log_table: pd.DataFrame, n_folds: int = 5) -> dict:
    """Decision D6: choose the final run from the experiment log by CV RMSE alone.

    1. Find the run with the lowest mean CV RMSE.
    2. Its standard error = its fold standard deviation / sqrt(number of folds); every run whose
       mean CV RMSE is within one standard error of the best counts as equally good.
    3. Among those, choose the simplest family (MODEL_COMPLEXITY), then the lowest CV RMSE.
    No test figure is read here.
    """
    candidates = log_table[log_table["model"].isin(MODEL_COMPLEXITY)].copy()
    best = candidates.loc[candidates["cv_rmse_mean"].idxmin()]
    standard_error = best["cv_rmse_std"] / np.sqrt(n_folds)
    threshold = best["cv_rmse_mean"] + standard_error
    within = candidates[candidates["cv_rmse_mean"] <= threshold].copy()
    within["complexity"] = within["model"].map(MODEL_COMPLEXITY)
    within = within.sort_values(["complexity", "cv_rmse_mean"])
    return {"best": best, "standard_error": standard_error, "threshold": threshold,
            "within": within, "chosen": within.iloc[0], "n_candidates": len(candidates)}


def errors_by_segment(actual: np.ndarray, predicted: np.ndarray, segments: pd.Series,
                      order: list[str] | None = None) -> pd.DataFrame:
    """Error figures of one model for each segment of orders (task 7).

    Residual = actual - predicted, so a positive residual means the order arrived later than
    its estimate. RMSE squared = mean residual squared + residual variance, so RMSE grows with
    both a bias (mean residual away from 0) and a spread (residual std).
    order: the segments in the order to show them; by default the order of first appearance.
    """
    frame = pd.DataFrame({"segment": np.asarray(segments), "actual": np.asarray(actual),
                          "residual": np.asarray(actual) - np.asarray(predicted)})
    rows = []
    for segment, part in frame.groupby("segment", sort=False):
        residual = part["residual"]
        rmse = float(np.sqrt((residual ** 2).mean()))
        rows.append({"Segment": segment, "Orders": len(part),
                     "Mean actual (min)": part["actual"].mean(),
                     "Mean residual (min)": residual.mean(),
                     "Residual std (min)": residual.std(),
                     "RMSE (min)": rmse,
                     "RMSE as % of mean actual": 100 * rmse / part["actual"].mean()})
    table = pd.DataFrame(rows)
    if order is not None:
        table = table.set_index("Segment").loc[order].reset_index()
    return table


def readable_column_names(preprocess) -> list[str]:
    """Names of a fitted column transformer's output columns: "distance_km", "weather = rain"."""
    variables = CATEGORICAL_FEATURES + [BAND_FEATURE]
    names = []
    for name in preprocess.get_feature_names_out():
        block, column = name.split("__", 1)        # e.g. "categorical__weather_rain"
        if block != "numeric":
            variable = next(v for v in variables if column.startswith(v + "_"))
            column = f"{variable} = {column[len(variable) + 1:]}"
        names.append(column)
    return names


def zero_coefficient_counts(search, train: pd.DataFrame) -> list[int]:
    """For each configuration of a fitted linear-family search: refit it on the whole training
    set and count the coefficients that are exactly 0. Same order as search.cv_results_.
    """
    counts = []
    for params in search.cv_results_["params"]:
        fitted = clone(search.estimator).set_params(**params).fit(model_input(train), train[TARGET])
        counts.append(int((fitted.named_steps["model"].coef_ == 0).sum()))
    return counts


def linear_coefficients(pipeline) -> pd.DataFrame:
    """Coefficients of a fitted linear-family pipeline, one row per design-matrix column.

    Numeric features are scaled, so their coefficient is the change in minutes for one
    standard deviation more; SD gives that standard deviation in the feature's own unit.
    A dummy's coefficient is the difference in minutes from its variable's baseline category.
    """
    preprocess = pipeline.named_steps["preprocess"]
    scaler = preprocess.named_transformers_["numeric"][-1]
    numeric_columns = list(preprocess.transformers_[0][2])
    variables = CATEGORICAL_FEATURES + [BAND_FEATURE]
    first_categories = ([cats[0] for cats in preprocess.named_transformers_["categorical"][-1].categories_]
                        + [preprocess.named_transformers_["band"][-1].categories_[0][0]])
    baseline_of = dict(zip(variables, first_categories))

    rows = []
    for name, coef in zip(preprocess.get_feature_names_out(), pipeline.named_steps["model"].coef_):
        block, column = name.split("__", 1)        # e.g. "numeric__distance_km"
        if block == "numeric":
            rows.append({"Feature": column, "Kind": "numeric", "Coefficient": coef,
                         "SD": scaler.scale_[numeric_columns.index(column)], "Baseline": ""})
        else:                                      # e.g. "categorical__city_Delhi"
            variable = next(v for v in variables if column.startswith(v + "_"))
            category = column[len(variable) + 1:]
            rows.append({"Feature": f"{variable} = {category}", "Kind": "dummy",
                         "Coefficient": coef, "SD": np.nan,
                         "Baseline": f"{variable} = {baseline_of[variable]}"})
    return pd.DataFrame(rows)
