"""Part B, Stage 1: the delivery-time (ETA) regression model.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_eta_model.py

Reads data/train.csv and data/test.csv (the Part A split, still with its gaps: imputation
happens inside the pipelines). Writes the generated tables of reports/partB_eta_model.md,
experiments/experiment_log.csv and the final pipeline, models/eta_pipeline.joblib.

Protocol: the test set never chooses anything. Every choice (k, penalty strength, tuned
parameters, the final model) is made with cross-validation on the training set or with the
ETA validation split. The test set only reports figures after the choices are made.
"""
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from scipy.stats import levene, loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src import eta_models, features, reporting
from src.experiment_log import ExperimentLog, file_sha256
from src.features import TARGET

SEED = 42
REPORT = "reports/partB_eta_model.md"
TRAIN_PATH, TEST_PATH = "data/train.csv", "data/test.csv"
LOG_PATH = "experiments/experiment_log.csv"
MODEL_PATH = Path("models/eta_pipeline.joblib")
MAX_MODEL_BYTES = 25 * 1024 * 1024  # task 8: the saved model must stay under 25 MB
REQUIRED_REDUCTION = 0.30  # the final model must cut test RMSE by at least 30% vs the baseline
K_VALUES = list(range(3, 32, 2))  # odd k from 3 to 31
# Penalty grids: logarithmic, two values per power of ten (rounded so the log stays readable).
RIDGE_ALPHAS = np.round(np.logspace(-2, 4, 13), 6).tolist()   # 0.01 to 10,000: 13 values
LASSO_ALPHAS = np.round(np.logspace(-4, 1, 11), 6).tolist()   # 0.0001 to 10: 11 values
L1_RATIOS = [0.2, 0.5, 0.8, 0.95]  # ElasticNet's mix: 0 would be pure Ridge, 1 pure Lasso
MAX_ITER = 50_000                  # enough for Lasso and ElasticNet to converge on every alpha
# Task 5 starting settings (tuning comes in task 6).
RF_PARAMS = {"n_estimators": 300, "random_state": SEED, "n_jobs": -1}
XGB_PARAMS = {"n_estimators": 2000, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8,
              "colsample_bytree": 0.8, "random_state": SEED, "n_jobs": -1}
EARLY_STOPPING_ROUNDS = 50  # stop when validation RMSE has not improved for 50 trees
# Task 6 tuning (decision D5). Forest: exhaustive grid, 3 x 3 = 9 settings; 200 trees and leaves
# of at least 3 orders also keep the saved file small. XGBoost: 30 settings sampled at random.
RF_TUNING_FIXED = {"n_estimators": 200, "random_state": SEED, "n_jobs": -1}
RF_GRID = {"model__max_features": [0.33, 0.66, 1.0], "model__min_samples_leaf": [3, 10, 30]}
XGB_TUNING_FIXED = {"random_state": SEED, "n_jobs": -1}  # no early stopping inside a search
XGB_SEARCH_SPACE = {
    "model__n_estimators": randint(100, 801),          # 100 to 800 trees
    "model__learning_rate": loguniform(0.01, 0.3),
    "model__max_depth": randint(2, 9),                 # 2 to 8
    "model__subsample": uniform(0.6, 0.4),             # 0.6 to 1.0
    "model__colsample_bytree": uniform(0.5, 0.5),      # 0.5 to 1.0
    "model__min_child_weight": randint(1, 11),         # 1 to 10
    "model__reg_lambda": loguniform(0.1, 10),          # L2 penalty
}
N_RANDOM_SETTINGS = 30
# Task 7 error bands (decision D7): cut points 2 and 5 km, fixed before any residual was computed.
# A band includes its lower edge. Orders with no distance get their own row.
ERROR_BAND_EDGES = [0, 2, 5, np.inf]
ERROR_BAND_LABELS = ["short: under 2 km", "medium: 2 to 5 km", "long: 5 km and over"]
MISSING_DISTANCE = "distance missing"
CLOSE_MINUTES, LATE_MINUTES = 5, 10  # "within 5 minutes of the estimate", "over 10 minutes late"
UNITS = {"distance_km": "km", "items": "item", "order_value_inr": "INR",
         "promo_used": "0-to-1 step", "rating": "rating point", "avg_prep_min": "min",
         "price_tier": "tier", "is_peak_hour": "0-to-1 step", "hour_sin": "unit",
         "hour_cos": "unit", "restaurant_freq": "training order", "distance_x_rain": "km"}

np.random.seed(SEED)


def frame_problem(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """Task 1: score the baseline (the training-set mean for every order) and set the target.

    The baseline's test RMSE is a reporting figure: it is not used to choose anything.
    Returns the baseline test RMSE.
    """
    train_mean = train[TARGET].mean()
    baseline_predictions = np.full(len(test), train_mean)
    baseline_rmse = root_mean_squared_error(test[TARGET], baseline_predictions)
    target_rmse = (1 - REQUIRED_REDUCTION) * baseline_rmse

    framing = pd.DataFrame({
        "Quantity": [
            "Training orders / test orders",
            "Baseline prediction: training-set mean of delivery_time_min (min)",
            "Baseline RMSE on the test set (min)",
            f"Success target: final test RMSE at most {1 - REQUIRED_REDUCTION:.0%} of the "
            "baseline (min)",
        ],
        "Value": [f"{len(train):,} / {len(test):,}", f"{train_mean:.2f}",
                  f"{baseline_rmse:.3f}", f"{target_rmse:.3f}"],
    })
    print("Task 1: problem framing")
    print(framing.to_string(index=False))
    print(f"For comparison, standard deviation of delivery_time_min in the test set: "
          f"{test[TARGET].std(ddof=0):.3f} min")

    reporting.write_section(REPORT, "framing", reporting.to_markdown(framing))
    return baseline_rmse


def show_validation_split(train: pd.DataFrame) -> None:
    """Report the sizes of the ETA validation split, defined once in src/features.py."""
    fit_part, validation = features.eta_validation_split(train)
    split_table = pd.DataFrame({
        "Part of the training set": ["Fit part (80%)", "ETA validation split (20%)"],
        "Rows": [len(fit_part), len(validation)],
        "Mean delivery_time_min": [fit_part[TARGET].mean(), validation[TARGET].mean()],
    })
    print("\nETA validation split (train_test_split, test_size=0.2, random_state=42)")
    print(split_table.round(2).to_string(index=False))
    reporting.write_section(REPORT, "validation_split", reporting.to_markdown(split_table, decimals=2))


def engineer_features(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Task 2 (part 1): restaurant counts, build_features and the leakage register.

    Returns freq_counts, which every pipeline stores in its first step.
    """
    freq_counts = features.restaurant_frequency_counts(train)  # training set only
    built = features.build_features(train, freq_counts)

    # build_features must work on the serving fields alone: no excluded column is needed.
    serving_only = features.build_features(test[features.SERVING_INPUT_COLUMNS], freq_counts)
    model_columns = features.NUMERIC_FEATURES + features.CATEGORICAL_FEATURES + [features.BAND_FEATURE]
    assert set(model_columns) <= set(serving_only.columns)
    assert len(built) == len(train) and built.index.equals(train.index)

    unseen_test = int((~test["restaurant_id"].isin(freq_counts)).sum())
    counts = pd.Series(freq_counts)
    band_counts = built["distance_band"].value_counts().reindex(features.DISTANCE_BAND_LABELS)
    band_means = built.groupby("distance_band")[TARGET].mean().reindex(features.DISTANCE_BAND_LABELS)
    rainy = built["distance_x_rain"] > 0
    engineered = pd.DataFrame({
        "Feature": ["is_peak_hour", "hour_sin, hour_cos", "restaurant_freq", "distance_x_rain",
                    "distance_band"],
        "Built from": ["order_ts", "order_ts", "restaurant_id and freq_counts",
                       "distance_km, weather", "distance_km"],
        "Rule": ["1 if the order hour is 19, 20 or 21, else 0",
                 "sin(2 pi hour / 24) and cos(2 pi hour / 24)",
                 "number of training orders of the restaurant; 0 if it has none",
                 "distance_km if weather is rain or heavy_rain, else 0",
                 "under 2 km / 2-5 km / 5-10 km / 10 km and over (fixed cut points)"],
        "Training set": [
            f"{built['is_peak_hour'].mean():.1%} of orders; mean delivery "
            f"{built.loc[built['is_peak_hour'] == 1, TARGET].mean():.1f} min at peak vs "
            f"{built.loc[built['is_peak_hour'] == 0, TARGET].mean():.1f} min otherwise",
            f"orders from {built['hour'].min()}:00 to {built['hour'].max()}:59; "
            "both values between -1 and 1",
            f"{len(counts)} restaurants, {counts.min()} to {counts.max()} orders each "
            f"(median {counts.median():.0f}); test orders with an unseen restaurant: {unseen_test}",
            f"non-zero for {rainy.mean():.1%} of orders (mean {built.loc[rainy, 'distance_x_rain'].mean():.2f} km)",
            "; ".join(f"{band} {n:,} orders, mean {m:.1f} min"
                      for band, n, m in zip(band_counts.index, band_counts, band_means))
            + f"; missing distance {built['distance_band'].isna().sum():,}",
        ],
    })
    register = pd.DataFrame(features.LEAKAGE_REGISTER,
                            columns=["Column", "Source", "Status", "Reason"])

    print("\nTask 2: engineered features (training set)")
    print(engineered[["Feature", "Training set"]].to_string(index=False))
    print("\nThree training orders after build_features")
    print(built[["order_ts", "hour", "is_peak_hour", "hour_sin", "hour_cos", "restaurant_id",
                 "restaurant_freq", "weather", "distance_km", "distance_x_rain",
                 "distance_band", "avg_prep_min"]].head(3).round(3).to_string(index=False))
    print(f"\nModel features: {len(features.NUMERIC_FEATURES)} numeric "
          f"{features.NUMERIC_FEATURES}\n  and {len(features.CATEGORICAL_FEATURES) + 1} categorical "
          f"{features.CATEGORICAL_FEATURES + [features.BAND_FEATURE]}")
    print("\nLeakage register: status of every column")
    for status, columns in register.groupby("Status")["Column"]:
        print(f"  {status}: {', '.join(columns)}")
    print(f"\nServing input columns (Part E): {features.SERVING_INPUT_COLUMNS}")
    print("build_features runs on the serving columns alone: OK")

    reporting.write_section(REPORT, "engineered_features", reporting.to_markdown(engineered))
    reporting.write_section(REPORT, "leakage_register", reporting.to_markdown(register))
    reporting.write_section(
        REPORT, "serving_columns",
        "Serving input columns (the raw fields a request must carry): "
        + ", ".join(f"`{col}`" for col in features.SERVING_INPUT_COLUMNS) + ".")
    return freq_counts


def check_design_rank(train: pd.DataFrame, freq_counts: dict) -> None:
    """Task 2 (part 2): fit the preprocessing on the training set and check the rank.

    The linear-family design matrix plus an intercept column must have full column rank.
    The full one-hot version (used by trees) is shown for contrast.
    """
    X_input = train[features.SERVING_INPUT_COLUMNS]
    rows = []
    for linear, label in [(True, 'drop="first" (linear family)'),
                          (False, "full one-hot (tree models, for contrast)")]:
        pipeline = features.make_eta_pipeline(LinearRegression(), freq_counts, linear)
        X = pipeline[:-1].fit_transform(X_input)       # [:-1] = the pipeline without its model
        X = X.toarray() if sparse.issparse(X) else X
        rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
        rows.append({"Preprocessing": label, "Rows": X.shape[0],
                     "Columns with intercept (X.shape[1] + 1)": X.shape[1] + 1, "Rank": rank,
                     "Full column rank": "yes" if rank == X.shape[1] + 1 else "no"})
        if linear:
            print(f"\nRank check, linear family: rank {rank} vs X.shape[1] + 1 = {X.shape[1] + 1}")
            assert rank == X.shape[1] + 1, "linear-family design matrix is rank-deficient"
            preprocess = pipeline.named_steps["preprocess"]
            encoder = preprocess.named_transformers_["categorical"][-1]
            band_encoder = preprocess.named_transformers_["band"][-1]
            baselines = pd.DataFrame({
                "Variable": features.CATEGORICAL_FEATURES + [features.BAND_FEATURE],
                "Baseline (dropped) category": [cats[0] for cats in encoder.categories_]
                                               + [band_encoder.categories_[0][0]],
            })
    rank_table = pd.DataFrame(rows)
    print(rank_table.to_string(index=False))
    print("Baseline categories of the linear family (a dummy's coefficient is a difference "
          "from these)")
    print(baselines.to_string(index=False))

    reporting.write_section(REPORT, "rank_check", reporting.to_markdown(rank_table))
    reporting.write_section(REPORT, "baseline_categories", reporting.to_markdown(baselines))


def compare_feature_options(train: pd.DataFrame, freq_counts: dict) -> None:
    """Evidence for decision D3: cross-validated RMSE of linear regression with each option.

    5-fold cross-validation on the training set only. Options B and C are shown to measure
    what excluding the two columns costs; they are not candidates (D3 chose option A).
    """
    options = [
        ("No features: training mean", DummyRegressor(strategy="mean"), []),
        ("A (chosen): neither column", LinearRegression(), []),
        ("B: add rider_load", LinearRegression(), ["rider_load"]),
        ("C: add rider_load and prep_time_min", LinearRegression(),
         ["rider_load", "prep_time_min"]),
    ]
    rows = []
    for label, model, extra in options:
        pipeline = features.make_eta_pipeline(model, freq_counts, linear=True,
                                              numeric=features.NUMERIC_FEATURES + extra)
        X = train[features.SERVING_INPUT_COLUMNS + extra]
        # cross_validate calls each held-out fold's score "test_score"; it is not the test set.
        fold_rmse = -cross_validate(pipeline, X, train[TARGET], cv=features.CV_FOLDS,
                                    scoring="neg_root_mean_squared_error")["test_score"]
        rows.append({"Option": label, "CV RMSE mean (min)": fold_rmse.mean(),
                     "CV RMSE std (min)": fold_rmse.std()})
    table = pd.DataFrame(rows)
    baseline_cv = table.loc[0, "CV RMSE mean (min)"]
    table["Cut vs training mean (%)"] = 100 * (1 - table["CV RMSE mean (min)"] / baseline_cv)

    print("\nDecision D3 evidence: linear regression, 5-fold CV on the training set")
    print(table.round(3).to_string(index=False))
    reporting.write_section(REPORT, "d3_options", reporting.to_markdown(table, decimals=3))


def coefficient_meaning(row: pd.Series) -> str:
    """One sentence in minutes for a row of eta_models.linear_coefficients()."""
    if row["Kind"] == "dummy":
        return (f"{row['Coefficient']:+.2f} min compared with the baseline {row['Baseline']}, "
                "other features fixed")
    unit = UNITS[row["Feature"]]
    return (f"{row['Coefficient']:+.2f} min per standard deviation ({row['SD']:.2f} {unit}), "
            f"i.e. {row['Coefficient'] / row['SD']:+.2f} min per {unit}, other features fixed")


def linear_and_knn(train: pd.DataFrame, fit_part: pd.DataFrame, validation: pd.DataFrame,
                   freq_counts: dict, log: ExperimentLog) -> None:
    """Task 3: the baseline and linear regression, then k-nearest neighbours with k chosen
    by 5-fold cross-validation on the training set. Every configuration goes into the log.
    """
    X, y = eta_models.model_input(train), train[TARGET]
    summary = []

    # (1) The baseline and linear regression, scored like every other run.
    for name, model, notes in [
        ("Baseline (training mean)", DummyRegressor(strategy="mean"), "reference: no features"),
        ("LinearRegression", LinearRegression(), "task 3"),
    ]:
        pipeline = features.make_eta_pipeline(model, freq_counts, linear=True)
        folds = eta_models.cv_rmse(pipeline, train)
        val = eta_models.val_rmse(pipeline, fit_part, validation)
        run_id = log.add(name, {}, folds.mean(), folds.std(), val, notes, pipeline=pipeline)
        summary.append({"Run": run_id, "Model": name, "CV RMSE mean": folds.mean(),
                        "CV RMSE std": folds.std(), "Val RMSE": val})

    # (2) k-nearest neighbours: one CV run per odd k from 3 to 31. Full one-hot (linear=False):
    # with drop="first", the baseline category would sit closer to every other category than
    # those categories sit to each other, which distorts the distances.
    knn = features.make_eta_pipeline(KNeighborsRegressor(), freq_counts, linear=False)
    search = GridSearchCV(knn, {"model__n_neighbors": K_VALUES}, cv=features.CV_FOLDS,
                          scoring=eta_models.SCORING)
    search.fit(X, y)
    best_k = search.best_params_["model__n_neighbors"]
    k_rows = []
    for run in eta_models.search_runs(search, fit_part, validation):
        k = run["params"]["model__n_neighbors"]
        run_id = log.add("KNeighborsRegressor", run["params"], run["cv_rmse_mean"],
                         run["cv_rmse_std"], run["val_rmse"],
                         "task 3: chosen k (lowest CV RMSE)" if k == best_k else "task 3: k search",
                         pipeline=run["pipeline"])
        k_rows.append({"Run": run_id, "k": k, "CV RMSE mean": run["cv_rmse_mean"],
                       "CV RMSE std": run["cv_rmse_std"]})
        if k == best_k:
            summary.append({"Run": run_id, "Model": f"KNeighborsRegressor (k = {k})",
                            "CV RMSE mean": run["cv_rmse_mean"],
                            "CV RMSE std": run["cv_rmse_std"], "Val RMSE": run["val_rmse"]})
    k_table = pd.DataFrame(k_rows)

    # (3) The linear model refitted on the whole training set: its three largest coefficients.
    linear = features.make_eta_pipeline(LinearRegression(), freq_counts, linear=True).fit(X, y)
    coefs = eta_models.linear_coefficients(linear)
    coefs["|Coefficient|"] = coefs["Coefficient"].abs()
    coefs = coefs.sort_values("|Coefficient|", ascending=False).reset_index(drop=True)
    top3 = coefs.head(3).copy()
    top3.insert(0, "Rank", [1, 2, 3])
    top3["Meaning"] = top3.apply(coefficient_meaning, axis=1)
    intercept = linear.named_steps["model"].intercept_

    summary_table = pd.DataFrame(summary)
    print("\nTask 3: k-nearest neighbours, 5-fold CV RMSE per k (training set)")
    print(k_table.round(3).to_string(index=False))
    print(f"Chosen k = {best_k} (lowest mean CV RMSE)")
    print(f"\nLinear regression (fitted on the whole training set): intercept {intercept:.2f} min; "
          "all coefficients, largest first")
    print(coefs[["Feature", "Coefficient", "SD", "Baseline"]].round(3).to_string(index=False))
    print("\nThree largest coefficients")
    for _, row in top3.iterrows():
        print(f"  {row['Rank']}. {row['Feature']}: {row['Meaning']}")
    print("\nTask 3 models (CV on the training set; val = fit on 80%, scored on the ETA validation split)")
    print(summary_table.round(3).to_string(index=False))

    reporting.write_section(REPORT, "knn_k_table", reporting.to_markdown(k_table, decimals=3)
                            + f"\n\nChosen k = **{best_k}** (lowest mean CV RMSE).")
    reporting.write_section(
        REPORT, "linear_top3",
        reporting.to_markdown(top3[["Rank", "Feature", "Coefficient", "Meaning"]], decimals=3)
        + f"\n\nIntercept: {intercept:.2f} min (an order with every numeric feature at its training "
          "mean and every categorical variable at its baseline category).")
    reporting.write_section(REPORT, "task3_summary", reporting.to_markdown(summary_table, decimals=3))


def alpha_as_text(table: pd.DataFrame) -> pd.DataFrame:
    """Show alpha with its significant digits (0.000316 would print as 0.0003 at 4 decimals)."""
    return table.assign(alpha=table["alpha"].map("{:g}".format))


def regularised_models(train: pd.DataFrame, fit_part: pd.DataFrame, validation: pd.DataFrame,
                       freq_counts: dict, log: ExperimentLog) -> None:
    """Task 4: Ridge, Lasso and ElasticNet, penalty strength chosen by 5-fold CV on the training
    set over a logarithmic grid. Every configuration goes into the log.
    """
    X, y = eta_models.model_input(train), train[TARGET]
    searches = {
        "Ridge": (Ridge(), {"model__alpha": RIDGE_ALPHAS}),
        "Lasso": (Lasso(max_iter=MAX_ITER), {"model__alpha": LASSO_ALPHAS}),
        "ElasticNet": (ElasticNet(max_iter=MAX_ITER),
                       {"model__alpha": LASSO_ALPHAS, "model__l1_ratio": L1_RATIOS}),
    }
    grid_tables, best_models, summary = {}, {}, []
    for name, (model, grid) in searches.items():
        pipeline = features.make_eta_pipeline(model, freq_counts, linear=True)
        search = GridSearchCV(pipeline, grid, cv=features.CV_FOLDS, scoring=eta_models.SCORING)
        search.fit(X, y)
        runs = eta_models.search_runs(search, fit_part, validation)
        zeros = eta_models.zero_coefficient_counts(search, train)
        rows = []
        for run, n_zero in zip(runs, zeros):
            chosen = run["params"] == search.best_params_
            run_id = log.add(name, run["params"], run["cv_rmse_mean"], run["cv_rmse_std"],
                             run["val_rmse"], "task 4: chosen (lowest CV RMSE)" if chosen
                             else "task 4: penalty search", pipeline=run["pipeline"])
            row = {"Run": run_id, "alpha": run["params"]["model__alpha"]}
            if name == "ElasticNet":
                row["l1_ratio"] = run["params"]["model__l1_ratio"]
            row.update({"CV RMSE mean": run["cv_rmse_mean"], "CV RMSE std": run["cv_rmse_std"],
                        "Coefficients exactly 0": n_zero})
            rows.append(row)
            if chosen:
                settings = ", ".join(f"{key.removeprefix('model__')} = {value:g}"
                                     for key, value in run["params"].items())
                summary.append({"Run": run_id, "Model": name, "Chosen setting": settings,
                                "CV RMSE mean": run["cv_rmse_mean"],
                                "CV RMSE std": run["cv_rmse_std"], "Val RMSE": run["val_rmse"],
                                "Coefficients exactly 0": n_zero})
        grid_tables[name] = pd.DataFrame(rows)
        best_models[name] = search.best_estimator_   # refitted on the whole training set

    # Linear regression (no penalty) for comparison: run R002 of the log, refitted for its
    # coefficients.
    ols_run = next(row for row in log.rows if row["model"] == "LinearRegression")
    n_coefs = len(eta_models.linear_coefficients(best_models["Ridge"]))
    summary.insert(0, {"Run": ols_run["run_id"], "Model": "LinearRegression (no penalty)",
                       "Chosen setting": "", "CV RMSE mean": ols_run["cv_rmse_mean"],
                       "CV RMSE std": ols_run["cv_rmse_std"], "Val RMSE": ols_run["val_rmse"],
                       "Coefficients exactly 0": 0})
    summary_table = pd.DataFrame(summary)

    # Which coefficients Lasso sets exactly to zero, beside the unpenalised and Ridge values.
    ols = features.make_eta_pipeline(LinearRegression(), freq_counts, linear=True).fit(X, y)
    ols_coefs = eta_models.linear_coefficients(ols)
    coefs = ols_coefs[["Feature", "Kind", "Baseline"]].assign(
        **{"Linear regression": ols_coefs["Coefficient"],
           "Ridge": eta_models.linear_coefficients(best_models["Ridge"])["Coefficient"],
           "Lasso": eta_models.linear_coefficients(best_models["Lasso"])["Coefficient"] + 0.0})
    # (+ 0.0 turns the solver's "-0.0" into a plain 0.0 for display; -0.0 == 0 is True anyway.)
    zeroed = coefs[coefs["Lasso"] == 0].copy()
    zeroed["Meaning of the zero"] = [
        f"no different from the baseline {row['Baseline']}, other features fixed"
        if row["Kind"] == "dummy" else "no effect once the other features are known"
        for _, row in zeroed.iterrows()]
    zeroed = zeroed[["Feature", "Linear regression", "Ridge", "Lasso", "Meaning of the zero"]]

    enet = grid_tables["ElasticNet"].pivot(index="alpha", columns="l1_ratio", values="CV RMSE mean")
    enet.columns = [f"CV RMSE, l1_ratio = {ratio:g}" for ratio in enet.columns]
    enet = enet.reset_index()

    print("\nTask 4: regularisation, 5-fold CV RMSE per penalty strength (training set)")
    for name in ["Ridge", "Lasso"]:
        print(f"\n{name}")
        print(grid_tables[name].drop(columns="Run").to_string(
            index=False, formatters={"alpha": "{:g}".format, "CV RMSE mean": "{:.4f}".format,
                                     "CV RMSE std": "{:.3f}".format}))
    print("\nElasticNet (mean CV RMSE)")
    print(alpha_as_text(enet).to_string(index=False, float_format="{:.4f}".format))
    print(f"\nChosen settings (lowest mean CV RMSE); {n_coefs} coefficients per model")
    print(summary_table.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nLasso sets {len(zeroed)} of {n_coefs} coefficients exactly to zero:")
    print(zeroed.round(3).to_string(index=False))

    for name in ["Ridge", "Lasso"]:
        reporting.write_section(REPORT, f"{name.lower()}_grid",
                                reporting.to_markdown(alpha_as_text(grid_tables[name]), decimals=4))
    reporting.write_section(REPORT, "elasticnet_grid",
                            reporting.to_markdown(alpha_as_text(enet), decimals=4))
    reporting.write_section(REPORT, "regularisation_summary",
                            reporting.to_markdown(summary_table, decimals=4))
    reporting.write_section(REPORT, "lasso_zeros",
                            f"Lasso sets **{len(zeroed)} of {n_coefs}** coefficients exactly to zero.\n\n"
                            + reporting.to_markdown(zeroed, decimals=3))


def tree_ensembles(train: pd.DataFrame, fit_part: pd.DataFrame, validation: pd.DataFrame,
                   freq_counts: dict, log: ExperimentLog):
    """Task 5: a random forest (out-of-bag scoring) and XGBoost (early stopping), both fitted
    on the 80 percent fit part and checked on the ETA validation split; then the forest's five
    most important features by two methods. Tree models keep the full one-hot encoding.
    """
    X_fit, y_fit = eta_models.model_input(fit_part), fit_part[TARGET]
    X_val, y_val = eta_models.model_input(validation), validation[TARGET]

    # (1) Random forest. Each tree is grown on a bootstrap sample of the fit part; the orders a
    # tree never saw ("out of bag") score it, which gives a validation-like R-squared for free.
    forest = features.make_eta_pipeline(RandomForestRegressor(oob_score=True, **RF_PARAMS),
                                         freq_counts, linear=False).fit(X_fit, y_fit)
    oob_r2 = forest.named_steps["model"].oob_score_
    val_pred = forest.predict(X_val)
    forest_val_r2, forest_val_rmse = r2_score(y_val, val_pred), root_mean_squared_error(y_val, val_pred)
    forest_candidate = features.make_eta_pipeline(RandomForestRegressor(**RF_PARAMS), freq_counts,
                                                  linear=False)
    forest_cv = eta_models.cv_rmse(forest_candidate, train)
    forest_run = log.add("RandomForestRegressor", RF_PARAMS, forest_cv.mean(), forest_cv.std(),
                         forest_val_rmse, "task 5: default trees, out-of-bag scoring",
                         pipeline=forest_candidate)

    # (2) XGBoost with early stopping on the ETA validation split. The validation rows must go
    # through the same preprocessing as the fit part, so it is fitted separately first (it is
    # deterministic, so it equals the pipeline's own preprocessing step).
    booster = features.make_eta_pipeline(
        XGBRegressor(early_stopping_rounds=EARLY_STOPPING_ROUNDS, eval_metric="rmse", **XGB_PARAMS),
        freq_counts, linear=False)
    X_val_ready = clone(booster[:-1]).fit(X_fit).transform(X_val)
    booster.fit(X_fit, y_fit, model__eval_set=[(X_val_ready, y_val)], model__verbose=False)
    best_iteration = booster.named_steps["model"].best_iteration
    booster_val_rmse = root_mean_squared_error(y_val, booster.predict(X_val))  # uses the best iteration
    # Cross-validation must not use early stopping (the folds have no validation set), so the
    # CV run fixes the number of trees at what early stopping found.
    xgb_cv_params = {**XGB_PARAMS, "n_estimators": best_iteration + 1}
    booster_candidate = features.make_eta_pipeline(XGBRegressor(**xgb_cv_params), freq_counts,
                                                   linear=False)
    booster_cv = eta_models.cv_rmse(booster_candidate, train)
    booster_run = log.add(
        "XGBRegressor", xgb_cv_params, booster_cv.mean(), booster_cv.std(), booster_val_rmse,
        f"task 5: n_estimators = best iteration + 1 from early stopping on the ETA validation "
        f"split ({EARLY_STOPPING_ROUNDS} rounds); CV without early stopping",
        pipeline=booster_candidate)

    # (3) The forest's five most important features, by two methods, on the same columns.
    names = eta_models.readable_column_names(forest.named_steps["preprocess"])
    impurity = pd.Series(forest.named_steps["model"].feature_importances_, index=names)
    X_val_forest = forest[:-1].transform(X_val)
    permuted = permutation_importance(forest.named_steps["model"], X_val_forest, y_val,
                                      scoring=eta_models.SCORING, n_repeats=10,
                                      random_state=SEED, n_jobs=-1)
    permutation = pd.Series(permuted.importances_mean, index=names)
    top_impurity = impurity.sort_values(ascending=False).head(5)
    top_permutation = permutation.sort_values(ascending=False).head(5)
    importance_table = pd.DataFrame({
        "Rank": range(1, 6),
        "Impurity-based (training data)": top_impurity.index,
        "Share of impurity decrease": top_impurity.to_numpy(),
        "Permutation (ETA validation split)": top_permutation.index,
        "RMSE increase when shuffled (min)": top_permutation.to_numpy(),
    })

    # Features in only one of the two top fives: where does the other method rank them?
    impurity_rank = impurity.rank(ascending=False, method="first").astype(int)
    permutation_rank = permutation.rank(ascending=False, method="first").astype(int)
    only_one = [name for name in list(top_impurity.index) + list(top_permutation.index)
                if (name in top_impurity.index) != (name in top_permutation.index)]
    disagreement_table = pd.DataFrame({
        "Feature": only_one,
        "Impurity rank": [impurity_rank[name] for name in only_one],
        "Share of impurity decrease": [impurity[name] for name in only_one],
        "Permutation rank": [permutation_rank[name] for name in only_one],
        "RMSE increase when shuffled (min)": [permutation[name] for name in only_one],
    })

    forest_table = pd.DataFrame({
        "Measure": ["Out-of-bag R-squared (fit part)", "R-squared on the ETA validation split",
                    "RMSE on the ETA validation split (min)", "5-fold CV RMSE, training set (min)"],
        "Value": [oob_r2, forest_val_r2, forest_val_rmse, forest_cv.mean()],
    })
    booster_table = pd.DataFrame({
        "Measure": ["Best iteration (0-based; trees kept = best iteration + 1)",
                    "RMSE on the ETA validation split at the best iteration (min)",
                    f"5-fold CV RMSE, training set, {best_iteration + 1} trees (min)"],
        "Value": [f"{best_iteration}", f"{booster_val_rmse:.3f}", f"{booster_cv.mean():.3f}"],
    })

    print(f"\nTask 5: random forest ({forest_run}), fitted on the 80% fit part")
    print(forest_table.round(4).to_string(index=False))
    print(f"\nXGBoost ({booster_run}), early stopping on the ETA validation split")
    print(booster_table.to_string(index=False))
    print("\nRandom forest: five most important features by two methods")
    print(importance_table.round(4).to_string(index=False))
    print("Features in only one top five, ranked by both methods (34 columns in all)")
    print(disagreement_table.round(4).to_string(index=False))

    reporting.write_section(REPORT, "forest_oob", reporting.to_markdown(forest_table, decimals=4))
    reporting.write_section(REPORT, "xgb_early_stopping", reporting.to_markdown(booster_table))
    reporting.write_section(
        REPORT, "importances",
        reporting.to_markdown(importance_table, decimals=4)
        + f"\n\nFeatures in only one top five, ranked by both methods ({len(names)} columns in all):"
        + "\n\n" + reporting.to_markdown(disagreement_table, decimals=4))
    # Returned so that its test R-squared can be added as a reporting figure, but only after
    # the final model has been chosen.
    return forest, forest_table


def tune(train: pd.DataFrame, fit_part: pd.DataFrame, validation: pd.DataFrame,
         freq_counts: dict, log: ExperimentLog) -> None:
    """Task 6: an exhaustive grid search for the random forest and a random search of 30 sampled
    settings for XGBoost (decision D5), both by 5-fold CV on the training set. No early
    stopping inside either search. Every setting tried goes into the log.
    """
    X, y = eta_models.model_input(train), train[TARGET]
    searches = [
        ("RandomForestRegressor", RF_TUNING_FIXED, "task 6: grid search",
         GridSearchCV(features.make_eta_pipeline(RandomForestRegressor(**RF_TUNING_FIXED),
                                                 freq_counts, linear=False),
                      RF_GRID, cv=features.CV_FOLDS, scoring=eta_models.SCORING)),
        ("XGBRegressor", XGB_TUNING_FIXED, "task 6: random search",
         RandomizedSearchCV(features.make_eta_pipeline(XGBRegressor(**XGB_TUNING_FIXED),
                                                       freq_counts, linear=False),
                            XGB_SEARCH_SPACE, n_iter=N_RANDOM_SETTINGS, cv=features.CV_FOLDS,
                            scoring=eta_models.SCORING, random_state=SEED)),
    ]
    tables = {}
    for name, fixed, notes, search in searches:
        search.fit(X, y)
        rows = []
        for run in eta_models.search_runs(search, fit_part, validation):
            params = {**{f"model__{key}": value for key, value in fixed.items()}, **run["params"]}
            run_id = log.add(name, params, run["cv_rmse_mean"], run["cv_rmse_std"],
                             run["val_rmse"], notes, pipeline=run["pipeline"])
            row = {"Run": run_id}
            row.update({key.removeprefix("model__"): value for key, value in run["params"].items()})
            row.update({"CV RMSE mean": run["cv_rmse_mean"], "CV RMSE std": run["cv_rmse_std"],
                        "Val RMSE": run["val_rmse"]})
            rows.append(row)
        tables[name] = pd.DataFrame(rows).sort_values("CV RMSE mean").reset_index(drop=True)

    forest_grid, booster_search = tables["RandomForestRegressor"], tables["XGBRegressor"]
    print(f"\nTask 6: random forest, grid search ({len(forest_grid)} settings, 200 trees), "
          "sorted by CV RMSE")
    print(forest_grid.round(4).to_string(index=False))
    print(f"\nXGBoost, random search ({len(booster_search)} sampled settings), sorted by CV RMSE")
    print(booster_search.round(4).to_string(index=False))

    reporting.write_section(REPORT, "forest_grid", reporting.to_markdown(forest_grid, decimals=4))
    reporting.write_section(REPORT, "xgb_random_search",
                            reporting.to_markdown(booster_search, decimals=4))


def choose_and_test(train: pd.DataFrame, test: pd.DataFrame, log: ExperimentLog,
                    baseline_rmse: float):
    """Task 6 (end): choose the final model by the one-standard-error rule (decision D6) using
    CV RMSE only, refit it on the whole training set, and score the test set once (FINAL row).
    """
    choice = eta_models.one_standard_error_choice(log.to_frame(), n_folds=features.CV_FOLDS.n_splits)
    chosen, best = choice["chosen"], choice["best"]

    # Only now is the test set used: once, for the chosen model.
    final = clone(log.pipelines[chosen["run_id"]]).fit(eta_models.model_input(train), train[TARGET])
    predictions = final.predict(eta_models.model_input(test))
    test_rmse = root_mean_squared_error(test[TARGET], predictions)
    test_mae = mean_absolute_error(test[TARGET], predictions)
    test_r2 = r2_score(test[TARGET], predictions)
    log.add_final(chosen["run_id"], test_rmse, test_mae, test_r2,
                  f"chosen from run {chosen['run_id']} by the one-standard-error rule (D6); "
                  "refitted on the whole training set; test set scored once")

    target_rmse = (1 - REQUIRED_REDUCTION) * baseline_rmse
    reduction = 1 - test_rmse / baseline_rmse
    within = choice["within"]
    within_by_family = (within.groupby("model", sort=False)
                        .agg(Runs=("run_id", "size"), Best_run=("run_id", "first"),
                             Best_CV=("cv_rmse_mean", "first"))
                        .reset_index()
                        .rename(columns={"model": "Model family", "Best_run": "Its best run",
                                         "Best_CV": "Its CV RMSE mean",
                                         "Runs": "Runs within one standard error"}))
    rule_table = pd.DataFrame({
        "Step": ["Candidate runs (all logged runs except the baseline)",
                 "Lowest mean CV RMSE",
                 "Its fold standard deviation / sqrt(5) = one standard error",
                 "Threshold: lowest + one standard error",
                 "Chosen: simplest family within the threshold, then lowest CV RMSE"],
        "Value": [f"{choice['n_candidates']}",
                  f"{best['cv_rmse_mean']:.4f} min ({best['run_id']}, {best['model']})",
                  f"{best['cv_rmse_std']:.4f} / {np.sqrt(features.CV_FOLDS.n_splits):.3f} = "
                  f"{choice['standard_error']:.4f} min",
                  f"{choice['threshold']:.4f} min",
                  f"{chosen['run_id']}: {chosen['model']} {chosen['params_json']} "
                  f"(CV RMSE {chosen['cv_rmse_mean']:.4f} min)"],
    })
    final_table = pd.DataFrame({
        "Measure": ["Model (run)", "CV RMSE mean / std (training set, min)",
                    "Val RMSE (fit on the 80% part, min)", "Test RMSE (min)", "Test MAE (min)",
                    "Test R-squared", "Baseline test RMSE (min)",
                    "Reduction vs baseline", "Target: test RMSE at most (min)", "Target met"],
        "Value": [f"{chosen['model']} ({chosen['run_id']})",
                  f"{chosen['cv_rmse_mean']:.3f} / {chosen['cv_rmse_std']:.3f}",
                  f"{chosen['val_rmse']:.3f}", f"{test_rmse:.3f}", f"{test_mae:.3f}",
                  f"{test_r2:.3f}", f"{baseline_rmse:.3f}", f"{reduction:.1%}",
                  f"{target_rmse:.3f}", "yes" if test_rmse <= target_rmse else "no"],
    })

    print("\nTask 6: choosing the final model (decision D6, CV RMSE only)")
    print(rule_table.to_string(index=False))
    print(within_by_family.round(4).to_string(index=False))
    print("\nFINAL: the chosen model, refitted on the whole training set, scored once on the test set")
    print(final_table.to_string(index=False))

    reporting.write_section(REPORT, "selection_rule", reporting.to_markdown(rule_table)
                            + "\n\n" + reporting.to_markdown(within_by_family, decimals=4))
    reporting.write_section(REPORT, "final_result", reporting.to_markdown(final_table))
    return final


def report_forest_test_r2(forest, forest_table: pd.DataFrame, test: pd.DataFrame) -> None:
    """Task 5 reporting figure, added only after the final model was chosen: the task 5 random
    forest's R-squared on the test set. It chooses nothing and is not in the experiment log."""
    test_r2 = r2_score(test[TARGET], forest.predict(eta_models.model_input(test)))
    table = pd.concat([forest_table, pd.DataFrame({
        "Measure": ["R-squared on the test set (reporting figure only)"], "Value": [test_r2]})],
        ignore_index=True)
    print(f"\nTask 5 reporting figure: random forest test R-squared {test_r2:.4f}")
    reporting.write_section(REPORT, "forest_oob", reporting.to_markdown(table, decimals=4))


def analyse_residuals(final, test: pd.DataFrame) -> None:
    """Task 7: errors of the final model on the test set, overall, by city and by distance band
    (decision D7). Residual = actual - estimate, so a positive residual means the order arrived
    later than the estimate shown. This only describes the chosen model; nothing is chosen here.
    """
    actual = test[TARGET].to_numpy()
    predicted = final.predict(eta_models.model_input(test))
    residual = actual - predicted

    summary = pd.DataFrame({
        "Measure": ["Test orders", "Mean residual (min)", "Residual std (min)", "RMSE (min)",
                    "MAE (min)", f"Orders within {CLOSE_MINUTES} minutes of the estimate",
                    f"Orders more than {LATE_MINUTES} minutes later than the estimate",
                    f"Orders more than {LATE_MINUTES} minutes earlier than the estimate"],
        "Value": [f"{len(residual):,}", f"{residual.mean():.3f}", f"{residual.std(ddof=1):.3f}",
                  f"{np.sqrt(np.mean(residual ** 2)):.3f}", f"{np.mean(np.abs(residual)):.3f}",
                  f"{np.mean(np.abs(residual) <= CLOSE_MINUTES):.1%}",
                  f"{np.mean(residual > LATE_MINUTES):.1%}",
                  f"{np.mean(residual < -LATE_MINUTES):.1%}"],
    })

    by_city = (eta_models.errors_by_segment(actual, predicted, test["city"].fillna("city missing"))
               .sort_values("RMSE (min)", ascending=False))

    bands = (pd.cut(test["distance_km"], ERROR_BAND_EDGES, labels=ERROR_BAND_LABELS, right=False)
             .astype(object).fillna(MISSING_DISTANCE))
    by_distance = eta_models.errors_by_segment(actual, predicted, bands,
                                               order=ERROR_BAND_LABELS + [MISSING_DISTANCE])
    assert by_distance["Orders"].sum() == len(test), "every test order sits in exactly one row"
    preprocess = final.named_steps["preprocess"]
    numeric_columns = list(preprocess.transformers_[0][2])
    fill_km = preprocess.named_transformers_["numeric"][0].statistics_[
        numeric_columns.index("distance_km")]

    # Does the spread widen with distance? Residual std band by band, and the Brown-Forsythe
    # test (Levene's test centred on the median), whose null hypothesis is equal spread.
    in_band = [residual[(bands == label).to_numpy()] for label in ERROR_BAND_LABELS]
    statistic, p_value = levene(*in_band, center="median")
    stds = [part.std(ddof=1) for part in in_band]
    spread = pd.DataFrame({
        "Measure": ["Residual std: short / medium / long (min)",
                    "Std rises from each band to the next",
                    "Brown-Forsythe test of equal spread across the 3 bands: statistic",
                    "Brown-Forsythe p-value"],
        "Value": [" / ".join(f"{s:.3f}" for s in stds),
                  "yes" if all(b > a for a, b in zip(stds, stds[1:])) else "no",
                  f"{statistic:.3f}", f"{p_value:.3g}"],
    })

    print("\nTask 7: errors of the final model on the test set (residual = actual - estimate)")
    print(summary.to_string(index=False))
    print("\nBy city:")
    print(by_city.round(3).to_string(index=False))
    print(f"\nBy distance (decision D7); a missing distance is filled with {fill_km:.2f} km:")
    print(by_distance.round(3).to_string(index=False))
    print("\nDoes the spread widen with distance?")
    print(spread.to_string(index=False))

    reporting.write_section(REPORT, "residual_summary", reporting.to_markdown(summary))
    reporting.write_section(REPORT, "errors_by_city", reporting.to_markdown(by_city, decimals=3))
    reporting.write_section(
        REPORT, "errors_by_distance",
        reporting.to_markdown(by_distance, decimals=3)
        + f"\n\nThe pipeline fills a missing distance with the training median, {fill_km:.2f} km.")
    reporting.write_section(REPORT, "spread_test", reporting.to_markdown(spread))


def save_and_check_model(final, test: pd.DataFrame) -> int:
    """Task 8: save the final pipeline, record its size and SHA-256, then reload it from disk and
    predict 5 test orders. Returns the file size in bytes.

    Never load a model file from an untrusted source: a joblib file is a pickle, and loading a
    pickle can run any code it contains. The file loaded below is the one written just above.
    """
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    compression = "none (the file is already under the limit)"
    if MODEL_PATH.stat().st_size > MAX_MODEL_BYTES:
        joblib.dump(final, MODEL_PATH, compress=3)
        compression = "compress=3"
    size = MODEL_PATH.stat().st_size
    assert size <= MAX_MODEL_BYTES, f"{MODEL_PATH} is over 25 MB even with compress=3"
    digest = file_sha256(MODEL_PATH)

    reloaded = joblib.load(MODEL_PATH)
    rows = test.head(5)
    from_file = reloaded.predict(eta_models.model_input(rows))
    in_memory = final.predict(eta_models.model_input(rows))
    assert np.array_equal(from_file, in_memory), "the reloaded model must predict like the fitted one"

    saved = pd.DataFrame({
        "Item": ["File", "Contents", "Size", "Compression", "SHA-256", "Saved with"],
        "Value": [MODEL_PATH.as_posix(),
                  "the whole fitted pipeline: build_features (carrying the training restaurant "
                  "counts), preprocessing and " + type(final.named_steps["model"]).__name__,
                  f"{size:,} bytes ({size / 1024:.1f} KB); limit 25 MB",
                  compression, f"`{digest}`",
                  f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
                  f"joblib {joblib.__version__}, NumPy {np.__version__}, pandas {pd.__version__}"],
    })
    check = pd.DataFrame({
        "order_id": rows["order_id"].to_numpy(), "city": rows["city"].to_numpy(),
        "distance_km": rows["distance_km"].to_numpy(), "weather": rows["weather"].to_numpy(),
        "Actual (min)": rows[TARGET].to_numpy(), "Predicted by the reloaded file (min)": from_file,
    })

    print(f"\nTask 8: saved the final pipeline to {MODEL_PATH.as_posix()}")
    print(saved.to_string(index=False))
    print("\nReloaded from disk, first 5 rows of data/test.csv "
          "(identical to the in-memory model's predictions):")
    print(check.round(3).to_string(index=False))
    print("Warning: never load a model file from an untrusted source; a joblib file is a pickle "
          "and can run code when loaded.")

    reporting.write_section(REPORT, "saved_model", reporting.to_markdown(saved))
    reporting.write_section(
        REPORT, "reload_check",
        reporting.to_markdown(check, decimals=2)
        + "\n\nThe reloaded file's predictions are identical to those of the fitted model in memory.")
    return size


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    fit_part, validation = features.eta_validation_split(train)
    log = ExperimentLog(TRAIN_PATH)
    print(f"data_version (SHA-256 of {TRAIN_PATH}): {log.data_version}\n")

    baseline_rmse = frame_problem(train, test)       # task 1
    show_validation_split(train)                     # used by tasks 5 and 6
    freq_counts = engineer_features(train, test)     # task 2
    check_design_rank(train, freq_counts)            # task 2
    compare_feature_options(train, freq_counts)      # evidence for decision D3
    linear_and_knn(train, fit_part, validation, freq_counts, log)   # task 3
    regularised_models(train, fit_part, validation, freq_counts, log)  # task 4
    forest, forest_table = tree_ensembles(train, fit_part, validation, freq_counts, log)  # task 5
    tune(train, fit_part, validation, freq_counts, log)                # task 6
    # Every choice is made above, without the test set. From here on the test set is used.
    final = choose_and_test(train, test, log, baseline_rmse)          # task 6: FINAL row
    report_forest_test_r2(forest, forest_table, test)                  # task 5 reporting figure
    analyse_residuals(final, test)                                     # task 7
    size = save_and_check_model(final, test)                           # task 8

    log_table = log.write(LOG_PATH)
    n_runs = int((log_table["run_id"] != "FINAL").sum())
    print(f"\nExperiment log: {n_runs} runs and the FINAL row written to {LOG_PATH}")
    result = log_table.loc[log_table["run_id"] == "FINAL"].iloc[0]
    print(f"FINAL: {result['model']}, test RMSE {result['test_rmse']:.3f} min "
          f"({1 - result['test_rmse'] / baseline_rmse:.1%} below the baseline); "
          f"saved to {MODEL_PATH.as_posix()} ({size:,} bytes)")


if __name__ == "__main__":
    main()
