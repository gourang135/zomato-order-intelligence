"""Part B, Stage 2: the cancellation-risk classifier.

Run from the repository root:
    PYTHONPATH=. python scripts/partB_cancel_risk.py

Reads data/train.csv and data/test.csv (the Part A split, stratified on cancelled). Writes the
generated tables of reports/partB_cancel_risk.md, the threshold (models/cancel_threshold.json), the
cost of every threshold tried (experiments/cancel_threshold_sweep.csv) and the final pipeline
(models/cancel_pipeline.joblib).

Protocol: the test set never chooses anything. Every choice (the approach, the tree's pruning,
the threshold) is made on the training set; the test set only reports figures.
"""
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate

from src import cancel_models, eta_models, features, reporting
from src.cancel_models import CV_FOLDS, EXTRA_FEATURES, LEAKY_COLUMNS, TARGET
from src.experiment_log import file_sha256

SEED = 42
REPORT = "reports/partB_cancel_risk.md"
TRAIN_PATH, TEST_PATH = "data/train.csv", "data/test.csv"
MODEL_PATH = Path("models/cancel_pipeline.joblib")
MAX_MODEL_BYTES = 25 * 1024 * 1024  # task 8: the saved model must stay under 25 MB
THRESHOLD_PATH = Path("models/cancel_threshold.json")
SWEEP_PATH = Path("experiments/cancel_threshold_sweep.csv")
METRICS = {"Precision": "precision", "Recall": "recall", "F1": "f1",
           "PR-AUC": "average_precision", "ROC-AUC": "roc_auc"}  # report name: scikit-learn name
# Task 5, decision D9: two ways to prune a tree, 35 settings each.
PRUNING_A = {"model__max_depth": [2, 3, 4, 5, 6, 8, 10],
             "model__min_samples_leaf": [10, 20, 50, 100, 200]}
PRUNING_B = {"model__ccp_alpha": [0.0, *np.logspace(-5, -2, 34).round(7).tolist()]}
MAX_RULE_DEPTH = 4    # the brief: the printed rules are at most 4 levels deep
THRESHOLDS = np.linspace(0.05, 0.95, 91).round(2)  # task 6: 0.05 to 0.95 in steps of 0.01
COST = "Cost per 1,000 orders (INR)"
SHAP_MODEL = "(e) XGBoost, scale_pos_weight"  # task 7: the tree-based model to explain
SHAP_TOLERANCE = 1e-4
NORMAL_MAX_ITEMS = 6  # decision D10: a normal basket has 1 to 6 items, a giant one 25 or more
EXAMPLE_FPR = 0.10    # task 1: the false-positive rate used to show why ROC-AUC flatters

np.random.seed(SEED)


def no_skill_figures(y: pd.Series, y_train: pd.Series) -> dict:
    """Scores on the labels y of two classifiers that use no features, fitted on y_train.

    "Never cancelled" predicts the majority class (0) for every order. The no-skill classifier
    gives every order the same probability, so it cannot rank a risky order above a safe one.
    """
    no_features, no_features_train = np.zeros((len(y), 1)), np.zeros((len(y_train), 1))

    never = DummyClassifier(strategy="most_frequent").fit(no_features_train, y_train)
    predictions = never.predict(no_features)
    no_skill = DummyClassifier(strategy="prior").fit(no_features_train, y_train)
    probabilities = no_skill.predict_proba(no_features)[:, 1]  # column 1 = P(cancelled)

    figures = {
        '"Never cancelled": accuracy': accuracy_score(y, predictions),
        '"Never cancelled": recall (share of cancellations caught)': recall_score(y, predictions),
        "No-skill classifier: precision-recall AUC": average_precision_score(y, probabilities),
        "No-skill classifier: ROC-AUC": roc_auc_score(y, probabilities),
    }
    # Both follow from the positive rate alone, so they can be checked without any model.
    assert np.isclose(figures['"Never cancelled": accuracy'], 1 - y.mean())
    assert np.isclose(figures["No-skill classifier: precision-recall AUC"], y.mean())
    return figures


def frame_problem(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Task 1: class counts, and the scores a model gets without learning anything."""
    sets = {"Training": train[TARGET], "Test": test[TARGET]}
    for y in sets.values():
        assert y.isin([0, 1]).all(), "cancelled must be 0 or 1 in every row"

    counts = pd.DataFrame([
        {"Set": name, "Orders": len(y), "Cancelled (positive)": int(y.sum()),
         "Completed (negative)": int((y == 0).sum()), "Positive rate": y.mean(),
         "Completed per cancelled": (y == 0).sum() / y.sum()}
        for name, y in sets.items()
    ])
    no_skill = pd.DataFrame({name: no_skill_figures(y, train[TARGET]) for name, y in sets.items()})
    no_skill = no_skill.rename(columns=lambda name: f"{name} set").rename_axis("Figure").reset_index()

    # Why ROC-AUC flatters: an imaginary, very good model on the test set. Its ROC curve passes
    # through (false-positive rate 0.10, recall 1), so its ROC-AUC is at least 0.90.
    positives, negatives = int(test[TARGET].sum()), int((test[TARGET] == 0).sum())
    false_flags = round(EXAMPLE_FPR * negatives)
    precision = positives / (positives + false_flags)
    example = (
        f"Imaginary model on the test set: it catches all {positives} cancelled orders and wrongly "
        f"flags {EXAMPLE_FPR:.0%} of the {negatives:,} completed ones. ROC-AUC: at least "
        f"{1 - EXAMPLE_FPR:.2f}. False flags: {false_flags}. Precision: {positives} / "
        f"({positives} + {false_flags}) = {precision:.2f}, so {1 - precision:.0%} of its flags "
        "are wrong.")

    print("Task 1: class counts (positive class: cancelled = 1)")
    print(counts.round(4).to_string(index=False))
    print("\nScores without learning anything")
    print(no_skill.round(4).to_string(index=False))
    print("Check: accuracy = 1 - positive rate, and no-skill PR-AUC = positive rate: OK")
    print(f"\n{example}")

    reporting.write_section(REPORT, "class_counts", reporting.to_markdown(counts))
    reporting.write_section(REPORT, "no_skill", reporting.to_markdown(no_skill))
    reporting.write_section(REPORT, "roc_example", example)


def audit_leakage(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict) -> None:
    """Task 2: what the two leaky columns do to the test score, and the Stage 2 register."""
    y_train, y_test = train[TARGET], test[TARGET]

    # How the leaky columns differ between completed and cancelled training orders.
    leak_table = pd.DataFrame([
        {"Training orders": label, "Orders": int(mask.sum()),
         "Refund issued": int(train.loc[mask, "refund_issued"].sum()),
         "Share refunded": train.loc[mask, "refund_issued"].mean(),
         "Mean delivery_time_min": train.loc[mask, "delivery_time_min"].mean()}
        for label, mask in [("Completed", y_train == 0), ("Cancelled", y_train == 1)]
    ])

    # Plain logistic regression with and without the leaky columns: test-set reporting figures.
    variants = [
        ("Leaky: refund_issued and delivery_time_min added", LEAKY_COLUMNS),
        ("Only refund_issued added", ["refund_issued"]),
        ("Only delivery_time_min added", ["delivery_time_min"]),
        ("Leak-free feature set", []),
    ]
    rows = []
    for label, leaks in variants:
        extra = (*EXTRA_FEATURES, *leaks)
        pipeline = cancel_models.make_cancel_pipeline(LogisticRegression(), freq_counts,
                                                      linear=True, extra=extra)
        pipeline.fit(cancel_models.model_input(train, extra), y_train)
        risk = pipeline.predict_proba(cancel_models.model_input(test, extra))[:, 1]
        rows.append({"Logistic regression": label, "Test ROC-AUC": roc_auc_score(y_test, risk),
                     "Test PR-AUC": average_precision_score(y_test, risk)})
    demo = pd.DataFrame(rows)

    # From here on no model may receive a leaky column or the target.
    assert not set(cancel_models.INPUT_COLUMNS) & {*LEAKY_COLUMNS, TARGET}
    register = pd.DataFrame(cancel_models.LEAKAGE_REGISTER,
                            columns=["Column", "Source", "Status", "Reason"])

    print("\nTask 2: the leaky columns in the training set")
    print(leak_table.round(4).to_string(index=False))
    print("\nPlain logistic regression with and without them (test set, reporting figures)")
    print(demo.round(4).to_string(index=False))
    print("\nStage 2 leakage register: status of every column")
    for status, columns in register.groupby("Status")["Column"]:
        print(f"  {status}: {', '.join(columns)}")

    reporting.write_section(REPORT, "leaky_columns", reporting.to_markdown(leak_table))
    reporting.write_section(REPORT, "leakage_demo", reporting.to_markdown(demo))
    reporting.write_section(REPORT, "leakage_register", reporting.to_markdown(register))


def compare_availability_options(train: pd.DataFrame, freq_counts: dict) -> None:
    """Evidence for decision D8: what rider_load and prep_time_min are worth, by cross-validation
    on the training set only. D8 was made before D10, so order_value_inr is not capped here."""
    rows = []
    for label, extra in [("A: neither column", ()), ("B (chosen): add rider_load", EXTRA_FEATURES),
                         ("C: add rider_load and prep_time_min", ("rider_load", "prep_time_min"))]:
        pipeline = cancel_models.make_cancel_pipeline(LogisticRegression(), freq_counts,
                                                      linear=True, extra=extra, cap=False)
        # cross_validate calls each held-out fold's score "test_..."; it is not the test set.
        scores = cross_validate(pipeline, cancel_models.model_input(train, extra), train[TARGET],
                                cv=CV_FOLDS, scoring=["average_precision", "roc_auc"])
        rows.append({"Option": label, "CV PR-AUC mean": scores["test_average_precision"].mean(),
                     "CV PR-AUC std": scores["test_average_precision"].std(),
                     "CV ROC-AUC mean": scores["test_roc_auc"].mean()})
    table = pd.DataFrame(rows)
    no_skill = train[TARGET].mean()  # the PR-AUC of guessing: the positive rate (task 1)
    table["Times no-skill"] = table["CV PR-AUC mean"] / no_skill
    loads = train.groupby(TARGET)["rider_load"].mean()

    print("\nDecision D8 evidence: logistic regression, stratified 5-fold CV, training set")
    print(table.round(4).to_string(index=False))
    note = (f"Times no-skill = CV PR-AUC mean / {no_skill:.4f}, the no-skill PR-AUC of the training "
            f"set. Mean rider_load in the training set: {loads[1]:.2f} for cancelled orders, "
            f"{loads[0]:.2f} for completed ones.")
    print(note)
    reporting.write_section(REPORT, "availability_options", reporting.to_markdown(table) + "\n\n" + note)


def compare_value_cap(train: pd.DataFrame, freq_counts: dict) -> None:
    """Evidence for decision D10: what capping order_value_inr does to logistic regression.

    Training set only.
    """
    X, y = cancel_models.model_input(train), train[TARGET]

    # Cancellation rate of normal orders by quarter of order value, and of giant orders.
    giant = train["items"] > NORMAL_MAX_ITEMS
    quarters = pd.qcut(train.loc[~giant, "order_value_inr"], 4,
                       labels=["cheapest quarter", "second quarter", "third quarter",
                               "most expensive quarter"])
    group = quarters.astype(object).reindex(train.index).fillna("giant")
    rows_of = {f"Up to {NORMAL_MAX_ITEMS} items, {label}": group == label
               for label in quarters.cat.categories}
    rows_of[f"Up to {NORMAL_MAX_ITEMS} items, all"] = ~giant
    rows_of[f"More than {NORMAL_MAX_ITEMS} items"] = giant
    groups = pd.DataFrame([
        {"Training orders": label, "Orders": int(mask.sum()),
         "Mean order value (INR)": train.loc[mask, "order_value_inr"].mean(),
         "Cancellation rate": y[mask].mean()}
        for label, mask in rows_of.items()
    ])

    # The same comparison between orders with the same number of items, so that a difference
    # cannot come from the number of items: cheaper half against more expensive half.
    normal = train[~giant]
    median = normal.groupby("items")["order_value_inr"].transform("median")
    half = np.where(normal["order_value_inr"] > median, "expensive", "cheaper")
    rates = normal.groupby(["items", half])[TARGET].mean().unstack()
    same_items = pd.DataFrame({
        "Items in the order": rates.index.astype(str),
        "Orders": normal["items"].value_counts()[rates.index].to_numpy(),
        "Cheaper half: cancellation rate": rates["cheaper"].to_numpy(),
        "More expensive half: cancellation rate": rates["expensive"].to_numpy()})
    overall = normal.groupby(half)[TARGET].mean()
    higher = int((rates["expensive"] > rates["cheaper"]).sum())
    proof = (f"The more expensive half is cancelled more often in {higher} of the {len(rates)} groups "
             f"({overall['expensive']:.1%} against {overall['cheaper']:.1%} overall).")

    rows = []
    for label, cap in [("As it is", False), ("Capped (chosen)", True)]:
        pipeline = cancel_models.make_cancel_pipeline(LogisticRegression(), freq_counts,
                                                      linear=True, cap=cap)
        folds = cross_validate(pipeline, X, y, cv=CV_FOLDS, scoring="average_precision")["test_score"]
        pipeline.fit(X, y)
        names = eta_models.readable_column_names(pipeline.named_steps["preprocess"])
        slope = pipeline.named_steps["model"].coef_[0][names.index("order_value_inr")]
        rows.append({"Order value": label, "CV PR-AUC mean": folds.mean(), "CV PR-AUC std": folds.std(),
                     "PR-AUC of each fold": ", ".join(f"{score:.3f}" for score in folds),
                     "Coefficient of order value": f"{slope:+.3f}"})
    table = pd.DataFrame(rows)
    fence = pipeline.named_steps["cap_value"].cap_  # the capped pipeline was fitted last
    note = (f"The cap learned on the whole training set is INR {fence:,.0f}, Part A's upper outlier "
            "fence.")

    print("\nDecision D10 evidence: order value and cancellations in the training set")
    print(groups.round(4).to_string(index=False))
    print("\nOrders with the same number of items (up to 6), split at their median order value")
    print(same_items.round(4).to_string(index=False))
    print(proof)
    print("\nLogistic regression with and without the cap, stratified 5-fold CV, training set")
    print(table.round(4).to_string(index=False))
    print(note)
    reporting.write_section(REPORT, "value_groups", reporting.to_markdown(groups))
    reporting.write_section(REPORT, "value_same_items",
                            reporting.to_markdown(same_items) + "\n\n" + proof)
    reporting.write_section(REPORT, "value_cap", reporting.to_markdown(table) + "\n\n" + note)


def fit_logistic_regressions(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict) -> None:
    """Task 3: logistic regression with default settings, then with class weights.

    Both are fitted on the training set and scored on the test set at the default 0.5 threshold
    (reporting figures: nothing is chosen from them).
    """
    y_train, y_test = train[TARGET], test[TARGET]
    models = {"Default": LogisticRegression(),
              "Class weights": LogisticRegression(class_weight="balanced")}
    matrix_rows, score_rows, check_rows, risks = [], [], [], {}

    for name, model in models.items():
        pipeline = cancel_models.make_cancel_pipeline(model, freq_counts, linear=True)
        pipeline.fit(cancel_models.model_input(train), y_train)
        risk = pipeline.predict_proba(cancel_models.model_input(test))[:, 1]  # P(cancelled)
        predicted = pipeline.predict(cancel_models.model_input(test))         # class 0 or 1
        # The class is nothing more than the probability cut at 0.5.
        assert np.array_equal(predicted, (risk > 0.5).astype(int))
        risks[name] = risk

        cells = cancel_models.confusion_cells(y_test, predicted)
        tn, fp, fn, tp = cells["TN"], cells["FP"], cells["FN"], cells["TP"]
        matrix_rows += [
            {"Model": name, "Actual": "Completed", "Predicted completed": f"{tn:,} (TN)",
             "Predicted cancelled": f"{fp:,} (FP)"},
            {"Model": name, "Actual": "Cancelled", "Predicted completed": f"{fn:,} (FN)",
             "Predicted cancelled": f"{tp:,} (TP)"},
        ]

        by_hand = cancel_models.scores_by_hand(cells)
        library = {"Precision": precision_score(y_test, predicted),
                   "Recall": recall_score(y_test, predicted), "F1": f1_score(y_test, predicted)}
        formulas = {"Precision": f"TP / (TP + FP) = {tp} / ({tp} + {fp})",
                    "Recall": f"TP / (TP + FN) = {tp} / ({tp} + {fn})",
                    "F1": "2 x precision x recall / (precision + recall)"}
        for metric in by_hand:
            assert abs(by_hand[metric] - library[metric]) < 1e-12, f"{name}: {metric} differs"
            check_rows.append({"Model": name, "Metric": metric, "Formula": formulas[metric],
                               "By hand": by_hand[metric], "scikit-learn": library[metric]})

        score_rows.append({"Model": name, "Orders flagged": tp + fp, **by_hand,
                           "PR-AUC": average_precision_score(y_test, risk),
                           "ROC-AUC": roc_auc_score(y_test, risk),
                           "Mean predicted risk": risk.mean()})

    matrices, scores = pd.DataFrame(matrix_rows), pd.DataFrame(score_rows)
    check = pd.DataFrame(check_rows)

    # Class vs probability: five test orders, from the lowest to the highest default risk.
    ranked = np.argsort(risks["Default"], kind="stable")
    places = {"lowest risk": 0, "middle": 0.5, "top 10%": 0.9, "top 1%": 0.99, "highest risk": 1}
    rows = [ranked[round(share * (len(ranked) - 1))] for share in places.values()]
    five = pd.DataFrame({"order_id": test["order_id"].iloc[rows].astype(str).to_numpy(),
                         "Place in the risk ranking": list(places),
                         "Actual class": y_test.iloc[rows].to_numpy()})
    for name, risk in risks.items():
        five[f"{name}: probability"] = risk[rows]
        five[f"{name}: class"] = (risk[rows] > 0.5).astype(int)

    weights = len(y_train) / (2 * y_train.value_counts())  # scikit-learn's "balanced" formula
    note = (f"Class weights: {weights[1]:.3f} for a cancelled order and {weights[0]:.3f} for a "
            f"completed one, so one cancelled order counts as much as "
            f"{weights[1] / weights[0]:.1f} completed ones.")

    print("\nTask 3: logistic regression, confusion matrices (test set, threshold 0.5)")
    print(matrices.to_string(index=False))
    print("\nScores (test set, threshold 0.5)")
    print(scores.round(4).to_string(index=False))
    print(note)
    print("\nPrecision, recall and F1 by hand vs scikit-learn")
    print(check.round(4).to_string(index=False))
    print("All six hand-computed values equal scikit-learn's: OK")
    print("\nClass vs probability for five test orders")
    print(five.round(4).to_string(index=False))

    reporting.write_section(REPORT, "lr_matrices", reporting.to_markdown(matrices))
    reporting.write_section(REPORT, "lr_scores", reporting.to_markdown(scores) + "\n\n" + note)
    reporting.write_section(
        REPORT, "lr_hand_check",
        reporting.to_markdown(check) + "\n\nAll six hand-computed values equal scikit-learn's.")
    reporting.write_section(REPORT, "lr_five_orders", reporting.to_markdown(five))


def compare_approaches(train: pd.DataFrame, freq_counts: dict) -> str:
    """Task 4: five approaches, stratified 5-fold CV on the training set, the same folds for all.

    Returns the name of the approach with the highest mean CV PR-AUC.
    """
    X, y = cancel_models.model_input(train), train[TARGET]
    rows, smote_rows = [], []
    for name, pipeline in cancel_models.candidate_pipelines(freq_counts, y).items():
        # cross_validate calls each held-out fold's score "test_..."; it is not the test set.
        result = cross_validate(pipeline, X, y, cv=CV_FOLDS, scoring=METRICS,
                                return_train_score=True, return_estimator=True)
        rows.append({"Approach": name,
                     **{metric: result[f"test_{metric}"].mean() for metric in METRICS},
                     "PR-AUC std": result["test_PR-AUC"].std(),
                     "PR-AUC on its own training folds": result["train_PR-AUC"].mean()})

        # Evidence that SMOTE adds rows to the training folds only.
        if "sampler" in pipeline.named_steps:
            folds = zip(CV_FOLDS.split(X, y), result["estimator"])
            for number, ((fit_rows, held_out), fitted) in enumerate(folds, start=1):
                added = int(fitted.named_steps["sampler"].sampling_strategy_[1])
                fit_cancelled = int(y.iloc[fit_rows].sum())
                predictions = len(fitted.predict(X.iloc[held_out]))
                assert fit_cancelled + added == len(fit_rows) - fit_cancelled  # now balanced
                assert predictions == len(held_out)                            # nothing added
                smote_rows.append({
                    "Fold": number, "Training folds: orders": len(fit_rows),
                    "of which cancelled": fit_cancelled, "Artificial cancelled orders added": added,
                    "Held-out fold: orders": len(held_out), "Predictions made": predictions})

    table, smote = pd.DataFrame(rows), pd.DataFrame(smote_rows)
    ranking = table.sort_values("PR-AUC", ascending=False)
    best, second = ranking.iloc[0], ranking.iloc[1]
    gap = best["PR-AUC"] - second["PR-AUC"]
    near_tie = gap < best["PR-AUC std"]
    verdict = (
        f"Chosen: **{best['Approach']}**, with the highest mean CV PR-AUC ({best['PR-AUC']:.4f}). "
        f"Second: {second['Approach']} ({second['PR-AUC']:.4f}). The gap of {gap:.4f} is "
        f"{'smaller' if near_tie else 'larger'} than one fold standard deviation "
        f"({best['PR-AUC std']:.4f})" + (", so this is a near-tie." if near_tie else "."))

    print("\nTask 4: five approaches, stratified 5-fold CV on the training set (threshold 0.5)")
    print(table.round(4).to_string(index=False))
    print(verdict.replace("**", ""))
    print("\nSMOTE inside the folds (sampler step of the imblearn pipeline)")
    print(smote.to_string(index=False))
    print("Artificial orders only in the training folds, none in any held-out fold: OK")

    reporting.write_section(REPORT, "approaches", reporting.to_markdown(table) + "\n\n" + verdict)
    reporting.write_section(REPORT, "smote_folds", reporting.to_markdown(smote))
    return best["Approach"]


def choose_pruning(train: pd.DataFrame, freq_counts: dict) -> dict:
    """Decision D9: cross-validate both ways of pruning; the higher mean CV PR-AUC wins.

    Training set only, with the folds of task 4. Returns the settings of the pruned tree.
    """
    X, y = cancel_models.model_input(train), train[TARGET]
    results = {}
    for option, grid in [("A", PRUNING_A), ("B", PRUNING_B)]:
        search = GridSearchCV(cancel_models.make_tree_pipeline(freq_counts), grid, cv=CV_FOLDS,
                              scoring=METRICS["PR-AUC"], n_jobs=-1).fit(X, y)
        results[option] = pd.DataFrame(search.cv_results_).sort_values(
            "mean_test_score", ascending=False, kind="stable")

    best_a, best_b = results["A"].iloc[0], results["B"].iloc[0]
    assert best_a["mean_test_score"] > best_b["mean_test_score"], "decision D9 expects A to win"
    # The brief wants rules at most 4 levels deep, so the tree used is A's best within 4 levels.
    short = results["A"][results["A"]["param_model__max_depth"] <= MAX_RULE_DEPTH].iloc[0]

    def describe(row: pd.Series) -> str:
        return ", ".join(f"{key.removeprefix('model__')} = {value:g}"
                         for key, value in row["params"].items())

    table = pd.DataFrame([
        {"Pruning": label, "Best setting": describe(row), "CV PR-AUC mean": row["mean_test_score"],
         "CV PR-AUC std": row["std_test_score"]}
        for label, row in [
            ("A: limit depth and leaf size", best_a),
            ("B: cost-complexity pruning", best_b),
            (f"Used: A with at most {MAX_RULE_DEPTH} levels", short)]
    ])
    print("\nTask 5, decision D9: two ways to prune, stratified 5-fold CV on the training set")
    print(table.round(4).to_string(index=False))
    reporting.write_section(REPORT, "pruning_options", reporting.to_markdown(table))
    return {key.removeprefix("model__"): value for key, value in short["params"].items()}


def compare_trees(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict,
                  settings: dict) -> None:
    """Task 5: an unlimited tree against the pruned one, the root's Gini impurity and the rules."""
    X_train, X_test = cancel_models.model_input(train), cancel_models.model_input(test)
    y_train, y_test = train[TARGET], test[TARGET]

    # Gini impurity of the root, by hand: 1 minus the sum of the squared class proportions.
    proportions = y_train.value_counts(normalize=True)
    gini = 1 - (proportions ** 2).sum()

    rows = []
    for label, tree_settings in [("No limit", {}), ("Pruned", settings)]:
        pipeline = cancel_models.make_tree_pipeline(freq_counts, **tree_settings).fit(X_train, y_train)
        tree = pipeline.named_steps["model"]
        assert abs(gini - tree.tree_.impurity[0]) < 1e-9, "root Gini impurity differs"
        train_auc = average_precision_score(y_train, pipeline.predict_proba(X_train)[:, 1])
        test_auc = average_precision_score(y_test, pipeline.predict_proba(X_test)[:, 1])
        rows.append({"Tree": label, "Levels": tree.get_depth(), "Leaves": tree.get_n_leaves(),
                     "Training PR-AUC": train_auc, "Test PR-AUC": test_auc,
                     "Gap (training - test)": train_auc - test_auc})
    table = pd.DataFrame(rows)
    # pipeline and tree are now the pruned ones.
    names = eta_models.readable_column_names(pipeline.named_steps["preprocess"])
    rules = cancel_models.tree_rules(tree, names)
    assert tree.get_depth() <= MAX_RULE_DEPTH

    gini_text = (f"Root Gini impurity by hand: 1 - ({proportions[0]:.4f}^2 + {proportions[1]:.4f}^2) "
                 f"= {gini:.10f}. scikit-learn: {tree.tree_.impurity[0]:.10f}. They agree to within "
                 "1e-9.")
    print("\nTask 5: unlimited vs pruned decision tree (test figures are reported only)")
    print(table.round(4).to_string(index=False))
    print(gini_text)
    print(f"\nRules of the pruned tree\n{rules}")

    reporting.write_section(REPORT, "tree_scores", reporting.to_markdown(table))
    reporting.write_section(REPORT, "root_gini", gini_text)
    reporting.write_section(REPORT, "tree_rules", f"```text\n{rules}\n```")


def tune_threshold(train: pd.DataFrame, freq_counts: dict, chosen: str) -> float:
    """Task 6: the threshold with the lowest expected cost, on out-of-fold probabilities.

    Out-of-fold: each training order is scored by a model fitted on the other four folds, so no
    order is scored by a model that has seen it. The test set is not used.
    """
    X, y = cancel_models.model_input(train), train[TARGET]
    pipeline = cancel_models.candidate_pipelines(freq_counts, y)[chosen]
    risk = cross_val_predict(pipeline, X, y, cv=CV_FOLDS, method="predict_proba")[:, 1]

    sweep = pd.DataFrame([cancel_models.results_at_threshold(y, risk, t) for t in THRESHOLDS])
    best = sweep.loc[sweep[COST].idxmin()]
    threshold = float(best["Threshold"])
    near_best = sweep.loc[sweep[COST] <= 1.02 * best[COST], "Threshold"]

    # The report shows every fifth threshold and the chosen one; the CSV file holds all 91.
    shown = sweep[(sweep.index % 5 == 0) | (sweep["Threshold"] == threshold)].copy()
    shown["Threshold"] = [f"**{t:.2f} (chosen)**" if t == threshold else f"{t:.2f}"
                          for t in shown["Threshold"]]
    costs = cancel_models.COST_FALSE_NEGATIVE, cancel_models.COST_FALSE_POSITIVE
    break_even = costs[1] / (costs[0] + costs[1])
    note = (
        f"Lowest cost: **INR {best[COST]:,.0f} per 1,000 orders at a threshold of {threshold:.2f}**. "
        f"Every threshold from {near_best.min():.2f} to {near_best.max():.2f} costs at most 2% more. "
        f"In theory, flagging pays above {costs[1]} / ({costs[0]} + {costs[1]}) = {break_even:.3f} if "
        f"the probabilities are accurate; on average they are: mean predicted risk {risk.mean():.4f}, "
        f"actual cancellation rate {y.mean():.4f}.")

    print(f"\nTask 6: cost of each threshold, {chosen}, out-of-fold on the training set")
    print(shown.round(4).to_string(index=False))
    print(note.replace("**", ""))

    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_PATH.write_text(json.dumps({
        "threshold": threshold,
        "rule": "flag the order if its predicted probability of cancellation >= threshold",
        "model": chosen,
        "chosen_on": "out-of-fold probabilities of the training set, lowest expected cost",
        "cost_false_negative_inr": costs[0],
        "cost_false_positive_inr": costs[1],
    }, indent=2) + "\n", encoding="utf-8")
    SWEEP_PATH.parent.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(SWEEP_PATH, index=False, float_format="%.4f")
    print(f"Threshold saved to {THRESHOLD_PATH.as_posix()}; all {len(sweep)} thresholds in "
          f"{SWEEP_PATH.as_posix()}")

    reporting.write_section(REPORT, "threshold_sweep", reporting.to_markdown(shown) + "\n\n" + note)
    return threshold


def score_threshold(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict, chosen: str,
                    threshold: float) -> None:
    """Task 6: the fixed threshold on the test set, next to 0.5 and two policies without a model."""
    y_train, y_test = train[TARGET], test[TARGET]
    pipeline = cancel_models.candidate_pipelines(freq_counts, y_train)[chosen]
    pipeline.fit(cancel_models.model_input(train), y_train)
    risk = pipeline.predict_proba(cancel_models.model_input(test))[:, 1]

    policies = [(f"Chosen threshold, {threshold:.2f}", threshold), ("Default threshold, 0.50", 0.5),
                ("No model: never flag", np.inf), ("No model: flag every order", 0.0)]
    table = pd.DataFrame([{"Policy": label, **cancel_models.results_at_threshold(y_test, risk, t)}
                          for label, t in policies]).drop(columns="Threshold")
    cost_chosen, cost_default, cost_never = table[COST].iloc[:3]
    note = (f"Per 1,000 test orders, the chosen threshold costs INR {cost_default - cost_chosen:,.0f} "
            f"({1 - cost_chosen / cost_default:.1%}) less than 0.5, and "
            f"INR {cost_never - cost_chosen:,.0f} ({1 - cost_chosen / cost_never:.1%}) less than "
            "never flagging.")

    print("\nTask 6: the fixed threshold on the test set")
    print(table.round(4).to_string(index=False))
    print(note)
    reporting.write_section(REPORT, "threshold_test", reporting.to_markdown(table) + "\n\n" + note)


def explain_with_shap(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict,
                      chosen: str) -> None:
    """Task 7: which features push XGBoost's risk up or down, overall and for three test orders.

    A SHAP value is how far one feature moves one order's raw output (log-odds of cancellation)
    from the base value: positive raises the risk, negative lowers it. For each order, the base
    value plus all its SHAP values must equal the model's raw output.
    """
    X_train, X_test = cancel_models.model_input(train), cancel_models.model_input(test)
    candidates = cancel_models.candidate_pipelines(freq_counts, train[TARGET])
    pipeline = candidates[SHAP_MODEL].fit(X_train, train[TARGET])
    model = pipeline.named_steps["model"]
    prepared = pipeline[:-1].transform(X_test)  # the columns XGBoost receives
    names = eta_models.readable_column_names(pipeline.named_steps["preprocess"])

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(prepared)    # one row per order, one column per feature
    base = float(np.ravel(explainer.expected_value)[0])
    margin = model.predict(prepared, output_margin=True)  # raw output, in log-odds
    risk = pipeline.predict_proba(X_test)[:, 1]
    chosen_risk = candidates[chosen].fit(X_train, train[TARGET]).predict_proba(X_test)[:, 1]

    importance = pd.DataFrame({"Feature": names, "Mean absolute SHAP value": np.abs(values).mean(axis=0)})
    top_five = importance.nlargest(5, "Mean absolute SHAP value")
    top_five.insert(0, "Rank", range(1, 6))

    # Three test orders: the highest predicted risk, the median and the lowest.
    built = pipeline.named_steps["features"].transform(X_test)  # unscaled values, for reading
    ranked = np.argsort(risk, kind="stable")
    places = {"Highest risk": ranked[-1], "Median risk": ranked[len(ranked) // 2],
              "Lowest risk": ranked[0]}
    sum_rows, top_rows = [], []
    for place, i in places.items():
        order_id = str(test["order_id"].iloc[i])
        total = base + values[i].sum()
        assert abs(total - margin[i]) < SHAP_TOLERANCE, f"SHAP values of {order_id} do not add up"
        sum_rows.append({"Order": place, "order_id": order_id, "Base value": base,
                         "Sum of SHAP values": values[i].sum(), "Base + sum": total,
                         "Raw output (log-odds)": margin[i],
                         "XGBoost risk": risk[i], "Risk by the chosen model": chosen_risk[i],
                         "Actual": "cancelled" if test[TARGET].iloc[i] else "completed"})
        for j in np.argsort(-np.abs(values[i]), kind="stable")[:3]:
            column = names[j].split(" = ")[0]  # "payment_mode = cod" comes from payment_mode
            shown = (f"hour {built.iloc[i]['hour']}" if column in ("hour_sin", "hour_cos")
                     else str(built.iloc[i][column]))
            top_rows.append({"Order": place, "Feature": names[j], "Value in this order": shown,
                             "SHAP value": f"{values[i, j]:+.3f}",
                             "Effect": "raises the risk" if values[i, j] > 0 else "lowers the risk"})
    sums, top_three = pd.DataFrame(sum_rows), pd.DataFrame(top_rows)

    check = (f"For all three orders, base value + SHAP values = XGBoost's raw output, to within "
             f"{SHAP_TOLERANCE:g}.")
    print(f"\nTask 7: SHAP values of {SHAP_MODEL}, test set: the five most important features")
    print(top_five.round(4).to_string(index=False))
    print("\nThree test orders: do the SHAP values add up?")
    print(sums.round(4).to_string(index=False))
    print(check)
    print("\nTheir three largest contributions (log-odds)")
    print(top_three.to_string(index=False))

    reporting.write_section(REPORT, "shap_top_five", reporting.to_markdown(top_five))
    reporting.write_section(REPORT, "shap_sums", reporting.to_markdown(sums) + "\n\n" + check)
    reporting.write_section(REPORT, "shap_top_three", reporting.to_markdown(top_three))


def explain_chosen_model(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict,
                         chosen: str) -> None:
    """Task 7, extra: SHAP values of the chosen logistic regression, with the linear explainer."""
    X_train, X_test = cancel_models.model_input(train), cancel_models.model_input(test)
    pipeline = cancel_models.candidate_pipelines(freq_counts, train[TARGET])[chosen]
    pipeline.fit(X_train, train[TARGET])
    model = pipeline.named_steps["model"]
    assert isinstance(model, LogisticRegression), "the linear explainer needs a linear model"
    background, prepared = pipeline[:-1].transform(X_train), pipeline[:-1].transform(X_test)

    # Each SHAP value is coefficient x (the order's value - the training average).
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.LinearExplainer(model, masker)
    values = explainer.shap_values(prepared)
    base = float(np.ravel(explainer.expected_value)[0])
    raw_output = model.decision_function(prepared)
    assert np.abs(base + values.sum(axis=1) - raw_output).max() < SHAP_TOLERANCE

    coefficients = model.coef_[0]
    table = pd.DataFrame({
        "Feature": eta_models.readable_column_names(pipeline.named_steps["preprocess"]),
        "Mean absolute SHAP value": np.abs(values).mean(axis=0),
        "A higher value means": np.where(coefficients > 0, "higher risk", "lower risk")})
    top_five = table.nlargest(5, "Mean absolute SHAP value")
    top_five.insert(0, "Rank", range(1, 6))

    print(f"\nTask 7, extra: SHAP values of the chosen model, {chosen}, test set")
    print(top_five.round(4).to_string(index=False))
    print("Base value + SHAP values = raw output for every test order: OK")
    reporting.write_section(REPORT, "shap_chosen", reporting.to_markdown(top_five))


def save_and_check_model(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict, chosen: str,
                         threshold: float) -> None:
    """Task 8: fit the chosen pipeline on the whole training set, save it, then reload it.

    Never load a model file from an untrusted source: a joblib file is a pickle, and loading a
    pickle can run any code it contains. The file loaded below is the one written just above.
    """
    X_test, y_test = cancel_models.model_input(test), test[TARGET]
    final = cancel_models.candidate_pipelines(freq_counts, train[TARGET])[chosen]
    final.fit(cancel_models.model_input(train), train[TARGET])
    assert final.steps[0][1].func is features.build_features, "build_features must be the first step"

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    if MODEL_PATH.stat().st_size > MAX_MODEL_BYTES:
        joblib.dump(final, MODEL_PATH, compress=3)
    size = MODEL_PATH.stat().st_size
    assert size <= MAX_MODEL_BYTES, f"{MODEL_PATH} is over 25 MB even with compress=3"

    # Reload both files, as the API will, and score the test set with them.
    reloaded = joblib.load(MODEL_PATH)
    saved_threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
    risk = reloaded.predict_proba(X_test)[:, 1]
    assert np.array_equal(risk, final.predict_proba(X_test)[:, 1]), "the reloaded model must agree"
    assert saved_threshold == threshold

    saved = pd.DataFrame({
        "Item": ["File", "Steps", "Size", "SHA-256", "Saved with", "Threshold file"],
        "Value": [MODEL_PATH.as_posix(), ", ".join(name for name, _ in final.steps),
                  f"{size:,} bytes ({size / 1024:.1f} KB); limit 25 MB", f"`{file_sha256(MODEL_PATH)}`",
                  f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
                  f"joblib {joblib.__version__}, NumPy {np.__version__}, pandas {pd.__version__}",
                  f"{THRESHOLD_PATH.as_posix()} (threshold {saved_threshold})"],
    })
    first = test.head(5)
    check = pd.DataFrame({
        "order_id": first["order_id"].astype(str).to_numpy(),
        "Predicted risk": risk[:5],
        f"Flagged (risk at least {saved_threshold})": np.where(risk[:5] >= saved_threshold, "yes", "no"),
        "Actual": np.where(first[TARGET] == 1, "cancelled", "completed")})

    print("\nTask 8: the saved model")
    print(saved.to_string(index=False))
    print("\nReloaded from disk, first 5 rows of data/test.csv (identical to the model in memory):")
    print(check.round(4).to_string(index=False))
    print("Warning: never load a model file from an untrusted source; a joblib file is a pickle and "
          "can run code when loaded.")
    reporting.write_section(REPORT, "saved_model", reporting.to_markdown(saved))
    reporting.write_section(
        REPORT, "reload_check",
        reporting.to_markdown(check)
        + "\n\nThe reloaded file's predictions are identical to those of the model in memory.")

    result = cancel_models.results_at_threshold(y_test, risk, saved_threshold)
    print(f"\nFINAL: {chosen}, test PR-AUC {average_precision_score(y_test, risk):.3f} (no skill "
          f"{y_test.mean():.3f}); threshold {saved_threshold}, test cost INR {result[COST]:,.0f} per "
          f"1,000 orders; saved to {MODEL_PATH.as_posix()} ({size:,} bytes)")


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    frame_problem(train, test)                                         # task 1
    freq_counts = features.restaurant_frequency_counts(train)          # training set only
    audit_leakage(train, test, freq_counts)                            # task 2
    compare_availability_options(train, freq_counts)                   # task 2: decision D8
    compare_value_cap(train, freq_counts)                              # decision D10
    fit_logistic_regressions(train, test, freq_counts)                 # task 3
    chosen = compare_approaches(train, freq_counts)                    # task 4
    pruning = choose_pruning(train, freq_counts)                       # task 5: decision D9
    compare_trees(train, test, freq_counts, pruning)                   # task 5
    threshold = tune_threshold(train, freq_counts, chosen)             # task 6
    score_threshold(train, test, freq_counts, chosen, threshold)       # task 6
    explain_with_shap(train, test, freq_counts, chosen)                # task 7
    explain_chosen_model(train, test, freq_counts, chosen)             # task 7, extra
    save_and_check_model(train, test, freq_counts, chosen, threshold)  # task 8


if __name__ == "__main__":
    main()
