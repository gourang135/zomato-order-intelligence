"""Part B, Stage 2: inputs, folds and pipelines of the cancellation-risk classifier.

The preprocessing is Stage 1's (src/features.py), plus a cap on order_value_inr (decision D10).
The features are Stage 1's, plus rider_load (decision D8). The risk is checked after the order is placed and a rider is assigned, before the
rider is sent out, so everything known at checkout in Stage 1 is known here too.
"""
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplerPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import features

SEED = features.SEED
TARGET = "cancelled"  # 1 = cancelled (the positive class), 0 = completed

# Business costs from the brief, in INR.
COST_FALSE_NEGATIVE = 120  # a cancellation not flagged: a wasted rider dispatch
COST_FALSE_POSITIVE = 15   # a flag on an order that would have been completed: a call

# The one cross-validation splitter of Stage 2. Stratified: every fold keeps the 6.5 percent
# cancellation rate, so no fold ends up with too few cancellations to score.
CV_FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Columns that exist only after the order's outcome. Task 2 uses them once, to show the damage.
LEAKY_COLUMNS = ["refund_issued", "delivery_time_min"]

# Decision D8: the numeric column Stage 2 adds to Stage 1's features.
EXTRA_FEATURES = ("rider_load",)
# The raw order fields every Stage 2 pipeline receives.
INPUT_COLUMNS = [*features.SERVING_INPUT_COLUMNS, *EXTRA_FEATURES]

# Rows of the Stage 1 leakage register whose status or reason changes when the target becomes
# cancelled and the moment becomes order time.
REGISTER_CHANGES = {
    # column: (status, reason)
    "order_id": ("Excluded", "Identifier. Its value says nothing about whether an order will be "
                 "cancelled; a model could only memorise rows."),
    "cancelled": ("Excluded", "The target: the value the model predicts."),
    "refund_issued": ("Excluded (leak)", "Recorded after the outcome and because of it: every "
                      "cancelled training order was refunded (section 2.1)."),
    "delivery_time_min": ("Excluded (leak)", "Known only once the food has arrived, long after "
                          "order time; an order that is really cancelled is never delivered."),
    "order_value_inr": ("Kept", "Known at checkout (the basket). Capped at the outlier fence "
                        "(decision D10)."),
    "prep_time_min": ("Excluded (D8)", "Not known when the risk is checked: the kitchen has not "
                      "cooked the order yet. avg_prep_min stands in for it."),
    "rider_load": ("Kept (D8)", "Known when the risk is checked: after a rider is assigned, before "
                   "the rider is sent out. Stage 1 excludes it because its estimate is shown "
                   "before the order is placed."),
}
LEAKAGE_REGISTER = [(column, source, *REGISTER_CHANGES.get(column, (status, reason)))
                    for column, source, status, reason in features.LEAKAGE_REGISTER]


def model_input(df: pd.DataFrame, extra: tuple[str, ...] = EXTRA_FEATURES) -> pd.DataFrame:
    """The columns a pipeline receives. Only the comparisons of task 2 change extra."""
    return df[[*features.SERVING_INPUT_COLUMNS, *extra]]


def make_cancel_pipeline(model, freq_counts: dict, linear: bool,
                         extra: tuple[str, ...] = EXTRA_FEATURES, cap: bool = True) -> Pipeline:
    """Stage 1's pipeline with a classifier at the end: build_features, cap, preprocessing, model.

    linear=True: drop="first" encoding (logistic regression); linear=False: full one-hot (trees).
    extra: numeric columns added to Stage 1's features. Only the comparisons of task 2 change it.
    cap=False leaves out the cap of decision D10; only the evidence for D8 and D10 uses it.
    """
    pipeline = features.make_eta_pipeline(model, freq_counts, linear,
                                          numeric=features.NUMERIC_FEATURES + list(extra))
    if not cap:
        return pipeline
    features_step, preprocess_step, model_step = pipeline.steps
    return Pipeline([features_step, ("cap_value", features.OrderValueCap()), preprocess_step, model_step])


def make_smote_pipeline(model, freq_counts: dict) -> SamplerPipeline:
    """make_cancel_pipeline with a SMOTE step between the preprocessing and the model.

    It must be imblearn's Pipeline: scikit-learn's own rejects a step that adds rows. imblearn
    runs the sampler only while fitting and skips it when predicting. In cross-validation each
    pipeline is fitted on the training folds alone, so the held-out fold is never oversampled.
    """
    *preparation, model_step = make_cancel_pipeline(model, freq_counts, linear=True).steps
    return SamplerPipeline([*preparation, ("sampler", SMOTE(random_state=SEED)), model_step])


def candidate_pipelines(freq_counts: dict, y_train: pd.Series) -> dict:
    """Task 4: the five approaches, unfitted. y_train gives XGBoost its class ratio."""
    ratio = (y_train == 0).sum() / (y_train == 1).sum()  # completed orders per cancelled one
    # 200 trees with leaves of at least 10 orders: the brief's own example of a small forest.
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
    xgboost = XGBClassifier(scale_pos_weight=ratio, random_state=SEED, n_jobs=-1)
    weighted = LogisticRegression(class_weight="balanced")
    return {
        "(a) Logistic regression": make_cancel_pipeline(LogisticRegression(), freq_counts, True),
        "(b) Logistic regression, class weights": make_cancel_pipeline(weighted, freq_counts, True),
        "(c) Logistic regression, SMOTE": make_smote_pipeline(LogisticRegression(), freq_counts),
        "(d) Random forest, class weights": make_cancel_pipeline(forest, freq_counts, False),
        "(e) XGBoost, scale_pos_weight": make_cancel_pipeline(xgboost, freq_counts, False),
    }


def make_tree_pipeline(freq_counts: dict, **settings) -> Pipeline:
    """A decision tree (Gini criterion) on the full one-hot encoding, without scaling.

    Scaling never changes how a tree splits the orders, and without it the rules stay readable:
    kilometres and rupees instead of standard deviations.
    """
    tree = DecisionTreeClassifier(criterion="gini", random_state=SEED, **settings)
    pipeline = make_cancel_pipeline(tree, freq_counts, linear=False)
    return pipeline.set_params(preprocess__numeric__standardscaler="passthrough")


def tree_rules(tree: DecisionTreeClassifier, names: list[str]) -> str:
    """The rules of a fitted tree as indented text, with the orders and cancellations per leaf."""
    nodes, lines = tree.tree_, []

    def walk(node: int, depth: int) -> None:
        indent = "|   " * depth
        left, right = nodes.children_left[node], nodes.children_right[node]
        if left == -1:  # a leaf: no further question
            counts = nodes.value[node][0]
            share = counts[1] / counts.sum()
            lines.append(f"{indent}-> {nodes.n_node_samples[node]:,} orders, {share:.1%} cancelled")
            return
        name, cut = names[nodes.feature[node]], nodes.threshold[node]
        if " = " in name:  # a one-hot column: 0 (left) means "is not", 1 (right) means "is"
            variable, category = name.split(" = ", 1)
            conditions = [f"{variable} is not {category}", f"{variable} is {category}"]
        else:
            conditions = [f"{name} <= {cut:.2f}", f"{name} > {cut:.2f}"]
        for condition, child in zip(conditions, (left, right)):
            lines.append(f"{indent}|-- if {condition}")
            walk(child, depth + 1)

    walk(0, 0)
    return "\n".join(lines)


def confusion_cells(actual, predicted) -> dict:
    """The four cells of the confusion matrix; "positive" means cancelled."""
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def scores_by_hand(cells: dict) -> dict:
    """Precision, recall and F1 from the confusion-matrix cells, without the library.

    Precision: of the orders flagged, the share really cancelled. Recall: of the orders
    cancelled, the share flagged. F1: their harmonic mean, which is low if either is low.
    """
    tp, fp, fn = cells["TP"], cells["FP"], cells["FN"]
    precision = tp / (tp + fp) if tp + fp else 0.0  # no order flagged: 0, as in scikit-learn
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"Precision": precision, "Recall": recall, "F1": f1}


def results_at_threshold(actual, risk, threshold: float) -> dict:
    """Flag every order whose risk is at least threshold; count the mistakes and their cost.

    Cost per 1,000 orders = (120 x false negatives + 15 x false positives) / orders x 1,000.
    """
    cells = confusion_cells(actual, (risk >= threshold).astype(int))
    cost = COST_FALSE_NEGATIVE * cells["FN"] + COST_FALSE_POSITIVE * cells["FP"]
    scores = scores_by_hand(cells)
    return {"Threshold": threshold, **cells, "Precision": scores["Precision"],
            "Recall": scores["Recall"], "Cost per 1,000 orders (INR)": 1000 * cost / len(actual)}
