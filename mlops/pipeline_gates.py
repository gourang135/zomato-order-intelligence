"""Part E task 3: release gates for the two prediction pipelines.

A release gate is a group of checks that must all pass before a model may be released. Each gate
returns a GateResult: pass or fail, and the reason for every failed check. The script runs the
gates, prints every check with the value it measured, and exits with status 1 if any gate fails,
so that a release script can stop on it.

  data-quality gate   data/train.csv (or --train PATH): can this data train the two pipelines?
  model gate          data/test.csv: are the two released models clearly better than no model?
  output gate         data/test.csv: are the values they return usable?

All three gates always run, so one run shows every problem, not only the first.

Run from the repository root:
  PYTHONPATH=. python mlops/pipeline_gates.py --write-report            the release run; also writes
                                                                        the table in the report
  PYTHONPATH=. python mlops/pipeline_gates.py --constant-column items   a deliberately failing run
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from app import serving
from src import cancel_models, eta_models, reporting

TRAIN_PATH, TEST_PATH = "data/train.csv", "data/test.csv"
REPORT = "reports/partE_serving_and_responsible_ai.md"
TARGET = cancel_models.TARGET  # "cancelled": 1 = cancelled, 0 = completed

# The smallest share the rarer class of the target may have. It can be changed with
# --min-minority-share: for a naturally rare event a lower value is the right one.
MIN_MINORITY_SHARE = 0.05
# The test RMSE of the ETA model must be at least this much below the baseline's.
MIN_RMSE_REDUCTION = 0.30
# The precision-recall AUC must be at least this many times the positive rate, which is the
# precision-recall AUC of a model that only guesses.
MIN_PR_AUC_RATIO = 2.0


@dataclass
class Check:
    name: str
    passed: bool
    detail: str  # what was measured; printed whether the check passes or fails


@dataclass
class GateResult:
    gate: str
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def reasons(self) -> list[str]:
        """One line per failed check: the check's name and what was measured."""
        return [f"{check.name}: {check.detail}" for check in self.checks if not check.passed]


def released_pipelines(models: serving.Models) -> list[tuple[str, serving.ServedModel, Callable]]:
    """(label, served model, function that selects its input columns) for both pipelines."""
    return [(Path(models.eta.file).stem, models.eta, eta_models.model_input),
            (Path(models.cancel.file).stem, models.cancel, cancel_models.model_input)]


def prepare_features(served: serving.ServedModel, inputs: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Fit the released pipeline's preparation steps (every step before the model) on inputs, as
    retraining would, and return the feature matrix and its column names.

    clone() copies the steps unfitted but with the same settings, so the restaurant counts inside
    build_features stay the training ones. Fitted on data/train.csv, this gives exactly the
    features of the saved pipeline.
    """
    preparation = Pipeline(clone(served.pipeline).steps[:-1])
    matrix = preparation.fit_transform(inputs)
    return np.asarray(matrix, dtype=float), list(preparation[-1].get_feature_names_out())


def pipeline_checks(label: str, served: serving.ServedModel, model_input: Callable,
                    train: pd.DataFrame) -> list[Check]:
    """The three data checks that depend on the pipeline: no gap after imputation, the feature
    count the released model expects, and no constant feature."""
    needed = served.input_columns
    absent = [column for column in needed if column not in train.columns]
    if absent:
        return [Check(f"{label}: input columns", False, f"missing from the data: {absent}")]

    inputs = model_input(train)
    gaps = int(inputs.isna().sum().sum())
    empty = [column for column in needed if inputs[column].isna().all()]
    if empty:  # an imputer learns its fill value from the column, so it cannot fill these
        return [Check(f"{label}: no missing value after imputation", False,
                      f"no value at all in {empty}, so imputation cannot fill them")]
    try:
        matrix, names = prepare_features(served, inputs)
    except Exception as error:  # data the steps cannot process fails the gate, with the reason
        message = " ".join(str(error).split())  # one line, even if the error has several
        return [Check(f"{label}: preparation", False, f"{type(error).__name__}: {message}")]

    not_finite = int((~np.isfinite(matrix)).sum())
    expected = served.pipeline[-1].n_features_in_  # the width the released model was trained on
    constant = [name for name, column in zip(names, matrix.T) if np.unique(column).size == 1]
    return [
        Check(f"{label}: no missing value after imputation", not_finite == 0,
              f"{gaps:,} gaps in the {len(needed)} input columns; {not_finite:,} missing or "
              f"infinite values after the pipeline's imputation"),
        Check(f"{label}: feature count", matrix.shape[1] == expected,
              f"{matrix.shape[1]} features; the released model expects exactly {expected}"),
        Check(f"{label}: no constant feature", not constant,
              f"constant: {', '.join(constant)}" if constant
              else f"none of the {matrix.shape[1]} features is constant"),
    ]


def target_checks(train: pd.DataFrame, min_minority_share: float) -> list[Check]:
    """The cancellation target must be binary, and the rarer of its two classes (0 and 1) must
    not be too rare."""
    if TARGET not in train.columns:
        return [Check(f"{TARGET}: present", False, "the target column is missing")]
    target = train[TARGET]
    values = sorted(target.dropna().unique().tolist())
    missing = int(target.isna().sum())
    rarest_count, rarest = min((int((target == value).sum()), value) for value in (0, 1))
    share = rarest_count / len(target)
    return [
        Check(f"{TARGET} is binary", values == [0, 1] and missing == 0,
              f"values {values}, {missing} missing"),
        Check("minority-class share", share >= min_minority_share,
              f"{TARGET} = {rarest} in {rarest_count:,} of {len(target):,} rows ({share:.2%}); "
              f"the minimum is {min_minority_share:.2%}"),
    ]


def data_quality_gate(train: pd.DataFrame, models: serving.Models,
                      min_minority_share: float = MIN_MINORITY_SHARE) -> GateResult:
    """Can this data train the two released pipelines? Checks both pipelines, then the target."""
    result = GateResult("data-quality gate")
    for label, served, model_input in released_pipelines(models):
        result.checks += pipeline_checks(label, served, model_input, train)
    result.checks += target_checks(train, min_minority_share)
    return result


@dataclass
class Outputs:
    """What the two released models return for the same orders, one value per order."""
    eta: np.ndarray          # minutes
    probability: np.ndarray  # predicted probability of cancellation
    label: np.ndarray        # 1 = flagged, 0 = not flagged


def flag_labels(probability: np.ndarray, threshold: float) -> np.ndarray:
    """1 where the probability reaches the threshold (the API's rule), otherwise 0.

    A NaN probability keeps NaN as its label. Compared with the threshold it would give False, so a
    broken prediction would look like an order that is not at risk.
    """
    return np.where(np.isnan(probability), np.nan, probability >= threshold)


def released_outputs(models: serving.Models, orders: pd.DataFrame) -> Outputs:
    probability = models.cancel.pipeline.predict_proba(cancel_models.model_input(orders))[:, 1]
    return Outputs(eta=models.eta.pipeline.predict(eta_models.model_input(orders)),
                   probability=probability, label=flag_labels(probability, models.threshold))


def model_gate(outputs: Outputs, actual_eta: pd.Series, actual_cancelled: pd.Series,
               training_mean_eta: float) -> GateResult:
    """Are both models clearly better than no model at all?

    ETA: no model means predicting the training-set mean for every order, as in Part B.
    Cancellation risk: no model means guessing, whose precision-recall AUC is the positive rate.
    """
    nan_eta = int(np.isnan(outputs.eta).sum())
    if nan_eta:
        eta_check = Check("ETA test RMSE", False, f"not computed: {nan_eta:,} predictions are NaN")
    else:
        rmse = root_mean_squared_error(actual_eta, outputs.eta)
        baseline = root_mean_squared_error(actual_eta, np.full(len(actual_eta), training_mean_eta))
        reduction = 1 - rmse / baseline
        eta_check = Check("ETA test RMSE", reduction >= MIN_RMSE_REDUCTION,
                          f"{rmse:.3f} min, {abs(reduction):.1%} {'below' if reduction >= 0 else 'above'} "
                          f"the baseline's {baseline:.3f}; "
                          f"the minimum is {MIN_RMSE_REDUCTION:.0%} below")

    nan_probability = int(np.isnan(outputs.probability).sum())
    if nan_probability:
        auc_check = Check("cancel-risk precision-recall AUC", False,
                          f"not computed: {nan_probability:,} probabilities are NaN")
    else:
        pr_auc = average_precision_score(actual_cancelled, outputs.probability)
        positive_rate = actual_cancelled.mean()
        auc_check = Check("cancel-risk precision-recall AUC", pr_auc >= MIN_PR_AUC_RATIO * positive_rate,
                          f"{pr_auc:.4f}, {pr_auc / positive_rate:.2f} times the positive rate "
                          f"{positive_rate:.4f}; the minimum is {MIN_PR_AUC_RATIO:g} times")
    return GateResult("model gate", [
        eta_check,
        auc_check,
        Check("cancel-risk probabilities contain no NaN", nan_probability == 0,
              f"{nan_probability:,} NaN in {len(outputs.probability):,} probabilities"),
    ])


def output_gate(outputs: Outputs) -> GateResult:
    """Are the returned values usable: labels only 0 or 1, every delivery time above zero?"""
    bad_labels = int((~np.isin(outputs.label, [0, 1])).sum())
    flagged = int((outputs.label == 1).sum())
    not_positive = int((~(outputs.eta > 0)).sum())  # ~(x > 0) also counts NaN; x <= 0 would not
    return GateResult("output gate", [
        Check("cancel-risk labels are 0 or 1", bad_labels == 0,
              f"{bad_labels:,} of {len(outputs.label):,} labels are something else; "
              f"{flagged:,} orders flagged"),
        Check("ETA predictions are positive", not_positive == 0,
              f"{not_positive:,} of {len(outputs.eta):,} predictions are zero, negative or NaN; "
              f"the smallest is {np.nanmin(outputs.eta):.2f} min"),
    ])


def print_gate(result: GateResult) -> None:
    print(f"{result.gate}: {'PASS' if result.passed else 'FAIL'}")
    for check in result.checks:
        print(f"  {'PASS' if check.passed else 'FAIL'}  {check.name}: {check.detail}")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Release gates for the two prediction pipelines.")
    parser.add_argument("--train", default=TRAIN_PATH, help="training data for the data-quality gate")
    parser.add_argument("--min-minority-share", type=float, default=MIN_MINORITY_SHARE,
                        help="smallest share of the rarer target class (default 0.05)")
    parser.add_argument("--constant-column", metavar="COLUMN",
                        help="test the gate: give every training row this column's most common value")
    parser.add_argument("--write-report", action="store_true",
                        help="also write the checks as a table into the Part E report")
    args = parser.parse_args(argv)
    if args.write_report and (args.train != TRAIN_PATH or args.constant_column
                              or args.min_minority_share != MIN_MINORITY_SHARE):
        parser.error("--write-report records the release run, so it takes no other option")
    return args


def load_training_data(path: str, constant_column: str | None) -> tuple[pd.DataFrame, str]:
    """The data for the data-quality gate and a description of it, with one column made constant
    if asked. Only this copy in memory changes, never the file."""
    train = pd.read_csv(path)
    description = f"{path} ({len(train):,} rows)"
    if constant_column:
        if constant_column not in train.columns:
            sys.exit(f"error: {path} has no column {constant_column!r}")
        value = train[constant_column].mode()[0]
        train[constant_column] = value
        description += f", changed in memory: {constant_column} = {value} in every row"
    return train, description


def checks_table(results: list[GateResult]) -> pd.DataFrame:
    return pd.DataFrame([{"Gate": result.gate, "Check": check.name,
                          "Result": "pass" if check.passed else "FAIL", "Measured": check.detail}
                         for result in results for check in result.checks])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models = serving.load_models()
    train, description = load_training_data(args.train, args.constant_column)
    test = pd.read_csv(TEST_PATH)
    print(f"Release gates for {models.eta.version} and {models.cancel.version}")
    print(f"Training data: {description}")
    print(f"Test data: {TEST_PATH} ({len(test):,} rows)\n")

    outputs = released_outputs(models, test)
    # The baseline belongs to the data the released model was trained on, whatever --train names.
    training_mean_eta = pd.read_csv(TRAIN_PATH)[models.eta.target].mean()
    results = [
        data_quality_gate(train, models, args.min_minority_share),
        model_gate(outputs, test[models.eta.target], test[models.cancel.target], training_mean_eta),
        output_gate(outputs),
    ]
    for result in results:
        print_gate(result)
        print()
    if args.write_report:
        reporting.write_section(REPORT, "release_gates", reporting.to_markdown(checks_table(results)))

    failed = [result for result in results if not result.passed]
    if failed:
        print(f"FINAL: release blocked, {len(failed)} of {len(results)} gates failed (exit status 1)")
        for result in failed:
            for reason in result.reasons:
                print(f"  - {result.gate}: {reason}")
        return 1
    print(f"FINAL: all {len(results)} gates passed, release allowed (exit status 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
