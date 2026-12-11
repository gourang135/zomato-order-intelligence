"""Part B, Stage 3: a neural network for the cancellation task, compared with the Stage 2 model.

Run from the repository root, after Stage 2:
    PYTHONPATH=. python scripts/partB_neural_challenger.py

Reads data/train.csv, data/test.csv and the Stage 2 pipeline (models/cancel_pipeline.joblib).
Writes the generated tables of reports/partB_neural_challenger.md and the network's best weights
(models/cancel_mlp.pt).

Protocol: the test set never chooses anything. Every choice is made on the training set: the
network's on its validation set (20 percent of the training set), the Stage 2 models' thresholds on
out-of-fold training predictions. The test set only reports figures.
"""
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from torch import nn

from src import cancel_mlp, cancel_models, features, reporting
from src.cancel_models import CV_FOLDS, TARGET, model_input
from src.experiment_log import file_sha256

SEED = 42
REPORT = "reports/partB_neural_challenger.md"
TRAIN_PATH, TEST_PATH = "data/train.csv", "data/test.csv"
STAGE2_PATH = Path("models/cancel_pipeline.joblib")
STAGE2_THRESHOLD_PATH = Path("models/cancel_threshold.json")
MLP_PATH = Path("models/cancel_mlp.pt")
# Task 5: the three models compared. The two Stage 2 names are those of candidate_pipelines.
NETWORK, LOGISTIC, FOREST = ("Neural network", "(a) Logistic regression",
                             "(d) Random forest, class weights")
LABELS = {NETWORK: "Neural network (this stage)", LOGISTIC: "Logistic regression (best of Stage 2)",
          FOREST: "Random forest, class weights (best tree of Stage 2, D11)"}
THRESHOLDS = np.linspace(0.05, 0.95, 91).round(2)  # the Stage 2 sweep: 0.05 to 0.95, steps of 0.01
COST = "Cost per 1,000 orders (INR)"
RELOAD_TOLERANCE = 1e-6  # task 4: the reloaded network's logits must match to within this
# Task 4, decision D12: the schedulers compared (label in the report: name in cancel_mlp).
SCHEDULERS = {"No scheduler (reference)": None, "A. Reduce on plateau (chosen, D12)": "plateau",
              "B. Cosine annealing": "cosine"}
CHOSEN_SCHEDULER = "plateau"

np.random.seed(SEED)
torch.set_num_threads(1)  # small batches gain nothing from more, and results repeat exactly


def split_training_set(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 3: 80 percent of the training set to fit the network, 20 percent for validation.

    Stratified: both parts keep the training set's share of cancelled orders.
    """
    fit_part, validation = train_test_split(train, test_size=0.2, stratify=train[TARGET],
                                            random_state=SEED)
    sets = [("Fit part (80% of the training set)", "Learning the weights", fit_part),
            ("Validation set (20% of the training set)", "Every choice", validation),
            ("Test set", "Final figures only", test)]
    table = pd.DataFrame([{"Set": name, "Used for": use, "Orders": len(df),
                           "Cancelled": int(df[TARGET].sum()), "Share cancelled": df[TARGET].mean()}
                          for name, use, df in sets])

    print("Task 3: the three sets")
    print(table.round(4).to_string(index=False))
    reporting.write_section(REPORT, "sets", reporting.to_markdown(table))
    return fit_part, validation


def dense_features(preprocessing: Pipeline, orders: pd.DataFrame) -> torch.Tensor:
    """The orders as Stage 2's fitted preprocessing sees them, as a dense table for PyTorch.

    transform, never fit: the medians, scales and categories are the ones Stage 2 learned.
    """
    X = preprocessing.transform(model_input(orders))
    assert isinstance(X, np.ndarray) and not np.isnan(X).any(), "expected a dense array, no gaps"
    return torch.from_numpy(X.astype(np.float32))  # float32: the precision of PyTorch's weights


def labels(orders: pd.DataFrame) -> torch.Tensor:
    """cancelled as floats (1.0 or 0.0): the loss compares them with the logits."""
    return torch.tensor(orders[TARGET].to_numpy(), dtype=torch.float32)


def describe_network(n_features: int) -> None:
    """Task 1: check the layers, and count the parameters by formula and with PyTorch."""
    model = cancel_mlp.make_model(n_features)
    hidden = [nn.Linear, nn.BatchNorm1d, nn.ReLU]
    assert [type(layer) for layer in model.layers] == [*hidden, *hidden, nn.Linear]

    table = cancel_mlp.parameter_formulas(n_features)
    by_formula = int(table["Parameters"].sum())
    by_pytorch = sum(p.numel() for p in model.parameters())
    assert by_formula == by_pytorch, f"parameter counts differ: {by_formula} and {by_pytorch}"

    table.loc[len(table)] = ["**Total, by formula**", "", by_formula]
    table.loc[len(table)] = ["**Total, counted by PyTorch**", "`sum(p.numel() for p in model.parameters())`",
                             by_pytorch]
    print(f"\nTask 1: the network\n{model}")
    print(f"Parameters by formula: {by_formula:,}; counted by PyTorch: {by_pytorch:,}; equal: OK")
    reporting.write_section(REPORT, "parameters", reporting.to_markdown(table))


def first_run(X_fit: torch.Tensor, y_fit: torch.Tensor, X_val: torch.Tensor,
              y_val: torch.Tensor) -> None:
    """Tasks 2 and 3: 60 epochs at a fixed learning rate, with no scheduler and no early stopping.

    The reference for task 4: what training does without either of them.
    """
    _, history, _ = cancel_mlp.train_network(X_fit, y_fit, X_val, y_val, scheduler_kind=None,
                                             patience=None)
    loss_fn = cancel_mlp.make_loss(y_fit)          # rebuilt only to report their settings
    loader = cancel_mlp.make_loader(X_fit, y_fit)

    last_batch = len(y_fit) - (len(loader) - 1) * cancel_mlp.BATCH_SIZE
    completed, cancelled = int((y_fit == 0).sum()), int(y_fit.sum())
    settings = pd.DataFrame({
        "Setting": ["Loss", "Weight of a cancelled order (pos_weight)", "Optimiser", "Mini-batches",
                    "Evaluation"],
        "Value": ["`BCEWithLogitsLoss`: binary cross-entropy on the logits",
                  f"{loss_fn.pos_weight.item():.4f} = {completed:,} completed / {cancelled} cancelled "
                  "orders of the fit part",
                  f"Adam, learning rate {cancel_mlp.LEARNING_RATE}",
                  f"{cancel_mlp.BATCH_SIZE} orders, shuffled every epoch: {len(loader)} per epoch, the "
                  f"last one {last_batch} orders",
                  "The whole validation set at once, with `model.eval()` and `torch.no_grad()`"],
    })

    best = history.loc[history["Validation PR-AUC"].idxmax()]
    lowest_loss = history.loc[history["Validation loss"].idxmin()]
    last = history.iloc[-1]
    shown = history[(history["Epoch"] % 5 == 0) | (history["Epoch"] == best["Epoch"])].copy()
    shown["Epoch"] = [f"**{e} (best)**" if e == best["Epoch"] else str(e) for e in shown["Epoch"]]
    shown["Learning rate"] = [f"{rate:g}" for rate in shown["Learning rate"]]  # 0.001, not 0.0010
    note = (f"Best validation PR-AUC: **{best['Validation PR-AUC']:.4f} at epoch {best['Epoch']:.0f}**; "
            f"after epoch {cancel_mlp.MAX_EPOCHS}: {last['Validation PR-AUC']:.4f}. The validation loss "
            f"is lowest at epoch {lowest_loss['Epoch']:.0f} ({lowest_loss['Validation loss']:.4f}) and "
            f"{last['Validation loss']:.4f} at the end, while the training loss falls from "
            f"{history['Training loss'].iloc[0]:.4f} to {last['Training loss']:.4f}.")

    print("\nTasks 2 and 3: training settings")
    print(settings.to_string(index=False))
    print("\nFirst run: fixed learning rate, no early stopping, all 60 epochs")
    print(history.round(4).to_string(index=False))
    print(note.replace("**", ""))
    reporting.write_section(REPORT, "settings", reporting.to_markdown(settings))
    reporting.write_section(REPORT, "first_run", reporting.to_markdown(shown) + "\n\n" + note)


def compare_schedulers(X_fit: torch.Tensor, y_fit: torch.Tensor, X_val: torch.Tensor,
                       y_val: torch.Tensor) -> tuple[cancel_mlp.CancelMLP, pd.DataFrame, int | None]:
    """Task 4, decision D12: the same training with each scheduler, all with early stopping.

    Returns the run of the chosen scheduler: the network with its best weights, its epoch table and
    the epoch at which early stopping triggered.
    """
    runs, rows = {}, []
    for label, kind in SCHEDULERS.items():
        runs[kind] = model, history, stopped_at = cancel_mlp.train_network(
            X_fit, y_fit, X_val, y_val, scheduler_kind=kind)
        best = history.loc[history["Validation PR-AUC"].idxmax()]
        rows.append({"Scheduler": label, "Best epoch": int(best["Epoch"]),
                     "Best validation PR-AUC": best["Validation PR-AUC"],
                     "Early stopping triggered at epoch": stopped_at or "not triggered",
                     "Learning rate in the last epoch": f"{history['Learning rate'].iloc[-1]:.2g}"})
    table = pd.DataFrame(rows)

    print("\nTask 4: the schedulers compared on the validation set (decision D12)")
    print(table.round(4).to_string(index=False))
    reporting.write_section(REPORT, "schedulers", reporting.to_markdown(table))
    return runs[CHOSEN_SCHEDULER]


def show_epochs(history: pd.DataFrame, stopped_at: int | None) -> None:
    """Task 4: the chosen run's epoch table, with the learning rate and where training stopped."""
    table = history.copy()
    best_epoch = table.loc[table["Validation PR-AUC"].idxmax(), "Epoch"]
    lowered = table["Learning rate"] < table["Learning rate"].shift()
    notes = []
    for epoch, rate_lowered in zip(table["Epoch"], lowered):
        note = ["learning rate halved by the scheduler"] if rate_lowered else []
        if epoch == best_epoch:
            note.append("**best: these weights are kept**")
        if epoch == stopped_at:
            note.append(f"**early stopping: {cancel_mlp.PATIENCE} epochs without a better PR-AUC**")
        notes.append("; ".join(note))
    table["Note"] = notes
    table["Learning rate"] = [f"{rate:g}" for rate in table["Learning rate"]]

    print("\nTask 4: epoch by epoch, reduce on plateau with early stopping")
    print(table.round(4).to_string(index=False))
    reporting.write_section(REPORT, "epochs", reporting.to_markdown(table))


def save_and_reload(model: cancel_mlp.CancelMLP, X_val: torch.Tensor) -> cancel_mlp.CancelMLP:
    """Task 4: save the best weights, load them into a new network and check its logits.

    Returns the reloaded network, so that task 5 scores the file, as a server would use it.
    """
    MLP_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MLP_PATH)

    fresh = cancel_mlp.CancelMLP(X_val.shape[1])  # new random weights
    before_loading = (cancel_mlp.predict_logits(fresh, X_val)
                      - cancel_mlp.predict_logits(model, X_val)).abs().max().item()
    # weights_only=True reads tensors only, so the file cannot run code while it is loaded.
    fresh.load_state_dict(torch.load(MLP_PATH, weights_only=True))
    gap = (cancel_mlp.predict_logits(fresh, X_val) - cancel_mlp.predict_logits(model, X_val)).abs().max().item()
    assert gap <= RELOAD_TOLERANCE, f"reloaded logits differ by {gap}"

    state = model.state_dict()
    size = MLP_PATH.stat().st_size
    table = pd.DataFrame({
        "Item": ["File", "Contents", "Size", "SHA-256", "Saved with",
                 "Largest logit difference on the validation set, before loading the file",
                 "Largest logit difference on the validation set, after loading the file"],
        "Value": [MLP_PATH.as_posix(),
                  f"`model.state_dict()`: {len(state)} tensors, {sum(t.numel() for t in state.values()):,} "
                  "numbers (the 4,289 parameters plus batch normalisation's running averages)",
                  f"{size:,} bytes ({size / 1024:.1f} KB)", f"`{file_sha256(MLP_PATH)}`",
                  f"PyTorch {torch.__version__}",
                  f"{before_loading:.4f}", f"{gap:.1e} (must be at most {RELOAD_TOLERANCE:.0e})"],
    })
    print("\nTask 4: the saved weights, reloaded into a new network")
    print(table.to_string(index=False))
    print(f"Reload check: logits match to within {RELOAD_TOLERANCE:.0e}: OK")
    reporting.write_section(REPORT, "checkpoint", reporting.to_markdown(table))
    return fresh


def network_risk(network: cancel_mlp.CancelMLP, X: torch.Tensor) -> np.ndarray:
    """The network's predicted probability of cancellation for every row of X."""
    return torch.sigmoid(cancel_mlp.predict_logits(network, X)).numpy()


def cheapest_threshold(actual, risk: np.ndarray) -> pd.Series:
    """The Stage 2 rule: try 0.05 to 0.95 in steps of 0.01 and keep the cheapest threshold."""
    sweep = pd.DataFrame([cancel_models.results_at_threshold(actual, risk, t) for t in THRESHOLDS])
    best = sweep.loc[sweep[COST].idxmin()]
    # At the edge, a threshold outside the range might be cheaper still.
    assert THRESHOLDS[0] < best["Threshold"] < THRESHOLDS[-1], "the cheapest threshold is at the edge"
    return best


def choose_thresholds(train: pd.DataFrame, pipelines: dict, network: cancel_mlp.CancelMLP,
                      X_val: torch.Tensor, y_val: torch.Tensor) -> dict:
    """Task 5: each model's own threshold, by the Stage 2 rule, without the test set.

    The network is scored on the validation set, which it never trained on. The Stage 2 models get
    out-of-fold probabilities on the training set, as in Stage 2: each order is scored by a model
    fitted on the other four folds.
    """
    X_train, y_train = model_input(train), train[TARGET]
    risks = {NETWORK: (y_val.numpy().astype(int), network_risk(network, X_val),
                       "Validation set (the network's predictions)")}
    for name in (LOGISTIC, FOREST):
        oof = cross_val_predict(pipelines[name], X_train, y_train, cv=CV_FOLDS,
                                method="predict_proba")[:, 1]
        risks[name] = (y_train.to_numpy(), oof, "Training set, out-of-fold (as in Stage 2)")

    rows, thresholds = [], {}
    for name, (actual, risk, source) in risks.items():
        best = cheapest_threshold(actual, risk)
        thresholds[name] = float(best["Threshold"])
        rows.append({"Model": LABELS[name], "Threshold chosen on": source, "Orders": len(actual),
                     "Cancelled": int(actual.sum()), "Mean predicted risk": risk.mean(),
                     "Threshold": f"{best['Threshold']:.2f}", "Cost there (INR per 1,000)": best[COST]})
    table = pd.DataFrame(rows)

    stage2 = json.loads(STAGE2_THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert stage2["model"] == LOGISTIC and stage2["threshold"] == thresholds[LOGISTIC], \
        "the logistic regression must get Stage 2's threshold back"

    print("\nTask 5: each model's threshold, chosen without the test set")
    print(table.round(4).to_string(index=False))
    print(f"Check: the logistic regression's threshold equals Stage 2's ({stage2['threshold']}): OK")
    reporting.write_section(REPORT, "thresholds", reporting.to_markdown(table))
    return thresholds


def compare_on_test(test: pd.DataFrame, risks: dict, thresholds: dict) -> pd.DataFrame:
    """Task 5: the three models on the same test orders, each at its own fixed threshold."""
    y_test = test[TARGET]
    trained_on = {NETWORK: "Fit part, 7,654 orders", LOGISTIC: "Training set, 9,568 orders",
                  FOREST: "Training set, 9,568 orders"}
    rows = []
    for name, risk in risks.items():
        result = cancel_models.results_at_threshold(y_test, risk, thresholds[name])
        rows.append({"Model": LABELS[name], "Trained on": trained_on[name],
                     "Threshold": f"{thresholds[name]:.2f}",
                     "PR-AUC": average_precision_score(y_test, risk), "Recall": result["Recall"],
                     "Precision": result["Precision"], COST: result[COST],
                     "Cancellations caught": f"{result['TP']} of {int(y_test.sum())}",
                     "Wrong flags": result["FP"]})
    table = pd.DataFrame(rows)

    print("\nTask 5: the test set")
    print(table.round(4).to_string(index=False))
    reporting.write_section(REPORT, "test_comparison", reporting.to_markdown(table))
    return table


def running_costs(network: cancel_mlp.CancelMLP, stage2: Pipeline, forest: Pipeline) -> None:
    """Task 5: what each model takes to store, install and explain."""
    torch_folder = Path(torch.__file__).parent
    torch_mb = sum(f.stat().st_size for f in torch_folder.rglob("*") if f.is_file()) / 1024 ** 2
    logistic = stage2.named_steps["model"]
    nodes = sum(tree.tree_.node_count for tree in forest.named_steps["model"].estimators_)
    stage2_size, mlp_size = STAGE2_PATH.stat().st_size, MLP_PATH.stat().st_size
    table = pd.DataFrame([
        {"Model": LABELS[NETWORK],
         "What it learned": f"{sum(p.numel() for p in network.parameters()):,} parameters",
         "Saved size": f"{mlp_size / 1024:.1f} KB of weights, plus the Stage 2 file for the preprocessing",
         "Libraries to serve it": f"scikit-learn and PyTorch ({torch_mb:,.0f} MB installed)",
         "Explaining one prediction": "No direct way; only approximate methods"},
        {"Model": LABELS[LOGISTIC],
         "What it learned": f"{logistic.coef_.size + logistic.intercept_.size} numbers: "
                            f"{logistic.coef_.size} coefficients and an intercept",
         "Saved size": f"{stage2_size / 1024:.1f} KB, preprocessing included",
         "Libraries to serve it": "scikit-learn",
         "Explaining one prediction": "Exact: each feature adds coefficient x value to the log-odds"},
        {"Model": LABELS[FOREST],
         "What it learned": f"{len(forest.named_steps['model'].estimators_)} trees, {nodes:,} nodes",
         "Saved size": f"{len(pickle.dumps(forest)) / 1024:,.0f} KB, preprocessing included (not saved "
                       "in this repository)",
         "Libraries to serve it": "scikit-learn",
         "Explaining one prediction": "SHAP's tree explainer (used on XGBoost in Stage 2, section 7)"},
    ])
    print("\nTask 5: what each model takes to run")
    print(table.to_string(index=False))
    reporting.write_section(REPORT, "running_costs", reporting.to_markdown(table))


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    # A joblib file can run code when loaded: load only the one from this repository.
    stage2 = joblib.load(STAGE2_PATH)
    preprocessing = stage2[:-1]  # every step of Stage 2's pipeline except its model

    fit_part, validation = split_training_set(train, test)             # task 3
    X_fit, y_fit = dense_features(preprocessing, fit_part), labels(fit_part)
    X_val, y_val = dense_features(preprocessing, validation), labels(validation)
    describe_network(X_fit.shape[1])                                   # task 1
    first_run(X_fit, y_fit, X_val, y_val)                              # tasks 2 and 3
    model, history, stopped_at = compare_schedulers(X_fit, y_fit, X_val, y_val)  # task 4, D12
    show_epochs(history, stopped_at)                                   # task 4
    network = save_and_reload(model, X_val)                            # task 4

    freq_counts = features.restaurant_frequency_counts(train)          # training set only
    pipelines = cancel_models.candidate_pipelines(freq_counts, train[TARGET])
    thresholds = choose_thresholds(train, pipelines, network, X_val, y_val)  # task 5
    forest = pipelines[FOREST].fit(model_input(train), train[TARGET])
    risks = {NETWORK: network_risk(network, dense_features(preprocessing, test)),
             LOGISTIC: stage2.predict_proba(model_input(test))[:, 1],
             FOREST: forest.predict_proba(model_input(test))[:, 1]}
    results = compare_on_test(test, risks, thresholds)                 # task 5
    running_costs(network, stage2, forest)                             # task 5

    network_row, logistic_row = results.iloc[0], results.iloc[1]
    print(f"\nFINAL: neural network, test PR-AUC {network_row['PR-AUC']:.3f} (logistic regression "
          f"{logistic_row['PR-AUC']:.3f}); threshold {thresholds[NETWORK]:.2f}, test cost INR "
          f"{network_row[COST]:,.0f} per 1,000 orders (logistic regression {logistic_row[COST]:,.0f}); "
          f"weights saved to {MLP_PATH.as_posix()} ({MLP_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
