"""Part E, task 6 (iii): the tables of the two model cards.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_model_cards.py

Loads the two released pipelines as the API does and writes the generated tables of
docs/model_card_eta.md and docs/model_card_cancel_risk.md: model details, data, test-set metrics overall
and by segment. The text around the tables is written by hand. Nothing here chooses anything: both models
and the threshold were fixed in Part B.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from app import serving
from src import cancel_models, eta_models, fairness, features, reporting

ETA_CARD = "docs/model_card_eta.md"
CANCEL_CARD = "docs/model_card_cancel_risk.md"
WITHIN_MINUTES = 10


def segments_of(orders: pd.DataFrame, columns: dict[str, str]) -> dict[str, pd.Series]:
    """Each order's segment, for every way of splitting the orders; a missing value is its own segment."""
    bands = pd.cut(orders["distance_km"], bins=features.DISTANCE_BAND_EDGES,
                   labels=features.DISTANCE_BAND_LABELS, right=False)
    split = {title: orders[column].fillna("missing") for title, column in columns.items()}
    split["Distance"] = bands.cat.add_categories("missing").fillna("missing")
    return split


def details_table(served: serving.ServedModel, output: str, kind: str) -> pd.DataFrame:
    return pd.DataFrame([
        ("Version", f"`{served.version}` (file name and the start of its SHA-256 hash)"),
        ("File", f"`{served.file}`, the whole pipeline: features, preprocessing and model"),
        ("Type", kind),
        ("Output", output),
        ("Inputs", ", ".join(f"`{name}`" for name in served.input_columns)),
        ("Columns after encoding", str(served.encoded_columns())),
    ], columns=["Item", "Value"])


def data_table(sets: dict[str, pd.DataFrame], target_name: str, target_value) -> pd.DataFrame:
    return pd.DataFrame([{
        "Set": name, "Orders": len(orders),
        "First and last day": f"{orders['order_ts'].min()[:10]} to {orders['order_ts'].max()[:10]}",
        "Restaurants": orders["restaurant_id"].nunique(),
        "Orders without a distance": int(orders["distance_km"].isna().sum()),
        target_name: target_value(orders)} for name, orders in sets.items()])


def eta_errors(error: pd.Series) -> dict[str, str]:
    """error = actual minus estimate, so a positive mean means that orders arrive later than estimated."""
    return {"RMSE (min)": f"{np.sqrt((error ** 2).mean()):.2f}", "MAE (min)": f"{error.abs().mean():.2f}",
            "Mean error (min)": f"{error.mean():+.2f}",
            f"At most {WITHIN_MINUTES} min off": f"{(error.abs() <= WITHIN_MINUTES).mean():.1%}"}


def eta_tables(served: serving.ServedModel, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    actual = test[served.target]
    error = actual - served.pipeline.predict(eta_models.model_input(test))
    baseline = actual - train[served.target].mean()
    metrics = pd.DataFrame([
        {"Estimate": "this model", **eta_errors(error),
         "R-squared": f"{1 - (error ** 2).sum() / ((actual - actual.mean()) ** 2).sum():.3f}"},
        {"Estimate": "the training mean for every order", **eta_errors(baseline), "R-squared": ""}])
    rows = []
    for title, segment in segments_of(test, {"City": "city", "Weather": "weather"}).items():
        for name, part in error.groupby(segment, observed=True):
            rows.append({"Split by": title, "Segment": name, "Orders": len(part), **eta_errors(part)})
    return {"card_details": details_table(served, "delivery time in minutes, from order to delivery",
                                          "linear regression"),
            "card_data": data_table({"training": train, "test": test}, "Mean delivery time (min)",
                                    lambda orders: f"{orders[served.target].mean():.1f}"),
            "card_metrics": metrics, "card_segments": pd.DataFrame(rows)}


def cancel_tables(models: serving.Models, train: pd.DataFrame,
                  test: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    served, cancelled = models.cancel, test[models.cancel.target] == 1
    risk = served.pipeline.predict_proba(cancel_models.model_input(test))[:, 1]
    flagged = pd.Series(risk >= models.threshold, index=test.index)
    result = cancel_models.results_at_threshold(test[served.target], risk, models.threshold)
    cost = "Cost per 1,000 orders (INR)"
    never = 1000 * cancel_models.COST_FALSE_NEGATIVE * cancelled.mean()
    metrics = pd.DataFrame([
        ("PR-AUC", f"{average_precision_score(cancelled, risk):.4f}",
         f"a model without skill gets {cancelled.mean():.4f}, the share of cancelled orders"),
        ("Recall", f"{result['Recall']:.1%}", f"cancellations that are flagged: {result['TP']} of {cancelled.sum()}"),
        ("Precision", f"{result['Precision']:.1%}", f"flags that were right: {result['TP']} of {flagged.sum()}"),
        (cost, f"{result[cost]:,.0f}", f"never flagging any order costs {never:,.0f}"),
    ], columns=["Measure", "Value", "Meaning"])
    rows = []
    columns = {"City": "city", "Payment mode": "payment_mode", "Weather": "weather"}
    for title, segment in segments_of(test, columns).items():
        for name, row in fairness.group_rates(segment, flagged, cancelled).iterrows():
            rows.append({"Split by": title, "Segment": name, "Orders": int(row["orders"]),
                         "Flagged": f"{row['selection']:.1%}",
                         "Cancelled": f"{row['cancelled'] / row['orders']:.1%}",
                         "Cancellations flagged": f"{int(row['caught'])} of {int(row['cancelled'])}",
                         "Completed orders flagged": f"{row['fpr']:.1%}",
                         "Flags that were right": f"{row['precision']:.1%}"})
    details = details_table(served, f"probability of cancellation, and a flag from {models.threshold}",
                            "logistic regression")
    tables = {"card_details": details,
              "card_data": data_table({"training": train, "test": test}, "Cancelled",
                                      lambda orders: f"{orders[served.target].mean():.1%}"),
              "card_metrics": metrics, "card_segments": pd.DataFrame(rows)}
    return tables, result


def main() -> None:
    models = serving.load_models()
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    eta = eta_tables(models.eta, train, test)
    cancel, result = cancel_tables(models, train, test)
    for path, tables in ((ETA_CARD, eta), (CANCEL_CARD, cancel)):
        for name, table in tables.items():
            markdown = reporting.to_markdown(table)
            reporting.write_section(path, name, markdown)
            print(f"{path}, {name}\n{markdown}\n")
    ours = eta["card_metrics"].iloc[0]
    print(f"FINAL: test set: ETA RMSE {ours['RMSE (min)']} min, {ours[f'At most {WITHIN_MINUTES} min off']} at most "
          f"{WITHIN_MINUTES} min off; cancellation PR-AUC {cancel['card_metrics'].iloc[0]['Value']}, recall "
          f"{result['Recall']:.1%}, precision {result['Precision']:.1%} at threshold {models.threshold}")


if __name__ == "__main__":
    main()
