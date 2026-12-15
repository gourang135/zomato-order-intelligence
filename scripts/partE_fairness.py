"""Part E, task 6 (i): does the cancellation flag treat the five cities alike?

Run from the repository root:
    PYTHONPATH=. python scripts/partE_fairness.py

Writes the generated tables of section 6.1 of reports/partE_serving_and_responsible_ai.md:
- on the test set, at the released threshold: per city the selection rate (share of orders flagged), the
  true-positive rate (share of cancellations flagged), the false-positive rate (share of completed orders
  flagged) and the precision (share of flags that were right);
- the demographic parity difference, the equal-opportunity difference and the selection ratio;
- three possible mitigations, compared on out-of-fold predictions of the training set (decision D22).
The test set measures the released model; it is not used to choose a mitigation.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

from app import serving
from src import cancel_models, fairness, reporting

REPORT = "reports/partE_serving_and_responsible_ai.md"
MIN_SELECTION_RATIO = 0.80


def rates_table(rates: pd.DataFrame, training_rate: pd.Series) -> pd.DataFrame:
    rows = []
    for city, row in rates.iterrows():
        caught, cancelled = int(row["caught"]), int(row["cancelled"])
        interval = binomtest(caught, cancelled).proportion_ci(method="wilson")
        rows.append({
            "City": city, "Orders": int(row["orders"]), "Cancelled": cancelled,
            "Selection rate": row["selection"],
            "True-positive rate": f"{row['tpr']:.4f} ({caught} of {cancelled})",
            "95% interval of the TPR": f"{interval.low:.2f} to {interval.high:.2f}",
            "False-positive rate": row["fpr"], "Precision": row["precision"],
            "Cancellation rate, test": f"{cancelled / row['orders']:.1%}",
            "Cancellation rate, training": f"{training_rate[city]:.1%}"})
    return pd.DataFrame(rows)


def measures_table(rates: pd.DataFrame) -> pd.DataFrame:
    found = fairness.measures(rates)
    most, least = rates["selection"].idxmax(), rates["selection"].idxmin()
    best, worst = rates["tpr"].max(), rates["tpr"].min()
    verdict = "flagged (below 0.80)" if found["ratio"] < MIN_SELECTION_RATIO else "not flagged"
    return pd.DataFrame([
        ("Demographic parity difference", "highest minus lowest selection rate", f"{found['parity']:.4f}",
         f"{most} {rates['selection'].max():.4f}, {least} {rates['selection'].min():.4f}"),
        ("Equal-opportunity difference", "highest minus lowest true-positive rate",
         f"{found['opportunity']:.4f}",
         f"{' and '.join(rates.index[rates['tpr'] == best])} {best:.4f}, "
         f"{' and '.join(rates.index[rates['tpr'] == worst])} {worst:.4f}"),
        ("Selection ratio", "lowest divided by highest selection rate", f"{found['ratio']:.4f}", verdict),
    ], columns=["Measure", "Meaning", "Value", "Cities or verdict"])


def out_of_fold_risk(models: serving.Models, train: pd.DataFrame) -> pd.Series:
    risk = cross_val_predict(clone(models.cancel.pipeline), cancel_models.model_input(train),
                             train[models.cancel.target], cv=cancel_models.CV_FOLDS, method="predict_proba")
    return pd.Series(risk[:, 1], index=train.index)


def mitigation_table(models: serving.Models, train: pd.DataFrame) -> pd.DataFrame:
    """The released model and three mitigations on the same out-of-fold training orders."""
    cancelled = train[models.cancel.target] == 1
    risk = out_of_fold_risk(models, train)
    # With one value for every order, the one-hot encoder (first category dropped) makes no city column.
    risk_without_city = out_of_fold_risk(models, train.assign(city="one city"))
    flagged = risk >= models.threshold

    def own_thresholds(risks: pd.Series, share: float) -> pd.Series:
        """Per city the threshold that the given share of these risks reaches, as one value per order."""
        return train["city"].map(risks.groupby(train["city"]).quantile(1 - share))

    options = {
        "Released model": flagged,
        "A. Train without city": risk_without_city >= models.threshold,
        "B. A threshold per city, same share of orders flagged": risk >= own_thresholds(risk, flagged.mean()),
        "C. A threshold per city, same share of cancellations caught":
            risk >= own_thresholds(risk[cancelled], flagged[cancelled].mean()),
    }
    rows = []
    for name, flags in options.items():
        found = fairness.measures(fairness.group_rates(train["city"], flags, cancelled))
        missed, needless = int((cancelled & ~flags).sum()), int((flags & ~cancelled).sum())
        cost = cancel_models.COST_FALSE_NEGATIVE * missed + cancel_models.COST_FALSE_POSITIVE * needless
        rows.append({"Option": name, "Selection ratio": found["ratio"],
                     "Demographic parity difference": found["parity"],
                     "Equal-opportunity difference": found["opportunity"],
                     "Orders flagged": int(flags.sum()),
                     "Cancellations caught": f"{flags[cancelled].mean():.1%}",
                     "Cost per 1,000 orders (INR)": round(1000 * cost / len(train))})
    return pd.DataFrame(rows)


def main() -> None:
    models = serving.load_models()
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    risk = models.cancel.pipeline.predict_proba(cancel_models.model_input(test))[:, 1]
    rates = fairness.group_rates(test["city"], pd.Series(risk >= models.threshold, index=test.index),
                       test[models.cancel.target] == 1)
    training_rate = train.groupby("city")[models.cancel.target].mean()
    tables = {"fairness_by_city": rates_table(rates, training_rate),
              "fairness_measures": measures_table(rates),
              "fairness_mitigations": mitigation_table(models, train)}
    for name, table in tables.items():
        print(f"{name}\n{table.to_string(index=False)}\n")
        reporting.write_section(REPORT, name, reporting.to_markdown(table))
    found = fairness.measures(rates)
    print(f"FINAL: test set at threshold {models.threshold}: demographic parity difference "
          f"{found['parity']:.4f}, equal-opportunity difference {found['opportunity']:.4f}, selection ratio "
          f"{found['ratio']:.4f} ({'below' if found['ratio'] < MIN_SELECTION_RATIO else 'at least'} 0.80)")


if __name__ == "__main__":
    main()
