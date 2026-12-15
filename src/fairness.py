"""How a yes-or-no flag treats groups of orders (Part E, task 6): used for the fairness tables of the
cities (scripts/partE_fairness.py) and for the segments of the cancellation model card
(scripts/partE_model_cards.py).
"""
import pandas as pd


def group_rates(group: pd.Series, flagged: pd.Series, cancelled: pd.Series) -> pd.DataFrame:
    """One row per group: the counts of orders, flags and cancellations, and four rates.

    selection: share of the orders that are flagged; tpr (true-positive rate): share of the cancellations
    that are flagged; fpr (false-positive rate): share of the completed orders that are flagged;
    precision: share of the flags that were right.
    """
    orders = pd.DataFrame({"flagged": flagged, "cancelled": cancelled, "caught": flagged & cancelled})
    counts = orders.groupby(group).sum().assign(orders=orders.groupby(group).size())
    counts["selection"] = counts["flagged"] / counts["orders"]
    counts["tpr"] = counts["caught"] / counts["cancelled"]
    counts["fpr"] = (counts["flagged"] - counts["caught"]) / (counts["orders"] - counts["cancelled"])
    counts["precision"] = counts["caught"] / counts["flagged"]
    return counts


def measures(rates: pd.DataFrame) -> dict[str, float]:
    """Demographic parity difference, equal-opportunity difference and selection ratio of these groups."""
    return {"parity": rates["selection"].max() - rates["selection"].min(),
            "opportunity": rates["tpr"].max() - rates["tpr"].min(),
            "ratio": rates["selection"].min() / rates["selection"].max()}
