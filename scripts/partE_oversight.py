"""Part E, task 6 (iv): which orders get a message, and which get a call from a support agent?

Run from the repository root:
    PYTHONPATH=. python scripts/partE_oversight.py

Reads the cost sweep of Part B (experiments/cancel_threshold_sweep.csv: out-of-fold predictions of the
training set) and writes the generated tables of section 6.3 of
reports/partE_serving_and_responsible_ai.md. Three bands of cancellation risk:
- low, below the released threshold (the cheapest threshold of the sweep): no action;
- middle, from the threshold to the call edge: a confirmation message;
- high, from the call edge: a call from a support agent.
Three call edges are compared on the training set (decision D24: option B). The policy with the chosen edge
is then measured once on the test set, which had no part in the choice.
Costs as in the sweep: a cancellation that happens costs INR 120, a call to a customer who would not have
cancelled costs INR 15, and a call prevents the cancellation. New assumptions: a message costs nothing and
prevents only a share of the cancellations (MESSAGE_SHARES, because no data say how large that share is).
"""
import json

import pandas as pd

from app import serving
from src import cancel_models, reporting

REPORT = "reports/partE_serving_and_responsible_ai.md"
SWEEP = "experiments/cancel_threshold_sweep.csv"
CALL_EDGES = {"A": 0.20, "B": 0.25, "C": 0.33}
CHOSEN = "B"
MESSAGE_SHARES = {"a quarter": 0.25, "half": 0.50, "three quarters": 0.75}
ALL_SHARES = {"none": 0.0, **MESSAGE_SHARES, "all": 1.0}
POLICY_SHARE = "half"  # the policy table shows the costs for this share
POLICY = {"low": ("no action", "cancellations that are missed"),
          "middle": ("confirmation message", "cancellations that the message does not prevent"),
          "high": ("call from a support agent", "calls to customers who would not have cancelled")}


def load_sweep() -> tuple[pd.DataFrame, float]:
    """The sweep with one row per threshold, and the released threshold, which must be its cheapest one."""
    sweep = pd.read_csv(SWEEP)
    sweep.index = sweep["Threshold"].round(2)
    with open("models/cancel_threshold.json", encoding="utf-8") as file:
        threshold = json.load(file)["threshold"]
    cheapest = sweep["Cost per 1,000 orders (INR)"].idxmin()
    if cheapest != threshold:
        raise ValueError(f"the released threshold is {threshold}, the cheapest of the sweep is {cheapest}")
    return sweep, threshold


def bands(sweep: pd.DataFrame, threshold: float, edge: float) -> pd.DataFrame:
    """Per band and per 1,000 orders: all orders, and those that were cancelled."""
    per_1000 = 1000 / sweep.loc[threshold, ["TN", "FP", "FN", "TP"]].sum()
    flagged, high = sweep.loc[threshold], sweep.loc[edge]
    counts = pd.DataFrame({
        "orders": [flagged["TN"] + flagged["FN"],
                   flagged["FP"] + flagged["TP"] - high["FP"] - high["TP"],
                   high["FP"] + high["TP"]],
        "cancelled": [flagged["FN"], flagged["TP"] - high["TP"], high["TP"]]}, index=["low", "middle", "high"])
    return counts * per_1000


def band_costs(per_band: pd.DataFrame, message_share: float) -> pd.Series:
    """INR per 1,000 orders in each band, if a message prevents this share of the cancellations."""
    cancelled = per_band["cancelled"]
    return pd.Series({
        "low": cancelled["low"] * cancel_models.COST_FALSE_NEGATIVE,
        "middle": cancelled["middle"] * (1 - message_share) * cancel_models.COST_FALSE_NEGATIVE,
        "high": (per_band.loc["high", "orders"] - cancelled["high"]) * cancel_models.COST_FALSE_POSITIVE})


def options_table(sweep: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    for option, edge in CALL_EDGES.items():
        per_band = bands(sweep, threshold, edge)
        orders, cancelled = per_band["orders"], per_band["cancelled"]
        rows.append({"Option": option, "Call from a risk of": f"{edge:.2f}",
                     "Messages per 1,000 orders": f"{orders['middle']:.1f}",
                     "Calls per 1,000 orders": f"{orders['high']:.1f}",
                     "Calls where the order was really cancelled": f"{cancelled['high'] / orders['high']:.1%}",
                     "Cancellations that get a call, of all": f"{cancelled['high'] / cancelled.sum():.1%}"})
    return pd.DataFrame(rows)


def costs_table(sweep: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """The cost of each option, and the cheapest call edge among all thresholds of the sweep."""
    def cost(edge: float, share: float) -> float:
        return band_costs(bands(sweep, threshold, edge), share).sum()

    rows = []
    for name, share in MESSAGE_SHARES.items():
        all_costs = pd.Series({edge: cost(edge, share) for edge in sweep.index if edge >= threshold})
        rows.append({"A message prevents": f"{name} of the cancellations",
                     **{f"{option} (INR)": f"{cost(edge, share):,.0f}" for option, edge in CALL_EDGES.items()},
                     "Cheapest call edge of the sweep": f"{all_costs.idxmin():.2f} (INR {all_costs.min():,.0f})"})
    return pd.DataFrame(rows)


def extra_costs_table(sweep: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """How much more each option costs than the cheapest of the three, also if messages prevent none or all."""
    rows = []
    for name, share in ALL_SHARES.items():
        costs = pd.Series({option: band_costs(bands(sweep, threshold, edge), share).sum()
                           for option, edge in CALL_EDGES.items()})
        rows.append({"A message prevents": f"{name} of the cancellations",
                     **{f"{option} (INR)": f"{extra:,.0f}" for option, extra in (costs - costs.min()).items()}})
    return pd.DataFrame(rows)


def test_counts(thresholds: list[float]) -> pd.DataFrame:
    """The confusion counts of the released model on the test set, in the form of the sweep."""
    test = pd.read_csv("data/test.csv")
    cancel = serving.load_models().cancel
    risk = cancel.pipeline.predict_proba(cancel_models.model_input(test))[:, 1]
    return pd.DataFrame([cancel_models.results_at_threshold(test[cancel.target], risk, value)
                         for value in thresholds], index=thresholds)


def policy_table(counts: pd.DataFrame, threshold: float, edge: float) -> pd.DataFrame:
    per_band = bands(counts, threshold, edge)
    costs = band_costs(per_band, MESSAGE_SHARES[POLICY_SHARE])
    risks = {"low": f"below {threshold:.2f}", "middle": f"{threshold:.2f} to below {edge:.2f}",
             "high": f"{edge:.2f} or more"}
    rows = [{"Risk band": f"{band} ({risks[band]})", "Action": action,
             "Orders per 1,000": f"{per_band.loc[band, 'orders']:.1f}",
             "Of these, cancelled": f"{per_band.loc[band, 'cancelled']:.1f} "
                                    f"({per_band.loc[band, 'cancelled'] / per_band.loc[band, 'orders']:.1%})",
             "Cost per 1,000 orders (INR)": f"{costs[band]:,.0f}", "What the cost is": reason}
            for band, (action, reason) in POLICY.items()]
    orders, cancelled = per_band.sum()
    rows.append({"Risk band": "all orders", "Action": "", "Orders per 1,000": f"{orders:,.1f}",
                 "Of these, cancelled": f"{cancelled:.1f} ({cancelled / orders:.1%})",
                 "Cost per 1,000 orders (INR)": f"{costs.sum():,.0f}",
                 "What the cost is": f"without any action: {cancelled * cancel_models.COST_FALSE_NEGATIVE:,.0f}"})
    return pd.DataFrame(rows)


def main() -> None:
    sweep, threshold = load_sweep()
    edge = CALL_EDGES[CHOSEN]
    test = test_counts([threshold, edge])
    tables = {"oversight_options": options_table(sweep, threshold), "oversight_costs": costs_table(sweep, threshold),
              "oversight_extra_costs": extra_costs_table(sweep, threshold),
              "oversight_policy": policy_table(sweep, threshold, edge),
              "oversight_test": policy_table(test, threshold, edge)}
    for name, table in tables.items():
        markdown = reporting.to_markdown(table)
        reporting.write_section(REPORT, name, markdown)
        print(f"{name}\n{markdown}\n")
    results = []
    for name, counts in (("training set (out of fold)", sweep), ("test set", test)):
        per_band = bands(counts, threshold, edge)
        cost = band_costs(per_band, MESSAGE_SHARES[POLICY_SHARE]).sum()
        results.append(f"{name} {per_band.loc['low', 'orders']:.1f} no action, {per_band.loc['middle', 'orders']:.1f} "
                       f"message, {per_band.loc['high', 'orders']:.1f} call, INR {cost:,.0f}")
    print(f"FINAL: per 1,000 orders, if a message prevents {POLICY_SHARE} of the cancellations: {'; '.join(results)}")


if __name__ == "__main__":
    main()
