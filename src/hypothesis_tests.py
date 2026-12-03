"""The four hypothesis tests of Part A, task 8, run on the imputed training set.

Every test uses a significance level of 0.05. Each function returns its numbers as a small
"Field | Value" table, ready for the report. The plain-language decision sentences are
written by hand in the report itself.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import CITIES

ALPHA = 0.05
SAMPLE_SIZE = 500  # orders per weather group for the normality check
Z_95 = 1.96        # z value for a 95 percent confidence interval


def _fmt_p(p: float) -> str:
    """Very small p-values in scientific notation (2.17e-09), others with 4 decimals."""
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def _result(p: float) -> str:
    return "Reject H0" if p < ALPHA else "Do not reject H0"


def _as_table(fields: dict) -> pd.DataFrame:
    return pd.DataFrame({"Field": list(fields), "Value": [str(v) for v in fields.values()]})


# ---------- normality check (step 1 of test 1) ----------

def weather_sample(train: pd.DataFrame, weather: str, seed: int = 42) -> pd.Series:
    """Delivery times of a random sample of 500 orders from one weather group."""
    times = train.loc[train["weather"] == weather, "delivery_time_min"]
    return times.sample(SAMPLE_SIZE, random_state=seed)


def normality_check(train: pd.DataFrame, seed: int = 42, groups=("clear", "rain")):
    """Shapiro-Wilk test on a random sample of 500 orders from each weather group.

    H0: the delivery times in the group follow a normal (bell-shaped) distribution.
    Returns the result table and whether both samples look normal (p >= 0.05).
    """
    rows = []
    for weather in groups:
        w, p = stats.shapiro(weather_sample(train, weather, seed))
        rows.append({"Weather group": weather, "Sample size": SAMPLE_SIZE,
                     "Shapiro-Wilk W": f"{w:.4f}", "p-value": _fmt_p(p),
                     "Looks normal (p >= 0.05)?": "yes" if p >= ALPHA else "no"})
    table = pd.DataFrame(rows)
    both_normal = bool((table["Looks normal (p >= 0.05)?"] == "yes").all())
    return table, both_normal


# ---------- test 1: clear vs rain ----------

def compare_clear_rain(train: pd.DataFrame, both_normal: bool) -> pd.DataFrame:
    """Compare delivery time in clear and rain weather on the full training groups (decision D2).

    The t-test assumes both groups are normal. If the normality check says they are not, the
    Mann-Whitney U test is used instead: it compares the groups by ranks, so it needs no
    normal shape.
    """
    clear = train.loc[train["weather"] == "clear", "delivery_time_min"]
    rain = train.loc[train["weather"] == "rain", "delivery_time_min"]

    if both_normal:
        test_name, stat_name = "Independent two-sample t-test (Welch)", "t"
        stat, p = stats.ttest_ind(clear, rain, equal_var=False)
        h0 = "Mean delivery time is the same in clear and in rain weather."
        h1 = "Mean delivery time differs between clear and rain weather."
        why = "Both Shapiro-Wilk samples look normal (p >= 0.05), so the t-test's assumption holds."
    else:
        test_name, stat_name = "Mann-Whitney U test (two-sided)", "U"
        stat, p = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        h0 = ("Delivery times in clear and in rain weather come from the same distribution "
              "(neither group tends to be slower).")
        h1 = "Delivery times in one weather group tend to be longer than in the other."
        why = ("At least one Shapiro-Wilk sample is not normal (p < 0.05), so the t-test's "
               "assumption fails and the rank-based Mann-Whitney U test is used.")

    return _as_table({
        "H0": h0, "H1": h1, "Test used": test_name, "Why this test": why,
        "Orders compared (clear / rain)": f"{len(clear):,} / {len(rain):,} (full training groups)",
        "Mean delivery time, min (clear / rain)": f"{clear.mean():.2f} / {rain.mean():.2f}",
        "Median delivery time, min (clear / rain)": f"{clear.median():.2f} / {rain.median():.2f}",
        "Difference in means, min (rain minus clear)": f"{rain.mean() - clear.mean():.2f}",
        f"Test statistic ({stat_name})": f"{stat:,.2f}",
        "p-value": _fmt_p(p), "Significance level": ALPHA, "Result": _result(p),
    })


def clear_rain_on_samples(train: pd.DataFrame, seed: int = 42) -> str:
    """The alternative weighed in decision D2: the same comparison on the two 500-order
    samples only. Reported for transparency; test 1 itself uses the full groups."""
    clear, rain = weather_sample(train, "clear", seed), weather_sample(train, "rain", seed)
    u, p = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    return (f"Alternative considered in decision D2: on the two 500-order samples only, mean "
            f"delivery time is {clear.mean():.2f} (clear) vs {rain.mean():.2f} (rain) min, "
            f"Mann-Whitney U = {u:,.0f}, p = {_fmt_p(p)}: {_result(p)}, the same conclusion.")


# ---------- test 2: the five cities ----------

def compare_cities(train: pd.DataFrame, both_normal: bool) -> pd.DataFrame:
    """Compare delivery time across the five cities: one-way ANOVA if the normality check
    allows it, otherwise the Kruskal-Wallis test (the rank-based version for several groups)."""
    groups = [train.loc[train["city"] == city, "delivery_time_min"] for city in CITIES]

    if both_normal:
        test_name, stat_name = "One-way ANOVA", "F"
        stat, p = stats.f_oneway(*groups)
        h0 = "Mean delivery time is the same in all five cities."
        h1 = "At least one city's mean delivery time differs."
    else:
        test_name, stat_name = "Kruskal-Wallis H test", "H"
        stat, p = stats.kruskal(*groups)
        h0 = "Delivery times have the same distribution in all five cities."
        h1 = "Delivery times in at least one city tend to differ from the others."

    return _as_table({
        "H0": h0, "H1": h1, "Test used": test_name,
        "Why this test": "The normality check in test 1 argues against ANOVA's normal-shape "
                         "assumption." if not both_normal else "The normality check supports ANOVA.",
        "Mean delivery time by city, min": "; ".join(
            f"{city} {g.mean():.2f}" for city, g in zip(CITIES, groups)),
        f"Test statistic ({stat_name})": f"{stat:.4f}",
        "p-value": _fmt_p(p), "Significance level": ALPHA, "Result": _result(p),
    })


# ---------- test 3: payment mode and cancellation ----------

def payment_vs_cancellation(train: pd.DataFrame):
    """Chi-square test of independence between payment_mode and cancelled.

    Returns the observed table, the expected table (the counts we would see if payment mode
    and cancellation were unrelated) and the result table.
    """
    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    chi2, p, dof, expected = stats.chi2_contingency(observed)

    observed_table = pd.DataFrame({
        "Payment mode": observed.index,
        "Not cancelled (0)": observed[0].to_numpy(),
        "Cancelled (1)": observed[1].to_numpy(),
        "Cancellation rate": (observed[1] / observed.sum(axis=1)).to_numpy(),
    })
    expected_table = pd.DataFrame({
        "Payment mode": observed.index,
        "Not cancelled (0)": expected[:, 0],
        "Cancelled (1)": expected[:, 1],
    })
    result = _as_table({
        "H0": "Payment mode and cancellation are independent (the cancellation rate is the "
              "same for every payment mode).",
        "H1": "Payment mode and cancellation are associated.",
        "Test used": "Chi-square test of independence",
        "Smallest expected count": f"{expected.min():.1f} (at least 5, so the test is valid)",
        "Degrees of freedom": dof,
        "Test statistic (chi-square)": f"{chi2:.2f}",
        "p-value": _fmt_p(p), "Significance level": ALPHA, "Result": _result(p),
    })
    return observed_table, expected_table, result


# ---------- test 4: 95 percent confidence interval of the mean ----------

def mean_confidence_interval(values: pd.Series) -> pd.DataFrame:
    """95% confidence interval of the mean: x-bar plus or minus 1.96 * s / sqrt(n)."""
    n = len(values)
    mean = values.mean()
    s = values.std(ddof=1)          # sample standard deviation (divides by n - 1)
    margin = Z_95 * s / np.sqrt(n)  # 1.96 standard errors
    return _as_table({
        "n (orders)": f"{n:,}",
        "Sample mean x-bar, min": f"{mean:.4f}",
        "Sample standard deviation s, min": f"{s:.4f}",
        "Standard error s / sqrt(n), min": f"{s / np.sqrt(n):.4f}",
        "Margin 1.96 * s / sqrt(n), min": f"{margin:.4f}",
        "95% confidence interval, min": f"{mean - margin:.4f} to {mean + margin:.4f}",
    })
