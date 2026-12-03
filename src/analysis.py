"""Analysis of the imputed training orders (Part A, tasks 5 and 6).

Task 5 joins the orders to the restaurant and customer tables and summarises delivery time and
cancellations with pandas. Task 6 recomputes the same two summaries with plain NumPy arrays
(Boolean masks and sums along an axis, no loop over rows) to prove both give the same numbers.
"""
import numpy as np
import pandas as pd

# Fixed row and column order for every city-by-weather table, so the pandas and NumPy
# results line up position by position.
CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]
LATE_MIN = 60  # a delivery taking longer than this many minutes counts as late

# Task 7: candidate features for "most correlated with delivery_time_min", in three groups.
ORDER_FEATURES = ["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
                  "promo_used"]                                         # group A
LOOKUP_FEATURES = ["rating", "avg_prep_min", "price_tier", "monthly_orders",
                   "avg_order_value_inr", "promo_share", "late_night_share"]  # group B
ENCODED_FEATURES = ["weather_severity", "is_rain", "is_heavy_rain", "hour",
                    "is_peak_19_21"]                                          # group C

# Decision D1 (docs/decisions.md): the top three come from the order's own numeric columns
# plus weather as a severity score, measured before imputation. Every other candidate is still
# listed in the report, so nothing is hidden.
TOP3_CANDIDATES = ORDER_FEATURES + ["weather_severity"]
WEATHER_SEVERITY = {"clear": 0, "rain": 1, "heavy_rain": 2}


# ---------- task 5: merge, then summarise with pandas ----------

def merge_with_lookups(orders: pd.DataFrame, restaurants: pd.DataFrame,
                       customers: pd.DataFrame) -> pd.DataFrame:
    """Left-join the orders to restaurants and customers, and check every order found a match.

    validate="many_to_one" makes pandas raise an error if restaurant_id or customer_id were
    repeated in the lookup table (which would silently duplicate orders). The customer's city
    arrives as city_cust; it must equal the order's cleaned city, which independently checks the
    city cleaning, and it is then dropped so no duplicate city column is left.
    """
    merged = orders.merge(restaurants, on="restaurant_id", how="left",
                          validate="many_to_one", indicator="_merge_restaurant")
    merged = merged.merge(customers, on="customer_id", how="left", suffixes=("", "_cust"),
                          validate="many_to_one", indicator="_merge_customer")

    assert (merged["_merge_restaurant"] != "left_only").all(), "some orders have no restaurant"
    assert (merged["_merge_customer"] != "left_only").all(), "some orders have no customer"
    assert len(merged) == len(orders), "the merge changed the number of orders"
    assert (merged["city"] == merged["city_cust"]).all(), "order city differs from customer city"
    return merged.drop(columns="city_cust")


def city_weather_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """Mean delivery time, order count and cancellation rate for each city and weather."""
    summary = (merged.groupby(["city", "weather"])
               .agg(mean_delivery_min=("delivery_time_min", "mean"),
                    orders=("order_id", "count"),
                    cancellation_rate=("cancelled", "mean"))
               .reset_index())
    # Put the weather in its natural order (clear, rain, heavy_rain) instead of alphabetical.
    summary["weather"] = pd.Categorical(summary["weather"], categories=WEATHERS, ordered=True)
    return summary.sort_values(["city", "weather"]).reset_index(drop=True)


def late_share_by_city(merged: pd.DataFrame) -> pd.Series:
    """Percentage of each city's orders with delivery_time_min above LATE_MIN."""
    is_late = merged["delivery_time_min"] > LATE_MIN
    return (is_late.groupby(merged["city"]).mean() * 100).reindex(CITIES)


# ---------- task 6: the same two summaries with NumPy ----------

def numpy_late_share(delivery: np.ndarray, city: np.ndarray) -> np.ndarray:
    """Percentage of late orders per city, in CITIES order, with Boolean masks only.

    in_city has one row per order and one column per city: True where the order is in that
    city. Summing down the rows (axis=0) counts orders per city, with no loop over rows.
    """
    in_city = city[:, None] == np.array(CITIES)  # shape (orders, 5)
    is_late = delivery > LATE_MIN                 # shape (orders,)
    late_in_city = in_city & is_late[:, None]     # shape (orders, 5)
    return 100 * late_in_city.sum(axis=0) / in_city.sum(axis=0)


def numpy_mean_matrix(delivery: np.ndarray, city: np.ndarray,
                      weather: np.ndarray) -> np.ndarray:
    """5 x 3 matrix of mean delivery time (rows: CITIES, columns: WEATHERS) with masks only.

    in_cell[i, c, w] is True when order i is in city c and has weather w. Summing delivery
    times and counts down axis 0 gives a total and a count for every (city, weather) cell;
    their ratio is the mean.
    """
    in_city = city[:, None] == np.array(CITIES)          # shape (orders, 5)
    in_weather = weather[:, None] == np.array(WEATHERS)  # shape (orders, 3)
    in_cell = in_city[:, :, None] & in_weather[:, None, :]  # shape (orders, 5, 3)
    totals = (in_cell * delivery[:, None, None]).sum(axis=0)  # shape (5, 3)
    counts = in_cell.sum(axis=0)                              # shape (5, 3)
    return totals / counts


# ---------- task 7: exploratory analysis on the training set ----------

def skewness_table(train: pd.DataFrame,
                   cols=("delivery_time_min", "order_value_inr")) -> pd.DataFrame:
    """Skewness of each column before and after a log transform.

    np.log1p(x) is log(1 + x): safe even if a value were 0, and practically the same as log(x)
    for values this large. Skewness 0 means symmetric; above 0 means a long right tail.
    """
    return pd.DataFrame([
        {"Column": col,
         "Skewness": float(train[col].skew()),
         "Skewness after log(1 + x)": float(np.log1p(train[col]).skew())}
        for col in cols
    ])


def add_encoded_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Group C candidates: weather turned into numbers, and the hour the order was placed.

    weather_severity puts the three weather types in order (clear 0, rain 1, heavy rain 2), so
    one column carries all of the weather. is_rain and is_heavy_rain are 0/1 flags. A missing
    weather stays missing in all three (it is not counted as 0).
    """
    df = df.copy()
    hour = pd.to_datetime(df["order_ts"]).dt.hour
    df["hour"] = hour
    df["is_peak_19_21"] = hour.between(19, 21).astype(int)
    df["weather_severity"] = df["weather"].map(WEATHER_SEVERITY)
    for weather in ["rain", "heavy_rain"]:
        df[f"is_{weather}"] = (df["weather"] == weather).astype(float).where(df["weather"].notna())
    return df


def correlations_with_delivery(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of every candidate column with delivery_time_min, strongest first.

    pandas' corr() leaves out rows where either value is missing, so on data that has not
    been imputed each correlation uses only the real, observed values.
    """
    groups = [("A: the order's own column", ORDER_FEATURES),
              ("B: joined restaurant or customer column", LOOKUP_FEATURES),
              ("C: encoded or derived column", ENCODED_FEATURES)]
    table = pd.DataFrame([
        {"Candidate": col, "Group": group, "r": float(df[col].corr(df["delivery_time_min"]))}
        for group, cols in groups for col in cols
    ])
    return table.sort_values("r", key=abs, ascending=False).reset_index(drop=True)
