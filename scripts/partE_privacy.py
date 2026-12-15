"""Part E, task 6 (ii): which columns of the data files could tell who a customer is?

Run from the repository root:
    PYTHONPATH=. python scripts/partE_privacy.py

Writes the generated tables of section 6.2 of reports/partE_serving_and_responsible_ai.md:
- every column of the six CSV files and every key of the two JSON files that data/generate_data.py writes,
  classified as direct identifier, quasi-identifier or non-identifying (CLASSES below, judged by hand). The
  script stops if a column is missing from CLASSES or CLASSES names one that does not exist;
- how many orders, customers or users are the only match for what someone might know about them;
- the evidence for decision D23: whether an order id stored as a hash can be turned back into the order id.
"""
import hashlib
import hmac
import json
import secrets

import pandas as pd

from src import reporting

REPORT = "reports/partE_serving_and_responsible_ai.md"
DIRECT, QUASI, NON = "Direct identifier", "Quasi-identifier", "Non-identifying"
ID_LIMIT = 1_000_000  # every order id has six digits, so trying all smaller numbers finds each one

CLASSES = {
    "orders.csv": {
        "order_id": (DIRECT, "Points to one order, and so to the customer who placed it."),
        "customer_id": (DIRECT, "Points to one customer account and links all its orders."),
        "restaurant_id": (QUASI, "Where the customer ordered; the restaurant and people nearby can know it."),
        "order_ts": (QUASI, "When the customer ordered, to the minute."),
        "city": (QUASI, "Where the customer lives; many people share it, but it narrows the search."),
        "items": (QUASI, "The size of the order, which the restaurant and the people at home can know."),
        "order_value_inr": (QUASI, "The amount also appears on a bank or wallet statement."),
        "distance_km": (QUASI, "With the restaurant, it puts the delivery address on a circle around it."),
        "prep_time_min": (NON, "About the kitchen, measured inside the company."),
        "rider_load": (NON, "About the rider's work at that moment; no rider is named or numbered."),
        "weather": (NON, "The same for everyone in the city at that time."),
        "payment_mode": (QUASI, "How the customer pays; people around the customer can know it."),
        "promo_used": (NON, "Yes or no, shared by thousands of orders and not visible to outsiders."),
        "delivery_time_min": (NON, "Measured inside the company; almost every value belongs to several orders."),
        "cancelled": (NON, "Yes or no: it does not tell who, but it is private once linked to a customer."),
        "refund_issued": (NON, "Yes or no: it does not tell who, but it is private once linked to a customer."),
    },
    "customers.csv": {
        "customer_id": (DIRECT, "Points to one customer account."),
        "city": (QUASI, "Where the customer lives."),
        "monthly_orders": (QUASI, "A habit of one customer; the four habits together are different for everyone."),
        "avg_order_value_inr": (QUASI, "A habit; most customers have a value that nobody else has."),
        "promo_share": (QUASI, "A habit; identifying only together with the others."),
        "late_night_share": (QUASI, "A habit that people at home can know."),
    },
    "restaurants.csv": {
        "restaurant_id": (NON, "Points to a business, not to a person."),
        "cuisine": (NON, "Public information about a business."),
        "rating": (NON, "Public information about a business (an average, not one person's opinion)."),
        "avg_prep_min": (NON, "About the kitchen of a business."),
        "price_tier": (NON, "Public information about a business."),
    },
    "interactions.csv": {
        "user_id": (DIRECT, "Points to one user account (a separate panel, not the customer_id)."),
        "restaurant_id": (QUASI, "The list of restaurants that one user rated is almost always unique."),
        "rating": (QUASI, "One person's opinion; with the restaurant it can match a public review."),
    },
    "tickets.csv": {
        "ticket_id": (DIRECT, "Points to one support request, and so to the customer who wrote it."),
        "text": (DIRECT, "Free text: a customer can type a name, a phone number or an address."),
        "category": (NON, "One of six topics."),
    },
    "anomaly_truth.csv": {
        "order_id": (DIRECT, "Points to one order, and so to the customer who placed it."),
    },
    "help_center.json": {
        "doc_id": (NON, "The number of a company policy."),
        "text": (NON, "The text of a company policy, the same for every customer."),
    },
    "golden_set.json": {
        "question": (NON, "Written for testing, not by a customer. A real one is classed as ticket text."),
        "expected_doc_id": (NON, "The number of a company policy."),
    },
}


def columns_of(file: str) -> list[str]:
    """The columns of a CSV file, or the keys of the entries of a JSON file."""
    if file.endswith(".csv"):
        return pd.read_csv(f"data/{file}", nrows=0).columns.tolist()
    with open(f"data/{file}", encoding="utf-8") as source:
        return list(dict.fromkeys(key for entry in json.load(source) for key in entry))


def check_coverage() -> None:
    """Every column is classified, and nothing is classified that does not exist."""
    for file, classes in CLASSES.items():
        if set(classes) != set(columns_of(file)):
            raise ValueError(f"{file}: CLASSES has {sorted(classes)}, the file has {sorted(columns_of(file))}")
    for file in ("train.csv", "test.csv", "train_imputed.csv", "test_imputed.csv"):
        extra = set(columns_of(file)) ^ set(CLASSES["orders.csv"])
        if extra != {"is_value_outlier"}:
            raise ValueError(f"{file}: unexpected difference from orders.csv: {sorted(extra)}")


def classes_table() -> pd.DataFrame:
    return pd.DataFrame([{"File": file, "Column or key": column, "Class": kind, "Why": why}
                         for file, classes in CLASSES.items() for column, (kind, why) in classes.items()])


def summary_table(classes: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(classes["File"], classes["Class"]).loc[list(CLASSES), [DIRECT, QUASI, NON]]
    counts.loc["All eight files"] = counts.sum()
    counts.insert(0, "Columns or keys", counts.sum(axis=1))
    return counts.rename_axis("File").reset_index()


def only_match(values: pd.DataFrame | pd.Series) -> float:
    """The share of rows whose combination of values no other row has."""
    return float((~values.duplicated(keep=False)).mean())


def singling_out_table(orders: pd.DataFrame) -> pd.DataFrame:
    customers = pd.read_csv("data/customers.csv")
    ratings = pd.read_csv("data/interactions.csv").sort_values("restaurant_id")
    rated = ratings.groupby("user_id")["restaurant_id"].agg(tuple)
    time = pd.to_datetime(orders["order_ts"])
    known = orders.assign(day=time.dt.date, hour=time.dt.floor("h"))
    habits = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    rows = [("the city and the day", "orders", known[["city", "day"]]),
            ("the city, the day, the number of items and the payment mode", "orders",
             known[["city", "day", "items", "payment_mode"]]),
            ("the restaurant and the day", "orders", known[["restaurant_id", "day"]]),
            ("the restaurant, the day and the hour", "orders", known[["restaurant_id", "hour"]]),
            ("the minute of the order", "orders", time),
            ("the four habits in customers.csv", "customers", customers[habits]),
            ("the restaurants that the user rated", "users", rated)]
    return pd.DataFrame([{"Someone knows": what, "Searched among": f"{len(values):,} {unit}",
                          "Exactly one match": f"{only_match(values):.1%}"} for what, unit, values in rows])


def recovered(stored: set[str], hash_number) -> int:
    """How many stored values someone finds by hashing every number below ID_LIMIT."""
    return sum(hash_number(str(number).encode()) in stored for number in range(ID_LIMIT))


def log_table(orders: pd.DataFrame) -> pd.DataFrame:
    """Order ids found by someone who has a copy of the log and knows the method, but not the secret key."""
    key, guessed_key = secrets.token_bytes(32), secrets.token_bytes(32)  # new on every run
    ids = [str(number).encode() for number in orders["order_id"]]

    def plain(value: bytes) -> str:
        return hashlib.sha256(value).hexdigest()

    def keyed(value: bytes, key: bytes) -> str:
        return hmac.new(key, value, hashlib.sha256).hexdigest()

    found = {"plain hash (SHA-256)": recovered({plain(value) for value in ids}, plain),
             "hash with a secret key (HMAC-SHA-256)": recovered({keyed(value, key) for value in ids},
                                                                lambda value: keyed(value, guessed_key))}
    return pd.DataFrame([{"Order id stored as": method,
                          "Order ids found by trying every number below 1,000,000": f"{count:,} of {len(ids):,}"}
                         for method, count in found.items()])


def main() -> None:
    check_coverage()
    classes = classes_table()
    summary = summary_table(classes)
    orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
    tables = {"privacy_classes": classes, "privacy_summary": summary,
              "privacy_singling_out": singling_out_table(orders), "privacy_log": log_table(orders)}
    for name, table in tables.items():
        markdown = reporting.to_markdown(table)
        reporting.write_section(REPORT, name, markdown)
        print(f"{name}\n{markdown}\n")

    tickets = pd.read_csv("data/tickets.csv")["text"]
    print(f"Ticket texts with a digit or an @ sign: {tickets.str.contains(r'[0-9@]').sum()} of {len(tickets)}")
    total = summary.iloc[-1]
    print(f"FINAL: {len(CLASSES)} files, {total['Columns or keys']} columns or keys, all classified: "
          f"{total[DIRECT]} direct identifiers, {total[QUASI]} quasi-identifiers, {total[NON]} non-identifying")


if __name__ == "__main__":
    main()
