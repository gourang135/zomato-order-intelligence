"""Part C, task 5: item-based collaborative filtering on interactions.csv.

Run from the repository root:
    PYTHONPATH=. python scripts/partC_recommender.py

Reads data/interactions.csv (user_id, restaurant_id, rating 1 to 5) and writes the generated tables of
section 5 of reports/partC_customer_intelligence.md.

Protocol: the similarities and user means used for the two test RMSE values are fitted on the 80
percent training ratings only. The final top-5 lists come from a refit on all the ratings.
"""
import numpy as np
import pandas as pd

from src import recommender, reporting

SEED = 42
REPORT = "reports/partC_customer_intelligence.md"
RATINGS_PATH = "data/interactions.csv"
PANEL_USERS = 3000  # data/generate_data.py draws user ids 1 to 3,000
LIST_USERS = [1, 2, 3]  # the brief: top-5 lists for users 1, 2 and 3
TOP_N = 5
# The brief's reference run of the same rule; the script stops if its lists differ.
REFERENCE_LISTS = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59], 3: [1, 11, 12, 13, 14]}

np.random.seed(SEED)


def main() -> None:
    ratings = pd.read_csv(RATINGS_PATH)
    assert not ratings.duplicated(["user_id", "restaurant_id"]).any(), "a user rated a restaurant twice"
    restaurants = sorted(ratings["restaurant_id"].unique())

    # --- Sparsity ---
    sparsity = recommender.sparsity_table(ratings, PANEL_USERS)
    print("Sparsity of the user x restaurant matrix:")
    print(sparsity.to_string(index=False))
    reporting.write_section(REPORT, "cf_sparsity", reporting.to_markdown(sparsity, decimals=4))

    ratings_per_user = ratings.groupby("user_id").size()
    per_user = pd.DataFrame([{"Ratings per user": "Minimum", "Value": f"{ratings_per_user.min()}"},
                             {"Ratings per user": "Median", "Value": f"{ratings_per_user.median():g}"},
                             {"Ratings per user": "Mean", "Value": f"{ratings_per_user.mean():.2f}"},
                             {"Ratings per user": "Maximum", "Value": f"{ratings_per_user.max()}"},
                             {"Ratings per user": "Users with 3 or fewer ratings",
                              "Value": f"{int((ratings_per_user <= 3).sum())}"}])
    print("\nRatings per user (out of 80 restaurants):")
    print(per_user.to_string(index=False))
    reporting.write_section(REPORT, "cf_per_user", reporting.to_markdown(per_user, decimals=2))

    # --- Hold out 20 percent of the ratings ---
    train, test = recommender.split_ratings(ratings, SEED)
    new_users = ~test["user_id"].isin(train["user_id"])
    new_restaurants = ~test["restaurant_id"].isin(train["restaurant_id"])
    split = pd.DataFrame([
        {"Set": "Training (80%)", "Ratings": len(train), "Users": train["user_id"].nunique(),
         "Restaurants": train["restaurant_id"].nunique(), "Mean rating": train["rating"].mean()},
        {"Set": "Test (20%)", "Ratings": len(test), "Users": test["user_id"].nunique(),
         "Restaurants": test["restaurant_id"].nunique(), "Mean rating": test["rating"].mean()},
    ])
    print("\nRandom 80/20 split of the ratings (seed 42):")
    print(split.to_string(index=False))
    print(f"Test ratings whose user has no training rating: {new_users.sum()}; "
          f"whose restaurant has no training rating: {new_restaurants.sum()}")
    reporting.write_section(REPORT, "cf_split", reporting.to_markdown(split, decimals=4)
                            + f"\n\nTest ratings whose user has no training rating: **{new_users.sum()}**. "
                            f"Test ratings whose restaurant has no training rating: **{new_restaurants.sum()}**.")

    # --- Fit on the training ratings: user means, centred matrix, item-item similarity ---
    model = recommender.fit(train, restaurants)
    S = model.similarity.to_numpy()
    off_diagonal = S[~np.eye(len(restaurants), dtype=bool)]
    assert np.allclose(S, S.T), "similarity is not symmetric"
    fitted = pd.DataFrame([
        {"Quantity": "Global training mean rating", "Value": f"{model.global_mean:.4f}"},
        {"Quantity": "Users with a training mean", "Value": f"{len(model.user_means):,}"},
        {"Quantity": "Centred matrix (users x restaurants)", "Value": f"{model.centred.shape[0]:,} x {model.centred.shape[1]}"},
        {"Quantity": "Training ratings that centre to exactly 0 (rating equals the user's mean)",
         "Value": f"{int((model.centred == 0).sum().sum()) - (model.centred.size - len(train)):,}"},
        {"Quantity": "Restaurant pairs (off the diagonal)", "Value": f"{off_diagonal.size:,}"},
        {"Quantity": "Pairs with positive similarity", "Value": f"{(off_diagonal > 0).sum():,} ({(off_diagonal > 0).mean():.1%})"},
        {"Quantity": "Similarity: minimum / median / maximum",
         "Value": f"{off_diagonal.min():.4f} / {np.median(off_diagonal):.4f} / {off_diagonal.max():.4f}"},
    ])
    shared = recommender.co_raters(train, restaurants)[~np.eye(len(restaurants), dtype=bool)]
    fitted.loc[len(fitted)] = {"Quantity": "Users who rated both restaurants of a pair: minimum / median / maximum",
                               "Value": f"{shared.min():.0f} / {np.median(shared):.0f} / {shared.max():.0f}"}
    print("\nFitted on the training ratings:")
    print(fitted.to_string(index=False))
    reporting.write_section(REPORT, "cf_fitted", reporting.to_markdown(fitted))

    example = 1  # the most similar restaurants to restaurant 1, as an illustration
    top = model.similarity[example].drop(example).sort_values(ascending=False).head(5)
    neighbours = pd.DataFrame({"Restaurant": top.index, f"Similarity to restaurant {example}": top.to_numpy()})
    print(f"\nThe five restaurants most similar to restaurant {example}:")
    print(neighbours.to_string(index=False))
    reporting.write_section(REPORT, "cf_example", reporting.to_markdown(neighbours, decimals=4))

    # --- Test RMSE: global mean against the item-based rule (both fitted on training only) ---
    predictions = [recommender.predict(model, u, i) for u, i in zip(test["user_id"], test["restaurant_id"])]
    item_based = np.array([p for p, _ in predictions])
    used = pd.Series([n for _, n in predictions], dtype="Int64")  # <NA> = global mean (user has no training rating)
    global_rmse = recommender.rmse(test["rating"], np.full(len(test), model.global_mean))
    item_rmse = recommender.rmse(test["rating"], item_based)
    user_mean_rmse = recommender.rmse(test["rating"], test["user_id"].map(model.user_means).fillna(model.global_mean))
    scores = pd.DataFrame([
        {"Predictor": "(i) Global mean: the training mean for every rating", "Test RMSE": global_rmse},
        {"Predictor": "(ii) Item-based collaborative filtering", "Test RMSE": item_rmse},
        {"Predictor": "For comparison, not asked: the user's training mean (global mean if none)",
         "Test RMSE": user_mean_rmse},
    ])
    scores["Change against (i)"] = [f"{(v / global_rmse - 1):+.1%}" for v in scores["Test RMSE"]]
    print(f"\nTest RMSE on {len(test):,} held-out ratings:")
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    reporting.write_section(REPORT, "cf_rmse", reporting.to_markdown(scores, decimals=4))

    with_neighbours = used.dropna()
    with_neighbours = with_neighbours[with_neighbours > 0]
    rules = pd.DataFrame([
        {"How the prediction was made": "Global training mean (user has no training rating)",
         "Test ratings": int(used.isna().sum())},
        {"How the prediction was made": "User's mean (no rated restaurant with positive similarity)",
         "Test ratings": int((used == 0).sum())},
        {"How the prediction was made": "Weighted neighbours (1 to 10)", "Test ratings": len(with_neighbours)},
    ])
    rules["Share"] = rules["Test ratings"] / len(test)
    assert rules["Test ratings"].sum() == len(test)
    print("\nHow the item-based predictions were made:")
    print(rules.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Neighbours used when there were any: median {with_neighbours.median():g}, "
          f"maximum {with_neighbours.max()} (the cap is {recommender.MAX_NEIGHBOURS})")
    reporting.write_section(REPORT, "cf_rules", reporting.to_markdown(rules, decimals=4)
                            + f"\n\nNeighbours used when there were any: median **{with_neighbours.median():g}**, "
                            f"maximum **{with_neighbours.max()}** (the cap is {recommender.MAX_NEIGHBOURS}).")

    # Sparsity seen from both sides of the matrix: how many training ratings each row and column has.
    per_row = train.groupby("user_id").size()
    per_column = train.groupby("restaurant_id").size()
    density = pd.DataFrame([
        {"Training ratings per": "User (a row of the matrix)", "Minimum": per_row.min(),
         "Median": per_row.median(), "Maximum": per_row.max()},
        {"Training ratings per": "Restaurant (a column of the matrix)", "Minimum": per_column.min(),
         "Median": per_column.median(), "Maximum": per_column.max()},
    ])
    print("\nTraining ratings per user and per restaurant:")
    print(density.to_string(index=False))
    reporting.write_section(REPORT, "cf_density", reporting.to_markdown(density, decimals=1))

    # --- Top-5 lists: refit on ALL ratings, so the held-out ratings now count as known ---
    full = recommender.fit(ratings, restaurants)
    lists, summary = [], []
    for user in LIST_USERS:
        ranked = recommender.recommend(full, user, restaurants, n=None)  # every candidate, ranked
        top = ranked.head(TOP_N).drop(columns="rounded")
        # How many candidates share the 5th place's rounded prediction: above 1, the tie-break chose.
        tied = int((ranked["rounded"] == ranked["rounded"].iloc[TOP_N - 1]).sum())
        own = ratings[ratings["user_id"] == user]
        assert not top["restaurant_id"].isin(own["restaurant_id"]).any(), f"user {user}: an already-rated restaurant"
        assert top["restaurant_id"].tolist() == REFERENCE_LISTS[user], \
            f"user {user}: {top['restaurant_id'].tolist()} differs from the brief's reference {REFERENCE_LISTS[user]}"
        lists.append(top.assign(User=user))
        own = own.sort_values("restaurant_id")
        summary.append({"User": user, "Ratings in interactions.csv": len(own), "User's mean": full.user_means[user],
                        "Already rated, excluded (restaurant: rating)":
                            ", ".join(f"{r}: {v}" for r, v in zip(own["restaurant_id"], own["rating"])),
                        "Candidates": len(ranked),
                        "Candidates tied with rank 5": tied,
                        "Top 5": ", ".join(map(str, top["restaurant_id"]))})
    lists = pd.concat(lists, ignore_index=True)[["User", "Rank", "restaurant_id", "Predicted rating", "Neighbours used"]]
    summary = pd.DataFrame(summary)
    print("\nTop-5 recommendations after the refit on all ratings:")
    print(lists.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    reporting.write_section(REPORT, "cf_users", reporting.to_markdown(summary, decimals=4))
    reporting.write_section(REPORT, "cf_top5", reporting.to_markdown(lists, decimals=6))

    print(f"\nFINAL: sparsity {sparsity['Sparsity'].iloc[0]:.4f}; test RMSE global mean {global_rmse:.4f}, "
          f"item-based {item_rmse:.4f}; top 5: "
          + "; ".join(f"user {r['User']} {r['Top 5']}" for _, r in summary.iterrows()))


if __name__ == "__main__":
    main()
