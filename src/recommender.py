"""Part C, task 5: item-based collaborative filtering.

Idea: two restaurants are similar if the same users rate them in the same way (both above, or both
below, their usual rating). To guess how user u would rate restaurant i, look at the restaurants u
has already rated that are most similar to i, and average u's ratings of them, weighted by similarity.

Steps:
1. Each user's mean rating, from the training ratings only.
2. Centre every rating on its user's mean: rating - user mean. A harsh rater's 3 and a generous
   rater's 5 can both mean "above my usual"; centring puts them on one scale.
3. The user x restaurant matrix of centred ratings; a restaurant the user did not rate counts as 0.
4. Cosine similarity between every pair of restaurant columns.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

TEST_SHARE = 0.2  # the brief: hold out 20 percent of the ratings
MAX_NEIGHBOURS = 10  # the brief: at most 10 neighbours per prediction


def sparsity_table(ratings: pd.DataFrame, panel_users: int) -> pd.DataFrame:
    """Share of empty cells in the user x restaurant matrix.

    Counted two ways: over the users who rated at least once (the matrix built from the file), and
    over the full panel of user ids (some ids never rated anything).
    """
    n_restaurants = ratings["restaurant_id"].nunique()
    rows = []
    for name, n_users in [("Users who rated at least once", ratings["user_id"].nunique()),
                          (f"All {panel_users:,} user ids of the panel", panel_users)]:
        cells = n_users * n_restaurants
        rows.append({"Matrix rows counted": name, "Users": n_users, "Restaurants": n_restaurants,
                     "Cells": cells, "Ratings": len(ratings), "Sparsity": 1 - len(ratings) / cells})
    return pd.DataFrame(rows)


def split_ratings(ratings: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out TEST_SHARE of the ratings at random. Not stratified: any rating can be held out."""
    train, test = train_test_split(ratings, test_size=TEST_SHARE, random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


@dataclass
class ItemModel:
    """Everything learned from one set of ratings."""
    global_mean: float          # mean of all the ratings fitted on
    user_means: pd.Series       # user_id -> that user's mean rating
    centred: pd.DataFrame       # users x restaurants: rating - user mean; 0 where not rated
    similarity: pd.DataFrame    # restaurants x restaurants: cosine similarity of centred columns
    rated: pd.Series            # user_id -> set of restaurant_ids the user rated


def fit(ratings: pd.DataFrame, restaurants: list[int]) -> ItemModel:
    """Learn the user means and the item-item similarities from ratings.

    restaurants fixes the columns, so a restaurant with no rating here still gets a column (all 0,
    which makes its similarity to every restaurant 0).
    """
    user_means = ratings.groupby("user_id")["rating"].mean()
    centred_ratings = ratings["rating"] - ratings["user_id"].map(user_means)
    centred = (ratings.assign(centred=centred_ratings)
               .pivot(index="user_id", columns="restaurant_id", values="centred")
               .reindex(columns=restaurants)
               .fillna(0.0))  # the brief: an unrated entry counts as 0

    # Cosine similarity by hand: dot product of two columns divided by the product of their lengths.
    M = centred.to_numpy()
    lengths = np.linalg.norm(M, axis=0)
    safe = np.where(lengths > 0, lengths, 1.0)       # an all-zero column: similarity 0, not 0/0
    S = (M.T @ M) / np.outer(safe, safe)
    S[lengths == 0, :] = 0.0
    S[:, lengths == 0] = 0.0
    assert np.allclose(S[lengths > 0][:, lengths > 0], cosine_similarity(M.T)[lengths > 0][:, lengths > 0])

    similarity = pd.DataFrame(S, index=restaurants, columns=restaurants)
    rated = ratings.groupby("user_id")["restaurant_id"].agg(set)
    return ItemModel(float(ratings["rating"].mean()), user_means, centred, similarity, rated)


def co_raters(ratings: pd.DataFrame, restaurants: list[int]) -> np.ndarray:
    """restaurants x restaurants: how many users rated both restaurants of each pair."""
    rated = (ratings.assign(one=1).pivot(index="user_id", columns="restaurant_id", values="one")
             .reindex(columns=restaurants).fillna(0).to_numpy())
    return rated.T @ rated


def predict(model: ItemModel, user: int, restaurant: int,
            k: int = MAX_NEIGHBOURS) -> tuple[float, int | None]:
    """Predict user's rating of restaurant, exactly as the brief defines it.

    Returns the prediction and the number of neighbours used (None when the user has no training
    rating, 0 when no rated restaurant has a positive similarity).

    1. No training rating for the user: the global training mean.
    2. Neighbours: the restaurants the user rated whose similarity to restaurant is above 0. Keep the
       k with the highest similarity; equal similarities go to the smaller restaurant_id.
    3. No neighbour: the user's mean.
    4. Otherwise: user mean + sum(similarity x user's centred rating) / sum(|similarity|).
    """
    if user not in model.user_means.index:
        return model.global_mean, None
    user_mean = model.user_means[user]
    ids = np.array(sorted(model.rated[user]))
    assert restaurant not in ids, "predict is for a restaurant the user has not rated"

    similarity = model.similarity.loc[restaurant, ids].to_numpy()
    positive = similarity > 0
    if not positive.any():
        return user_mean, 0
    ids, similarity = ids[positive], similarity[positive]
    order = np.lexsort((ids, -similarity))[:k]  # sort by similarity, highest first; ties: smaller id
    ids, similarity = ids[order], similarity[order]
    centred = model.centred.loc[user, ids].to_numpy()
    return user_mean + (similarity * centred).sum() / np.abs(similarity).sum(), len(ids)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error: the typical size of a prediction error, in rating points."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def recommend(model: ItemModel, user: int, restaurants: list[int], n: int | None = 5) -> pd.DataFrame:
    """The n restaurants with the highest predicted rating among those the user has not rated
    (every candidate, ranked, when n is None).

    Predictions are compared after rounding to 6 decimals, so two that differ only by floating-point
    noise count as equal; equal predictions go to the smaller restaurant_id.
    """
    candidates = [r for r in restaurants if r not in model.rated[user]]
    rows = []
    for restaurant in candidates:
        prediction, neighbours = predict(model, user, restaurant)
        rows.append({"restaurant_id": restaurant, "Predicted rating": prediction,
                     "Neighbours used": neighbours, "rounded": round(prediction, 6)})
    table = (pd.DataFrame(rows)
             .sort_values(["rounded", "restaurant_id"], ascending=[False, True])
             .head(n if n is not None else len(rows))
             .reset_index(drop=True))
    table.insert(0, "Rank", range(1, len(table) + 1))
    return table
