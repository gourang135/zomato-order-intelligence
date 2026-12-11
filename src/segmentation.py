"""Part C, tasks 1 and 2: customer segmentation with K-Means.

The four behavioural columns of customers.csv are put on one scale (standardised), then K-Means is
run for several values of K. Each K is judged by two numbers:
- WCSS, the within-cluster sum of squares: how tightly each cluster sits around its centre. It
  always falls as K grows, so the question is where it stops falling much (the elbow).
- The Dunn index: the smallest gap between two clusters divided by the widest cluster. Higher is
  better: clusters that are far apart and compact.
PCA (principal component analysis) then rotates the four standardised columns into four new axes,
ordered by how much of the customers' spread each one carries, so the segments can be placed on a
two-dimensional map.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
N_INIT = 10  # the brief: 10 initialisations; K-Means keeps the one with the lowest WCSS


def standardise(customers: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Return the four behavioural columns rescaled to mean 0 and standard deviation 1.

    Without this, avg_order_value_inr (hundreds of rupees) would dominate every distance and the
    two shares (between 0 and 1) would hardly count.
    """
    scaler = StandardScaler()
    return scaler.fit_transform(customers[BEHAVIOUR]), scaler


def dunn_parts(X: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Return the two distances of the Dunn index, computed from its definition.

    - Smallest distance between two points that are in different clusters.
    - Largest distance between two points that are in the same cluster.
    Both use every pair of points (Euclidean distance on the standardised features).
    """
    distances = squareform(pdist(X))                 # n x n: distance from point i to point j
    same_cluster = labels[:, None] == labels[None, :]  # n x n: True when i and j share a cluster
    # The diagonal (a point with itself, distance 0) counts as "same cluster", which cannot
    # change the largest distance.
    return distances[~same_cluster].min(), distances[same_cluster].max()


def kmeans_sweep(X: np.ndarray, ks: range, seed: int) -> tuple[pd.DataFrame, dict]:
    """Fit K-Means for every K in ks; return one row of figures per K, and the fitted models."""
    rows, models = [], {}
    for k in ks:
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed).fit(X)
        labels = model.labels_
        # WCSS by hand: squared distance of every point to its own cluster's centre, summed.
        wcss = ((X - model.cluster_centers_[labels]) ** 2).sum()
        assert np.isclose(wcss, model.inertia_), "WCSS by hand differs from scikit-learn's inertia_"
        min_between, max_within = dunn_parts(X, labels)
        rows.append({"K": k, "WCSS": wcss,
                     "Smallest cluster": int(np.bincount(labels).min()),
                     "Min distance between clusters": min_between,
                     "Max distance within a cluster": max_within,
                     "Dunn index": min_between / max_within})
        models[k] = model

    table = pd.DataFrame(rows)
    # Reading the elbow: how much WCSS each extra cluster removes.
    table.insert(2, "WCSS drop from K-1", -table["WCSS"].diff())
    table.insert(3, "Drop (% of WCSS at K-1)", 100 * table["WCSS drop from K-1"] / table["WCSS"].shift())
    return table, models


def number_by_size(labels: np.ndarray) -> np.ndarray:
    """Renumber the clusters 1, 2, 3, ... from the largest to the smallest.

    K-Means numbers its clusters 0, 1, 2 in no meaningful order. Numbering them by size gives the
    segments fixed, easy-to-quote numbers in the report.
    """
    sizes = np.bincount(labels)
    largest_first = np.argsort(-sizes, kind="stable")  # K-Means labels, largest cluster first
    new_number = np.empty_like(largest_first)
    new_number[largest_first] = np.arange(1, len(sizes) + 1)
    return new_number[labels]


def segment_centres(model: KMeans, segments: np.ndarray) -> np.ndarray:
    """K-Means centres (standardised scale), one row per segment, in segment order 1, 2, 3, ..."""
    labels = model.labels_
    kmeans_label_of = [labels[segments == s][0] for s in range(1, model.n_clusters + 1)]
    return model.cluster_centers_[kmeans_label_of]


def pca_variance_table(pca: PCA) -> pd.DataFrame:
    """Explained-variance ratio of every component, its running total, and a total row."""
    ratios = pca.explained_variance_ratio_
    table = pd.DataFrame({"Component": [f"PC{i}" for i in range(1, len(ratios) + 1)],
                          "Explained-variance ratio": ratios,
                          "Cumulative": np.cumsum(ratios)})
    total = pd.DataFrame({"Component": ["Total"], "Explained-variance ratio": [ratios.sum()],
                          "Cumulative": [np.nan]})
    return pd.concat([table, total], ignore_index=True)


def components_needed(pca: PCA, share: float) -> int:
    """The smallest number of components whose explained-variance ratios add up to at least share."""
    return int(np.argmax(np.cumsum(pca.explained_variance_ratio_) >= share) + 1)


def segment_profiles(customers: pd.DataFrame, segments: np.ndarray) -> pd.DataFrame:
    """Size and mean of every original (unscaled) behavioural column, one row per segment."""
    grouped = customers[BEHAVIOUR].groupby(segments)
    profile = grouped.mean()
    profile.insert(0, "Customers", grouped.size())
    profile.insert(1, "Share of customers", profile["Customers"] / len(customers))
    return profile.rename_axis("Segment").reset_index()
