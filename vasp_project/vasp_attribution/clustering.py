"""k-means (k-means++ seeding, many restarts) with model selection for k."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score


def sweep_k(Z: pd.DataFrame, k_min=4, k_max=15, n_init=20, seed=42) -> pd.DataFrame:
    rows = []
    for k in range(k_min, min(k_max, len(Z) - 1) + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed).fit(Z)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(Z, km.labels_),
                     "davies_bouldin": davies_bouldin_score(Z, km.labels_)})
    return pd.DataFrame(rows)


def choose_k(sweep: pd.DataFrame) -> int:
    """Average the rank of silhouette (high is good) and Davies-Bouldin (low is good)."""
    r = sweep["silhouette"].rank(ascending=False) + sweep["davies_bouldin"].rank(ascending=True)
    return int(sweep.loc[r.idxmin(), "k"])


def fit_kmeans(Z: pd.DataFrame, k: int, n_init=20, seed=42):
    km = KMeans(n_clusters=k, init="k-means++", n_init=n_init, random_state=seed).fit(Z)
    centroids = pd.DataFrame(km.cluster_centers_, columns=Z.columns)
    return km, pd.Series(km.labels_, index=Z.index, name="cluster"), centroids
