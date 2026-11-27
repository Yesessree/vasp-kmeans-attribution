"""Baselines on identical features: GMM, Ward hierarchical, DBSCAN; RF as supervised reference only."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from .evaluation import cluster_quality


def run_baselines(Z: pd.DataFrame, k: int, labelled_index, y_true, seed=42) -> pd.DataFrame:
    out = []
    gm = GaussianMixture(n_components=k, random_state=seed, n_init=5).fit(Z).predict(Z)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    nn = NearestNeighbors(n_neighbors=6).fit(Z)
    eps = float(np.median(nn.kneighbors(Z)[0][:, -1]) * 1.5)
    db = DBSCAN(eps=eps, min_samples=5).fit_predict(Z)
    for name, lab in [("GMM", gm), ("Ward", ward), ("DBSCAN", db)]:
        s = pd.Series(lab, index=Z.index).loc[labelled_index]
        out.append({"method": name, **cluster_quality(y_true, s.values)})
    return pd.DataFrame(out)


def rf_reference(Z: pd.DataFrame, labelled_index, y_true, seed=42) -> dict:
    """Supervised reference (uses the labels, so it is NOT part of the proposed method)."""
    X = Z.loc[labelled_index]
    y = pd.Series(y_true, index=labelled_index)
    folds = min(5, int(y.value_counts().min()))
    if folds < 2:
        return {}
    pred = cross_val_predict(RandomForestClassifier(300, random_state=seed), X, y,
                             cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro"))}
