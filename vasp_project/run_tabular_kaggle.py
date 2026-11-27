"""Cluster a PRE-AGGREGATED wallet table, e.g. Kaggle 'vagifa/ethereum-frauddetection-dataset'.

That dataset has one row per address with numeric behaviour columns (time between transactions,
sent/received counts, unique counterparties, ether totals ...) and a FLAG column (1 = fraud).
It has no VASP labels, so FLAG is used here only as an illustrative check of cluster quality
(purity, ARI, NMI, fraud rate per cluster). It does not validate VASP attribution.

  python run_tabular_kaggle.py --csv data/kaggle/vagifa/transaction_dataset.csv --label-col FLAG
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from vasp_attribution.clustering import sweep_k, choose_k, fit_kmeans
from vasp_attribution.evaluation import cluster_quality
from vasp_attribution import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--label-col", default="FLAG")
    ap.add_argument("--out", default="results_tabular"); ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=12); ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv)
    df.columns = [c.strip() for c in df.columns]
    y = df[a.label_col] if a.label_col in df else None
    X = df.select_dtypes(include=[np.number]).drop(columns=[a.label_col, "Index", "Unnamed: 0"], errors="ignore")
    X = X.fillna(0).astype(float)
    X = X.loc[:, X.std() > 0]
    skew = X.apply(lambda s: (s >= 0).all() and s.skew() > 2)           # log-compress heavy right tails
    for c in X.columns[skew.values]:
        X[c] = np.log1p(X[c])
    corr = X.corr().abs(); drop = set()
    cols = list(X.columns)
    for i, c1 in enumerate(cols):
        if c1 in drop: continue
        for c2 in cols[i + 1:]:
            if c2 not in drop and corr.loc[c1, c2] > 0.9: drop.add(c2)
    X = X.drop(columns=list(drop))
    Z = pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=X.columns)
    print(f"{len(Z):,} rows, {Z.shape[1]} features after filtering ({len(drop)} correlated dropped)")

    sweep = sweep_k(Z, a.kmin, a.kmax, seed=a.seed); sweep.to_csv(f"{a.out}/k_selection.csv", index=False)
    k = a.k or choose_k(sweep); print("chosen k =", k)
    _, clusters, centroids = fit_kmeans(Z, k, seed=a.seed)
    out = {"k": k, "n_rows": int(len(Z)), "features": list(Z.columns)}
    if y is not None:
        out["cluster_quality_vs_label"] = cluster_quality(y.values, clusters.values)
        out["label_rate_per_cluster"] = y.groupby(clusters).mean().round(4).to_dict()
        out["cluster_sizes"] = clusters.value_counts().sort_index().to_dict()
        print(json.dumps(out["cluster_quality_vs_label"], indent=2))
    plots.k_selection(sweep, f"{a.out}/k_selection.png"); plots.pca_scatter(Z, clusters, f"{a.out}/clusters_pca.png")
    pd.DataFrame({"cluster": clusters}).to_csv(f"{a.out}/clusters.csv")
    json.dump(out, open(f"{a.out}/summary.json", "w"), indent=2, default=int)
    print("outputs in", a.out)


if __name__ == "__main__":
    main()
