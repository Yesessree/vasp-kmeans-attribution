"""End-to-end pipeline: transactions -> features -> k-means -> VASP attribution -> validation.

Usage:
  python run_pipeline.py --tx data/synthetic/transactions.csv --eval-labels data/synthetic/eval_labels.csv --out results
Labels (--eval-labels) are optional and are used only in the final validation step.
"""
import argparse, json, os
import pandas as pd
from vasp_attribution.features import build_wallet_features
from vasp_attribution.preprocess import transform
from vasp_attribution.clustering import sweep_k, choose_k, fit_kmeans
from vasp_attribution.attribution import attribute_clusters
from vasp_attribution.evaluation import cluster_quality, attribution_scores
from vasp_attribution.baselines import run_baselines, rf_reference
from vasp_attribution import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tx", required=True, help="CSV with columns timestamp, from, to, value")
    ap.add_argument("--eval-labels", default=None, help="CSV with columns wallet, vasp_type (evaluation only)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min-tx", type=int, default=3)
    ap.add_argument("--kmin", type=int, default=4)
    ap.add_argument("--kmax", type=int, default=15)
    ap.add_argument("--k", type=int, default=None, help="fix k instead of choosing it")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("1/6 loading transactions ...")
    tx = pd.read_csv(a.tx)
    print(f"    {len(tx):,} rows")
    print("2/6 engineering features ...")
    feats = build_wallet_features(tx, min_tx=a.min_tx)
    feats.to_csv(f"{a.out}/wallet_features.csv")
    print(f"    {len(feats):,} wallets x {feats.shape[1]} features")
    print("3/6 transforming and scaling ...")
    Z, _, dropped = transform(feats)
    print(f"    dropped correlated: {dropped}")
    print("4/6 clustering ...")
    sweep = sweep_k(Z, a.kmin, a.kmax, seed=a.seed)
    sweep.to_csv(f"{a.out}/k_selection.csv", index=False)
    k = a.k or choose_k(sweep)
    print(f"    chosen k = {k}")
    _, clusters, centroids = fit_kmeans(Z, k, seed=a.seed)
    print("5/6 attributing clusters to VASP profiles ...")
    attr = attribute_clusters(centroids)
    attr["size"] = clusters.value_counts().sort_index()
    attr.to_csv(f"{a.out}/cluster_attribution.csv")
    wallets = pd.DataFrame({"cluster": clusters})
    wallets["attributed_type"] = wallets["cluster"].map(attr["attributed_type"])
    wallets["confidence"] = wallets["cluster"].map(attr["confidence"])
    wallets.to_csv(f"{a.out}/wallet_attribution.csv")
    plots.k_selection(sweep, f"{a.out}/k_selection.png")
    plots.centroid_heatmap(centroids, attr, f"{a.out}/cluster_profiles.png")
    plots.pca_scatter(Z, clusters, f"{a.out}/clusters_pca.png")

    metrics = {"n_wallets": int(len(feats)), "k": k, "dropped_features": dropped}
    if a.eval_labels:
        print("6/6 validating against confirmed VASP wallets (evaluation only) ...")
        lab = pd.read_csv(a.eval_labels).drop_duplicates("wallet").set_index("wallet")["vasp_type"]
        lab = lab[lab.index.isin(Z.index)]
        y_true, y_pred = lab.values, wallets.loc[lab.index, "attributed_type"].values
        metrics["n_confirmed_used"] = int(len(lab))
        metrics["attribution"] = attribution_scores(y_true, y_pred)
        metrics["cluster_quality"] = cluster_quality(y_true, clusters.loc[lab.index].values)
        base = run_baselines(Z, k, lab.index, y_true, a.seed)
        base.to_csv(f"{a.out}/baselines.csv", index=False)
        metrics["baselines"] = base.to_dict("records")
        metrics["random_forest_reference_supervised"] = rf_reference(Z, lab.index, y_true, a.seed)
        sc = metrics["attribution"]
        plots.confusion(sc["confusion_matrix"], sc["labels"], f"{a.out}/confusion_matrix.png")
        print(f"    accuracy={sc['accuracy']:.3f} macro-F1={sc['macro_f1']:.3f} "
              f"purity={metrics['cluster_quality']['purity']:.3f} ARI={metrics['cluster_quality']['ARI']:.3f}")
    else:
        print("6/6 no evaluation labels given; skipping validation")
    json.dump(metrics, open(f"{a.out}/metrics.json", "w"), indent=2)
    print(f"done. outputs in {a.out}/")


if __name__ == "__main__":
    main()
