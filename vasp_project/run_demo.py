"""Narrated demo: shows, step by step, how raw transactions become VASP attributions.

  python run_demo.py            (about 1 minute)

It uses the SYNTHETIC demo data in data/synthetic/. Nothing here is real blockchain activity.
"""
import os
import numpy as np
import pandas as pd
from vasp_attribution.features import build_wallet_features
from vasp_attribution.preprocess import transform
from vasp_attribution.clustering import sweep_k, choose_k, fit_kmeans
from vasp_attribution.attribution import attribute_clusters
from vasp_attribution.evaluation import cluster_quality, attribution_scores

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
D = "data/synthetic"; OUT = "results"; os.makedirs(OUT, exist_ok=True)
SHOW = ["tx_count", "unique_senders", "unique_receivers", "in_out_ratio", "repeat_cp_share", "round_share", "batch_out_share"]


def banner(n, title):
    print("\n" + "=" * 78 + f"\nSTEP {n}: {title}\n" + "=" * 78)


banner(1, "LOAD RAW TRANSACTIONS (no names, no labels)")
tx = pd.read_csv(f"{D}/transactions.csv")
print(f"{len(tx):,} transfers. First 5 rows:\n")
print(tx.head(5).to_string(index=False))

banner(2, "ONE WALLET'S ACTIVITY (a deposit-address wallet)")
w = "w_exchange_deposit_address_0003"
print(tx[(tx["from"] == w) | (tx["to"] == w)].sort_values("timestamp").head(6).to_string(index=False))
print("... many different senders, each sending a small amount, then (later) one sweep out.")

banner(3, "ENGINEER FEATURES: frequency, counterparty and flow pattern")
feats = build_wallet_features(tx, min_tx=3)
print(f"{len(feats):,} wallets x {feats.shape[1]} features. Three example wallets:\n")
ex = ["w_exchange_deposit_address_0003", "w_payment_processor_0005", "w_private_user_0010"]
print(feats.loc[ex, SHOW].round(2).to_string())

banner(4, "LOG-COMPRESS AND STANDARDISE (z-scores)")
Z, _, dropped = transform(feats)
print(f"Correlated features dropped: {dropped}. Same three wallets in z-scores:\n")
print(Z.loc[ex, [c for c in SHOW if c in Z.columns]].round(2).to_string())
print("(+4.5 means 4.5 standard deviations above the average wallet.)")

banner(5, "CHOOSE k, THEN RUN K-MEANS (no labels used)")
sweep = sweep_k(Z, 4, 15); k = choose_k(sweep)
print(sweep.round(3).to_string(index=False)); print(f"\nChosen k = {k} (best combined silhouette and Davies-Bouldin rank)")
_, clusters, centroids = fit_kmeans(Z, k)
print("\nCluster sizes:", clusters.value_counts().sort_index().to_dict())

banner(6, "MATCH EACH CLUSTER TO A VASP BEHAVIOUR PROFILE")
attr = attribute_clusters(centroids); attr["size"] = clusters.value_counts().sort_index()
print(attr.round(3).to_string())
wa = pd.DataFrame({"cluster": clusters}); wa["attributed_type"] = wa["cluster"].map(attr["attributed_type"])
print("\nThe three example wallets:\n"); print(wa.loc[ex].to_string())

banner(7, "VALIDATE with confirmed VASP wallets (labels opened ONLY now)")
lab = pd.read_csv(f"{D}/eval_labels.csv").set_index("wallet")["vasp_type"]; lab = lab[lab.index.isin(Z.index)]
sc = attribution_scores(lab.values, wa.loc[lab.index, "attributed_type"].values)
cq = cluster_quality(lab.values, clusters.loc[lab.index].values)
print(f"{len(lab)} confirmed wallets scored.")
print(f"Attribution accuracy {sc['accuracy']:.3f} | macro-F1 {sc['macro_f1']:.3f}")
print(f"Cluster purity {cq['purity']:.3f} | ARI {cq['ARI']:.3f} | NMI {cq['NMI']:.3f}\n")
print("Confusion matrix (rows = confirmed, columns = attributed):")
print(pd.DataFrame(sc["confusion_matrix"], index=sc["labels"], columns=[l[:12] for l in sc["labels"]]).to_string())
print("\nNOTE: synthetic data, so these scores only show the code works; they are not real-world accuracy.")
