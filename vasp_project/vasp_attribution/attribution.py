"""Match cluster centroids to hypothesised VASP behaviour profiles (Eq. 5 and 6, with cosine distance).

PROFILES are written from domain reasoning (Table III of the paper) as z-score levels over
the standardised features. They are NOT fitted to any confirmed-wallet labels.
Edit them to test other hypotheses.
"""
import numpy as np
import pandas as pd

PROFILES = {
    "exchange_hot_wallet": {
        "tx_count": 2.5, "active_day_ratio": 2.0, "mean_gap_hours": -1.5, "unique_senders": 2.5,
        "unique_receivers": 2.5, "cp_entropy": 1.5, "repeat_cp_share": -0.3, "flow_through": 1.0,
        "total_in": 1.5, "total_out": 1.5, "holding_hours": -0.5},
    "exchange_deposit_address": {
        "tx_count": 1.0, "unique_senders": 2.5, "unique_receivers": -0.3, "in_out_ratio": 3.0,
        "flow_through": 1.0, "repeat_cp_share": -0.5},
    "custodial_wallet": {
        "tx_count": 1.0, "active_day_ratio": 1.0, "unique_senders": 1.0, "unique_receivers": 1.0,
        "cp_entropy": 1.0, "repeat_cp_share": 0.8, "flow_through": 0.5},
    "otc_desk": {
        "tx_count": 0.5, "round_share": 1.5, "total_in": 1.0, "total_out": 1.0, "gini_amounts": 0.5},
    "payment_processor": {
        "tx_count": 1.5, "unique_senders": 1.5, "unique_receivers": 1.8, "batch_out_share": 2.5,
        "in_out_ratio": 0.5, "cp_entropy": 0.8},
    "private_user": {
        "tx_count": -0.8, "active_day_ratio": -0.5, "unique_senders": -0.8, "unique_receivers": -0.8,
        "cp_entropy": -0.5, "repeat_cp_share": 0.5, "round_share": 0.3},
}


def _dist(centroid: pd.Series, profile: dict) -> float:
    """Cosine distance (1 - cosine similarity) over the features the profile mentions.

    Cosine distance compares the *shape* of a centroid with the profile and ignores overall
    magnitude, because z-score levels depend on how many ordinary wallets are in the population.
    """
    shared = [f for f in profile if f in centroid.index]
    if not shared:
        return np.inf
    c = np.array([centroid[f] for f in shared]); p = np.array([profile[f] for f in shared])
    denom = np.linalg.norm(c) * np.linalg.norm(p)
    return float(1.0 - (c @ p) / denom) if denom > 0 else 1.0


def attribute_clusters(centroids: pd.DataFrame, profiles: dict = None) -> pd.DataFrame:
    """For each cluster return the nearest profile and a confidence margin (d2 - d1) / d2."""
    profiles = profiles or PROFILES
    rows = []
    for k, c in centroids.iterrows():
        d = sorted((_dist(c, p), name) for name, p in profiles.items())
        (d1, best), (d2, _) = d[0], d[1]
        rows.append({"cluster": k, "attributed_type": best, "distance": d1,
                     "confidence": (d2 - d1) / d2 if d2 > 0 else 0.0})
    return pd.DataFrame(rows).set_index("cluster")
