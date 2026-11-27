"""Smoke tests: python -m pytest tests  (or python tests/test_pipeline.py)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
from vasp_attribution.features import build_wallet_features, FEATURES
from vasp_attribution.preprocess import transform
from vasp_attribution.clustering import fit_kmeans
from vasp_attribution.attribution import attribute_clusters
from vasp_attribution.evaluation import purity


def tiny_tx():
    rows = [(1000 + i * 3600, f"a{i % 3}", "w1", 1.0 + i) for i in range(10)]
    rows += [(1000 + i * 7200, "w1", f"b{i}", 0.5) for i in range(5)]
    return pd.DataFrame(rows, columns=["timestamp", "from", "to", "value"])


def test_features_shape_and_ranges():
    f = build_wallet_features(tiny_tx(), min_tx=3)
    assert list(f.columns) == FEATURES and "w1" in f.index
    r = f.loc["w1"]
    assert r["tx_count"] == 15 and r["unique_senders"] == 3 and r["unique_receivers"] == 5
    assert 0 <= r["flow_through"] <= 1 and 0 <= r["repeat_cp_share"] <= 1


def test_cluster_and_attribute_run():
    rng = np.random.default_rng(0)
    Z = pd.DataFrame(rng.normal(size=(60, 4)), columns=["tx_count", "cp_entropy", "round_share", "batch_out_share"])
    _, cl, c = fit_kmeans(Z, 3, n_init=3)
    assert len(attribute_clusters(c)) == 3


def test_purity_perfect():
    assert purity(["a", "a", "b", "b"], [0, 0, 1, 1]) == 1.0


if __name__ == "__main__":
    test_features_shape_and_ranges(); test_cluster_and_attribute_run(); test_purity_perfect(); print("all tests passed")
