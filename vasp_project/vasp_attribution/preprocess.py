"""Log-compress, standardise and de-correlate the feature matrix (Eq. 1)."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

LOG_FEATURES = ["tx_count", "mean_gap_hours", "unique_senders", "unique_receivers",
                "total_in", "total_out", "holding_hours", "in_out_ratio"]


def transform(features: pd.DataFrame, corr_threshold: float = 0.9):
    """Return (scaled DataFrame, fitted scaler, list of dropped correlated features)."""
    X = features.copy()
    for c in LOG_FEATURES:
        if c in X:
            X[c] = np.log1p(X[c])
    X = X.loc[:, X.std() > 0]

    corr = X.corr().abs()
    dropped, cols = [], list(X.columns)
    for i, a in enumerate(cols):
        if a in dropped:
            continue
        for b in cols[i + 1:]:
            if b not in dropped and corr.loc[a, b] > corr_threshold:
                dropped.append(b)
    X = X.drop(columns=dropped)

    scaler = StandardScaler()
    Z = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
    return Z, scaler, dropped
