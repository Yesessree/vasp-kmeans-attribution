"""Feature engineering: transaction-frequency, counterparty and flow-pattern features.

Input is a transaction table with columns: timestamp (unix seconds), from, to, value.
Output is one row per wallet (index = wallet address).
"""
import numpy as np
import pandas as pd

FREQUENCY = ["tx_count", "active_day_ratio", "mean_gap_hours", "burstiness", "in_out_ratio"]
COUNTERPARTY = ["unique_senders", "unique_receivers", "cp_entropy", "top_cp_share", "repeat_cp_share"]
FLOW = ["total_in", "total_out", "flow_through", "holding_hours", "gini_amounts",
        "round_share", "sweep_share", "batch_out_share"]
FEATURES = FREQUENCY + COUNTERPARTY + FLOW


def _gini(v: np.ndarray) -> float:
    v = np.sort(v)
    s = v.sum()
    if len(v) == 0 or s <= 0:
        return 0.0
    i = np.arange(1, len(v) + 1)
    return float((2 * (i * v).sum()) / (len(v) * s) - (len(v) + 1) / len(v))


def _wallet_row(ts, val, inn, cp, window_days, t_end):
    n = len(ts)
    n_in = int(inn.sum()); n_out = n - n_in
    days = np.unique(ts // 86400).size
    gaps = np.diff(ts) / 3600.0
    mean_gap = gaps.mean() if len(gaps) else window_days * 24.0
    burst = gaps.std() / mean_gap if len(gaps) and mean_gap > 0 else 0.0

    _, counts = np.unique(cp, return_counts=True)
    p = counts / n
    entropy = float(-(p * np.log2(p)).sum())

    total_in = float(val[inn].sum()); total_out = float(val[~inn].sum())
    hi = max(total_in, total_out)
    flow_through = min(total_in, total_out) / hi if hi > 0 else 0.0

    # holding time: from each incoming tx to the next outgoing tx (censored at window end)
    out_ts = ts[~inn]
    in_ts = ts[inn]
    if len(in_ts) == 0:
        hold = 0.0
    elif len(out_ts) == 0:
        hold = float((t_end - in_ts).mean() / 3600.0)
    else:
        idx = np.searchsorted(out_ts, in_ts, side="left")
        nxt = np.where(idx < len(out_ts), out_ts[np.minimum(idx, len(out_ts) - 1)], t_end)
        hold = float(np.maximum(nxt - in_ts, 0).mean() / 3600.0)

    # sweep share: share of outgoing value going to the single biggest receiver
    if n_out and total_out > 0:
        o = pd.Series(val[~inn]).groupby(cp[~inn]).sum()
        sweep = float(o.max() / total_out)
        _, c2 = np.unique(out_ts, return_counts=True)
        batch = float(c2[c2 > 1].sum() / n_out)
    else:
        sweep, batch = 0.0, 0.0

    return {
        "tx_count": n,
        "active_day_ratio": min(days / max(window_days, 1.0), 1.0),
        "mean_gap_hours": mean_gap,
        "burstiness": burst,
        "in_out_ratio": (n_in + 1) / (n_out + 1),
        "unique_senders": len(np.unique(cp[inn])),
        "unique_receivers": len(np.unique(cp[~inn])),
        "cp_entropy": entropy,
        "top_cp_share": float(p.max()),
        "repeat_cp_share": float(counts[counts > 1].sum() / n),
        "total_in": total_in,
        "total_out": total_out,
        "flow_through": flow_through,
        "holding_hours": hold,
        "gini_amounts": _gini(val),
        "round_share": float(((val >= 0.1) & (np.abs(val * 10 - np.round(val * 10)) < 1e-9)).mean()),
        "sweep_share": sweep,
        "batch_out_share": batch,
    }


def build_wallet_features(tx: pd.DataFrame, min_tx: int = 3) -> pd.DataFrame:
    """Aggregate a transaction table into one feature row per wallet."""
    tx = tx.dropna(subset=["timestamp", "from", "to", "value"]).copy()
    tx = tx[tx["from"] != tx["to"]]
    tx["timestamp"] = tx["timestamp"].astype("int64")
    t0, t_end = int(tx["timestamp"].min()), int(tx["timestamp"].max())
    window_days = (t_end - t0) / 86400.0

    sent = pd.DataFrame({"wallet": tx["from"], "cp": tx["to"], "ts": tx["timestamp"], "val": tx["value"], "inn": False})
    recv = pd.DataFrame({"wallet": tx["to"], "cp": tx["from"], "ts": tx["timestamp"], "val": tx["value"], "inn": True})
    long = pd.concat([sent, recv], ignore_index=True)
    sizes = long["wallet"].value_counts()
    long = long[long["wallet"].isin(sizes[sizes >= min_tx].index)]

    rows, names = [], []
    for wallet, g in long.groupby("wallet", sort=False):
        g = g.sort_values("ts", kind="stable")
        rows.append(_wallet_row(g["ts"].to_numpy(), g["val"].to_numpy(dtype=float),
                                g["inn"].to_numpy(), g["cp"].to_numpy(), window_days, t_end))
        names.append(wallet)
    return pd.DataFrame(rows, index=pd.Index(names, name="wallet"))[FEATURES]
