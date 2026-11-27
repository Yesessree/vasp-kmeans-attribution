"""Generate a SYNTHETIC transaction dataset for demonstrating the pipeline.

IMPORTANT: this is simulated data, not real blockchain activity, and it encodes the same
behavioural assumptions as the profiles in vasp_attribution/attribution.py. Scores obtained
on it show that the code works end to end; they say nothing about real-world accuracy.
Use download_data.py + real labelled wallets for genuine evaluation.
"""
import argparse
import numpy as np
import pandas as pd

WINDOW_S = 90 * 86400
T0 = 1_700_000_000
COUNTS = {"exchange_hot_wallet": 40, "exchange_deposit_address": 80, "custodial_wallet": 60,
          "otc_desk": 30, "payment_processor": 40, "private_user": 600}


class Gen:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.rows = []
        self.n = 0

    def cp(self):
        self.n += 1
        return f"cp_{self.n:08d}"

    def tx(self, ts, a, b, v):
        self.rows.append((int(ts), a, b, float(v)))

    def pick(self, pool, new_p):
        if not pool or self.rng.random() < new_p:
            c = self.cp(); pool.append(c); return c
        return pool[self.rng.integers(len(pool))]

    def simple(self, w, n, p_in, new_p, mu, sigma, round_p, pool_size=None):
        r, pool = self.rng, []
        for _ in range(max(n, 3)):
            ts = T0 + r.integers(0, WINDOW_S)
            c = self.pick(pool, new_p if not pool_size or len(pool) < pool_size else 0.0)
            v = r.lognormal(mu, sigma)
            if r.random() < round_p:
                v = max(0.1, round(v)) if v > 1 else 0.5
            (self.tx(ts, c, w, v) if r.random() < p_in else self.tx(ts, w, c, v))

    def deposit(self, w, f):
        r = self.rng
        n_in = max(3, int(r.integers(8, 60) * f))
        base = T0 + r.integers(0, WINDOW_S - 10 * 86400)
        total = 0.0
        last = base
        for _ in range(n_in):
            ts = base + r.integers(0, 6 * 86400); v = r.lognormal(-3.0, 0.9)
            self.tx(ts, self.cp(), w, v); total += v; last = max(last, ts)
        sink = f"sink_{r.integers(0, 20)}"
        for _ in range(int(r.integers(1, 4))):
            self.tx(last + r.integers(3600, 48 * 3600), w, sink, total / 2 * 0.99)

    def processor(self, w, f):
        r = self.rng
        for _ in range(max(3, int(100 * f))):
            self.tx(T0 + r.integers(0, WINDOW_S), self.cp(), w, r.lognormal(-4.0, 0.9))
        for _ in range(max(1, int(18 * f))):
            ts = T0 + r.integers(0, WINDOW_S)
            for _ in range(int(r.integers(5, 15))):
                self.tx(ts, w, self.cp(), r.lognormal(-3.0, 0.8))

    def otc(self, w, f):
        r = self.rng
        pool = [self.cp() for _ in range(int(r.integers(3, 6)))]
        for _ in range(max(4, int(r.integers(6, 25) * f))):
            v = float(r.choice([5, 10, 20, 25, 50, 100])) if r.random() < 0.6 else r.lognormal(3.0, 0.8)
            c = pool[r.integers(len(pool))]; ts = T0 + r.integers(0, WINDOW_S)
            (self.tx(ts, c, w, v) if r.random() < 0.5 else self.tx(ts, w, c, v))


def build(seed=42):
    g = Gen(seed); labels = []
    for kind, n in COUNTS.items():
        for i in range(n):
            w = f"w_{kind}_{i:04d}"
            f = g.rng.lognormal(0, 0.8 if g.rng.random() < 0.15 else 0.35)   # 15% noisy wallets
            if kind == "exchange_hot_wallet":
                g.simple(w, int(700 * f), 0.5, 0.75, -1.6, 1.2, 0.02)
            elif kind == "exchange_deposit_address":
                g.deposit(w, f)
            elif kind == "custodial_wallet":
                g.simple(w, int(150 * f), 0.45, 0.35, -3.0, 1.5, 0.05)
            elif kind == "otc_desk":
                g.otc(w, f)
            elif kind == "payment_processor":
                g.processor(w, f)
            else:
                g.simple(w, int(g.rng.lognormal(np.log(10), 0.8)), 0.5, 0.25, -3.5, 1.3, 0.15, pool_size=5)
            if kind != "private_user":
                labels.append((w, kind))
    tx = pd.DataFrame(g.rows, columns=["timestamp", "from", "to", "value"]).sort_values("timestamp")
    tx.insert(0, "txhash", [f"0x{i:010x}" for i in range(len(tx))])
    truth_all = pd.DataFrame(
        [(f"w_{k}_{i:04d}", k) for k, n in COUNTS.items() for i in range(n)], columns=["wallet", "true_type"])
    build.truth_all = truth_all
    return tx, pd.DataFrame(labels, columns=["wallet", "vasp_type"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/synthetic"); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    tx, lab = build(a.seed)
    tx.to_csv(f"{a.out}/transactions.csv", index=False); lab.to_csv(f"{a.out}/eval_labels.csv", index=False)
    build.truth_all.to_csv(f"{a.out}/wallet_truth_all.csv", index=False)
    print(f"{len(tx):,} transactions, {len(lab)} labelled VASP wallets -> {a.out}")
