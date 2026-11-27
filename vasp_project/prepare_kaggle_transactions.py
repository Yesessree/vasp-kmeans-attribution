"""Convert a raw Kaggle transaction CSV into the schema run_pipeline.py expects.

Target columns: timestamp (unix seconds), from, to, value.
Example (chaitya0623 first_order_df, columns txhash/timestamp/from/to/value):
  python prepare_kaggle_transactions.py --input data/kaggle/chaitya/<file>.csv --output data/real/transactions.csv --value-divisor 1e18
Check the file's units first: use --value-divisor 1e18 if values are in wei, 1 if already in ETH.
"""
import argparse
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--time-col", default="timestamp"); ap.add_argument("--from-col", default="from")
    ap.add_argument("--to-col", default="to"); ap.add_argument("--value-col", default="value")
    ap.add_argument("--value-divisor", type=float, default=1.0)
    ap.add_argument("--ms", action="store_true", help="timestamps are in milliseconds")
    ap.add_argument("--max-rows", type=int, default=None)
    a = ap.parse_args()
    df = pd.read_csv(a.input, nrows=a.max_rows)
    print("columns found:", list(df.columns))
    out = pd.DataFrame({
        "timestamp": pd.to_numeric(df[a.time_col], errors="coerce") // (1000 if a.ms else 1),
        "from": df[a.from_col].astype(str).str.lower(),
        "to": df[a.to_col].astype(str).str.lower(),
        "value": pd.to_numeric(df[a.value_col], errors="coerce") / a.value_divisor})
    out = out.dropna()
    out.to_csv(a.output, index=False)
    print(f"wrote {len(out):,} rows -> {a.output}")


if __name__ == "__main__":
    main()
