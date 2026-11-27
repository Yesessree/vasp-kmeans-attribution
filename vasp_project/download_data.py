"""Download Kaggle datasets for this project (run on YOUR machine; needs a Kaggle account).

Setup once:
  1. pip install kaggle
  2. Kaggle -> Settings -> API -> "Create New Token" -> save kaggle.json to ~/.kaggle/kaggle.json
     (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json)
Then:  python download_data.py            (downloads all)
       python download_data.py --only vagifa
"""
import argparse, os

DATASETS = {
    # wallet-level aggregated features with a FLAG (fraud) column, 9,841 rows
    "vagifa": "vagifa/ethereum-frauddetection-dataset",
    # raw Ethereum transaction records (txhash, timestamp, from, to, value); large files
    "chaitya": "chaitya0623/ethereum-transactions-for-fraud-detection",
    # Ethereum phishing transaction network (edge list)
    "xblock": "xblock/ethereum-phishing-transaction-network",
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", choices=list(DATASETS)); ap.add_argument("--out", default="data/kaggle")
    a = ap.parse_args()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    for key, slug in DATASETS.items():
        if a.only and key != a.only:
            continue
        dest = os.path.join(a.out, key); os.makedirs(dest, exist_ok=True)
        print(f"downloading {slug} -> {dest}")
        try:
            api.dataset_download_files(slug, path=dest, unzip=True, quiet=False)
        except Exception as e:  # slug moved, no access, or terms not accepted
            print(f"  failed: {e}\n  open https://www.kaggle.com/datasets/{slug} in a browser, accept the terms, and retry.")
    print("done. See README.md for how to run the pipeline on each dataset.")


if __name__ == "__main__":
    main()
