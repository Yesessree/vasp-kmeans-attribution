# K-Means Clustering of Cryptocurrency Wallet Behavior for Automated VASP Attribution

Project ID SIH26182 | Kolli Yesessree | Reg. No. 12407751 | Roll No. 36 | Guide: Bhupinder Singh

## What the project does (one paragraph)
Take raw transfers between blockchain addresses (no names, no labels), describe every wallet by how it behaves, group similar wallets with k-means, and name each group with the closest known VASP type (exchange hot wallet, deposit address, custodial wallet, OTC desk, payment processor, private user). Confirmed VASP wallets are used only at the end, to score the result.

```
transactions.csv --> features (18 per wallet) --> log + z-score --> k-means --> match to VASP profiles --> validate
                                                                   (no labels)                          (labels used here only)
```

## Run it in 3 commands
```bash
pip install -r requirements.txt
python run_demo.py                 # narrated walkthrough, about 1 minute (saved copy: results/demo_run_log.txt)
python run_pipeline.py --tx data/synthetic/transactions.csv --eval-labels data/synthetic/eval_labels.csv --out results
```
Requires Python 3.9 or newer. Optional: `python tests/test_pipeline.py`.

## Folder map
```
README.md                  this file
data/DATA_DICTIONARY.md    every file and column explained
data/synthetic/            demo data: transactions.csv, eval_labels.csv, wallet_truth_all.csv
data/kaggle/vagifa/        REAL Kaggle dataset (Ethereum fraud, 9,841 accounts): transaction_dataset.csv
run_demo.py                step-by-step narrated run
run_pipeline.py            full pipeline with outputs and plots
run_tabular_kaggle.py      pipeline for the pre-aggregated Kaggle table
download_data.py           downloads Kaggle datasets (needs your Kaggle API token)
prepare_kaggle_transactions.py   converts a raw Kaggle transaction file
generate_synthetic.py      rebuilds the demo data (seeded)
vasp_attribution/          features, preprocess, clustering, attribution, evaluation, baselines, plots
tests/                     smoke tests
results/                   outputs of the synthetic demo run (tables, plots, metrics.json, demo_run_log.txt)
results_kaggle_vagifa/     outputs of the run on the real Kaggle dataset
```

## Where each paper step lives
| Paper step | File |
|---|---|
| Features (O1) | `vasp_attribution/features.py` |
| Eq. 1 scaling | `preprocess.py` |
| k-means, Eq. 2 to 4, k selection (O2) | `clustering.py` |
| Profile matching (Table III, Eq. 5, 6) | `attribution.py` |
| Validation and metrics (O3) | `evaluation.py` |
| Baselines (O4) | `baselines.py` |

## Demo results (synthetic data: read this first)
The demo data is simulated and shaped by the same assumptions as the profiles, and the profiles were adjusted once after a first run on it. These numbers show that the code works; they are not real-world accuracy.

| Measure | Value |
|---|---|
| Wallets / chosen k / confirmed wallets scored | 4,986 / 7 / 250 |
| Attribution accuracy / macro-F1 | 0.756 / 0.705 |
| Cluster purity / ARI / NMI | 0.828 / 0.783 / 0.870 |
| GMM and Ward (purity / ARI) | 0.600 / 0.371 |
| DBSCAN (purity / ARI) | 0.960 / 0.739 |
| Random forest, supervised reference (accuracy) | 0.988 |

Known weakness: all 60 custodial wallets fell into the hot-wallet cluster, so custodial F1 = 0 and hot-wallet precision = 0.41. Also, the "private user" wallet `w_private_user_0010` was attributed to `otc_desk`; users are not scored, but it shows false positives happen.

## Real Kaggle dataset (included)
`data/kaggle/vagifa/transaction_dataset.csv` is the Kaggle dataset `vagifa/ethereum-frauddetection-dataset`: 9,841 Ethereum accounts, 51 columns, one row per account with aggregated behaviour (time between transfers, sent and received counts, unique partners, Ether totals, ERC20 columns) and a `FLAG` column (1 = fraud, 2,179 accounts = 22.14%). Kaggle could not be reached directly from the build environment, so the file was copied from a public GitHub repository that re-hosts it (`eltontay/Ethereum-Fraud-Detection`, file `Data/address_data_k.csv`). Check the dataset's licence and terms on its Kaggle page before redistributing it. To re-download from Kaggle itself: `pip install kaggle`, save your token to `~/.kaggle/kaggle.json`, then `python download_data.py --only vagifa`.

Run it:
```bash
python run_tabular_kaggle.py --csv data/kaggle/vagifa/transaction_dataset.csv --label-col FLAG --out results_kaggle_vagifa
```
Result of my run (k chosen = 11, 24 features after dropping 14 correlated ones):

| Check against FLAG | Value |
|---|---|
| Cluster purity | 0.787 (always guessing "not fraud" scores 0.779) |
| ARI / NMI | 0.025 / 0.095 |
| Fraud rate per cluster | from 1.2% to 52.1% across the larger clusters |

How to read it: this dataset marks fraud, not VASP type, so it cannot validate VASP attribution. The weak ARI and NMI mean the clusters do not neatly split fraud from non-fraud, although fraud rates do differ clearly between clusters (cluster 5 holds 2,008 accounts, 52% fraud; cluster 0 holds 2,077 accounts, 1.2% fraud). Some clusters are tiny (1, 2 and 10 accounts), a sign that outliers are pulling k-means. Use it to show the method runs on real data, not as evidence of VASP attribution accuracy.

Other Kaggle sets (not included; download with `download_data.py`):
| Key | Kaggle dataset | Notes |
|---|---|---|
| chaitya | `chaitya0623/ethereum-transactions-for-fraud-detection` | Raw transactions; convert with `prepare_kaggle_transactions.py`, then `run_pipeline.py`. Check file names and value units |
| xblock | `xblock/ethereum-phishing-transaction-network` | Edge list; needs your own conversion |

No Kaggle set has confirmed VASP labels. To validate VASP attribution on real data, supply your own labelled wallets as `eval_labels.csv` with columns `wallet,vasp_type`.

## Difference from the paper
The code matches centroids to profiles with cosine distance; the paper's Eq. 6 shows Euclidean distance. Update Eq. 6 if you keep this choice.
