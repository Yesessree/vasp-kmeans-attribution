# Data guide

## What is in `data/synthetic/` (simulated demo data)

| File | Rows | What it is |
|---|---|---|
| `transactions.csv` | 61,030 | The raw input: one row per transfer between two addresses. |
| `eval_labels.csv` | 250 | Confirmed VASP wallets and their true type. Read ONLY at the validation step. |
| `wallet_truth_all.csv` | 850 | The simulator's true type for every generated wallet, including the 600 private users. For inspection only; the pipeline never reads it. |

### `transactions.csv` columns

| Column | Meaning | Example |
|---|---|---|
| `txhash` | Transfer ID | `0x00000051b1` |
| `timestamp` | Unix time in seconds (a 90-day window) | `1702656465` |
| `from` | Sending address | `cp_00021142` |
| `to` | Receiving address | `w_exchange_deposit_address_0003` |
| `value` | Amount in coin units | `0.014042` |

Address names such as `w_exchange_hot_wallet_0027` reveal the simulated type so you can follow examples. The pipeline ignores names and uses behaviour only. `cp_...` addresses are anonymous counterparties.

### `eval_labels.csv` columns
`wallet` (address) and `vasp_type`, one of: `exchange_hot_wallet` (40), `exchange_deposit_address` (80), `custodial_wallet` (60), `otc_desk` (30), `payment_processor` (40).

### How the simulated types behave

| Type | Simulated behaviour |
|---|---|
| exchange_hot_wallet | ~700 transfers, half in and half out, almost every partner new |
| exchange_deposit_address | many small deposits from new senders, then 1 to 3 sweeps to one sink |
| custodial_wallet | ~150 transfers, partners often repeat |
| otc_desk | ~6 to 25 large transfers, 60% round amounts, 3 to 5 fixed partners |
| payment_processor | many small payments in, payouts in batches sharing one timestamp |
| private_user | ~10 transfers, a few repeated partners (not a VASP; unlabeled) |

15% of wallets get extra random variation so the types overlap, as real wallets do.

## What the pipeline computes: `results/wallet_features.csv` (18 features per wallet)

| Family | Feature | Meaning |
|---|---|---|
| Frequency | `tx_count` | Number of transfers |
| | `active_day_ratio` | Share of days in the window with activity |
| | `mean_gap_hours`, `burstiness` | Average time between transfers; how uneven it is |
| | `in_out_ratio` | (incoming + 1) / (outgoing + 1) |
| Counterparty | `unique_senders`, `unique_receivers` | Distinct partners by direction |
| | `cp_entropy` | Diversity of partners (Shannon entropy) |
| | `top_cp_share`, `repeat_cp_share` | Share with the top partner; share with repeat partners |
| Flow | `total_in`, `total_out` | Value received and sent |
| | `flow_through` | min(in, out) / max(in, out); near 1 = pass-through |
| | `holding_hours` | Average time from receiving to next sending |
| | `gini_amounts` | Inequality of transfer sizes |
| | `round_share` | Share of round-number amounts |
| | `sweep_share` | Share of outgoing value going to the top receiver |
| | `batch_out_share` | Share of outgoing transfers sent in same-second batches |

## `data/kaggle/vagifa/transaction_dataset.csv` (real data)
Kaggle `vagifa/ethereum-frauddetection-dataset`: 9,841 rows (one Ethereum account each), 51 columns, 2,179 rows with `FLAG` = 1 (fraud).

| Column group | Examples |
|---|---|
| Identifiers (ignored by clustering) | `Unnamed: 0`, `Index`, `Address` |
| Label (used only to check results) | `FLAG` (1 = fraud, 0 = not flagged) |
| Timing | `Avg min between sent tnx`, `Avg min between received tnx`, `Time Diff between first and last (Mins)` |
| Counts | `Sent tnx`, `Received Tnx`, `Number of Created Contracts`, `Unique Received From Addresses`, `Unique Sent To Addresses` |
| Values | min / max / avg value received and sent, `total Ether sent`, `total ether received`, `total ether balance` |
| Token (ERC20) | `Total ERC20 tnxs`, ERC20 totals and unique counterparties, token types (text; ignored) |

Column names contain stray spaces; the code strips them. Blank numeric cells are treated as 0. This table is already aggregated per account, so it uses `run_tabular_kaggle.py` instead of the transaction pipeline. It has no VASP labels.

Other Kaggle datasets are listed in README.md and fetched with `python download_data.py`.
