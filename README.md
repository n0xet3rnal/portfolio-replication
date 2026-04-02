# S&P 500 Portfolio Replication (DA6701 - Assignment 4)

## Overview
This project builds a synthetic tracking portfolio to replicate the daily return profile of the S&P 500 Index using a limited subset of constituent stocks under a cardinality constraint (`k <= 50`).

Instead of solving the exact Mixed-Integer Quadratic Program (MIQP), which is NP-hard, the project uses three practical approximation pipelines:

1. **Greedy Forward Selection + NNLS**
2. **Forward-Backward Swap Refinement + NNLS**
3. **Sparse Quadratic Optimization (Hard-Threshold PGD) + NNLS**

The code is modular and split into four files:

- `data_utils.py` - data loading, preprocessing, split logic, and evaluation metrics
- `methods.py` - replication methods (selection + weighting)
- `pipeline.py` - orchestration, evaluation, and plotting
- `replication.py` - runnable entry script

---

## Data and Time Splits

### Data Source Assumption
- Input folder: `data/`
- Files: one CSV per ticker, including benchmark `^GSPC.csv`
- Expected columns include `Date` and either `Adj Close` or `Close`

### Date Windows Used
- **Train:** 2020-01-01 to 2023-12-31
- **Validation/Test:** 2024-01-01 to 2025-06-30
- **Holdout:** 2025-07-01 to 2025-12-31

These windows are defined in `SplitConfig` in `data_utils.py`.

---

## How the Codebase Works

## 1) `data_utils.py`
This module handles data engineering and evaluation utilities.

### Main responsibilities
1. Load all ticker files from `data/`.
2. Build price series per ticker using:
   - `Adj Close` if available, else `Close`.
3. Convert price series to daily simple returns.
4. Align stock returns with benchmark returns.
5. Remove sparse tickers via missing-value threshold (`max_missing_ratio=0.15`).
6. Keep only fully observed dates for stable optimization.
7. Split aligned data into train/validation/holdout.
8. Compute replication metrics.

### Key functions
- `_load_single_ticker(...)`: reads and cleans one ticker CSV
- `load_price_matrix(...)`: loads all stocks and benchmark
- `prices_to_returns(...)`: converts prices to returns
- `prepare_return_matrix(...)`: builds aligned `(X, y)`
- `split_by_dates(...)`: returns `train`, `validation`, `holdout` sets
- `compute_metrics(...)`: evaluates tracking and active return statistics
- `normalize_nonnegative_weights(...)`: enforces long-only normalized weights

### Metrics computed
For portfolio returns `Rp` and benchmark returns `Rb`:
- **Tracking Error (annualized):** `std(Rp - Rb) * sqrt(252)`
- Correlation between `Rp` and `Rb`
- Cumulative active return
- Annualized portfolio return
- Annualized benchmark return
- Mean active return (annualized)
- Daily active return standard deviation

---

## 2) `methods.py`
This module defines the replication methods and output structure.

### Data structure
- `ReplicationResult`: container for
  - method name
  - selected cardinality (`k`)
  - selected ticker list
  - fitted weights (Pandas Series)

### Method A: `greedy_forward_nnls(...)`
A forward-selection heuristic:
1. Start with empty selected set.
2. At each iteration, evaluate every remaining candidate by fitting NNLS on the candidate-augmented set.
3. Pick the stock that minimizes training SSE.
4. Repeat until `k` names are selected.
5. Refit final long-only normalized NNLS weights on selected names.

**Why this helps:** approximates combinatorial selection without solving full MIQP.

### Method B: `forward_backward_swap_nnls(...)`
A local-search refinement approach:
1. Build a feasible seed portfolio using Greedy + NNLS.
2. Try one-for-one swaps: remove one selected stock and add one non-selected stock.
3. Accept swaps that reduce training SSE after NNLS refit.
4. Repeat until no improving swap is found.

**Why this helps:** improves greedy local minima while preserving cardinality and long-only constraints.

### Method C: `sparse_quadratic_tracking(...)`
A sparse quadratic objective solver:
1. Optimize a quadratic tracking objective using projected gradient descent.
2. Enforce non-negativity by projection.
3. Enforce sparsity by hard-thresholding to top-`k` weights each iteration.
4. Normalize to a fully invested long-only portfolio.
5. Refit NNLS on final selected support for robust final weights.

**Why this helps:** directly targets sparse tracking with a computationally efficient heuristic.

---

## 3) `pipeline.py`
This module is the workflow coordinator.

### `run_pipeline(...)` does the following
1. Creates output directory if needed.
2. Loads/aligns returns and performs date split.
3. Runs method 1 (Greedy + NNLS), method 2 (Swap + NNLS), and method 3 (Sparse Quadratic + NNLS).
4. Evaluates all methods on validation and holdout windows.
5. Saves per-method holdings/weights files.
6. Saves combined result table sorted by holdout tracking error.
7. Generates holdout plots:
   - cumulative returns (benchmark vs methods)
   - cumulative active returns

### Plot helpers
- `plot_cumulative_holdout(...)`
- `plot_active_returns(...)`

---

## 4) `replication.py`
Simple entrypoint script.

### What it does
1. Resolves `data/` and `outputs/` paths relative to project root.
2. Calls `run_pipeline(...)` with `k_values=[40, 40, 40]`.
3. Prints compact summary of key tracking metrics.

---

## Usage Instructions

## Prerequisites
Use the project virtual environment and ensure required packages are installed (`pandas`, `numpy`, `scipy`, `matplotlib`).

## Run from project root
```bash
cd /home/jerry/Desktop/DA6701/Assn_4
./venv/bin/python replication.py
```

## Expected terminal output
A short table like:
- method
- k
- validation_tracking_error
- holdout_tracking_error

---

## Output Files
Generated in `outputs/`:

- `final_results.csv`
  - summary metrics for all three methods
- `weights_greedy_nnls.csv`
  - selected names and normalized weights for greedy method
- `weights_swap_nnls.csv`
  - selected names and normalized weights for swap-refined method
- `weights_sparse_quadratic.csv`
  - selected names and normalized weights for sparse quadratic method
- `holdout_cumulative_returns.png`
  - benchmark vs replication cumulative return curves
- `holdout_active_returns.png`
  - cumulative active return curves in holdout period

---

## Customization Guide

## Change cardinality values
In `replication.py`, change:
```python
results = run_pipeline(data_dir=data_dir, output_dir=output_dir, k_values=[40, 40, 40])
```

Examples:
- `[30, 30, 30]` to compare all three methods at `k=30`
- `[20, 40, 50]` for asymmetric cardinality settings

## Change split windows
Edit `SplitConfig` in `data_utils.py`.

## Change benchmark ticker
Pass a different benchmark ticker into `prepare_return_matrix(...)` if needed.

---

## Methodological Notes
1. Exact cardinality-constrained tracking optimization is MIQP and NP-hard.
2. This implementation uses scalable approximations suitable for assignment constraints.
3. Final weighting is long-only and fully invested due to NNLS + normalization.
4. Validation and holdout are separated to better assess out-of-sample behavior.

---

## Reproducibility and Stability
- Data alignment and NA handling are deterministic.
- Results may still shift if source CSV contents change.

---

## Troubleshooting
1. **Import errors**
   - Ensure you run from project root and use `./venv/bin/python`.
2. **No CSV files found**
   - Verify files are present under `data/`.
3. **Benchmark missing**
   - Confirm `data/^GSPC.csv` exists.
4. **Package not found**
   - Install dependencies inside `venv`.

---

## Assignment Deliverables Mapping
- **Python Code:** modular implementation with methods, pipeline, and plotting included.
- **At least two methodologies:** implemented and compared.
- **Train/Test and Holdout windows:** explicitly encoded and used.
- **Tracking objective focus:** evaluated via tracking error and active return diagnostics.
