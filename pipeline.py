from __future__ import annotations

"""Orchestration pipeline for S&P 500 replication experiments.

This module coordinates data prep, model fitting, evaluation, and plots.
"""

from pathlib import Path
from typing import Callable, Dict, List

import matplotlib.pyplot as plt
import pandas as pd

from methods import (
    ReplicationResult,
    forward_backward_swap_nnls,
    greedy_forward_nnls,
    sparse_quadratic_tracking,
)
from data_utils import (
    SplitConfig,
    compute_metrics,
    portfolio_returns,
    prepare_return_matrix,
    split_by_dates,
)


def _make_progress_printer(method_name: str) -> Callable[[int, int], None]:
    """Create a simple terminal progress bar callback for one method."""

    last_key = {"value": None}

    def _printer(current: int, total: int) -> None:
        total_safe = max(1, total)
        current_safe = max(0, min(current, total_safe))
        key = (current_safe, total_safe)
        if last_key["value"] == key:
            return
        last_key["value"] = key

        pct = int(100 * current_safe / total_safe)
        width = 30
        filled = int(width * current_safe / total_safe)
        bar = "#" * filled + "-" * (width - filled)
        print(
            f"\r[{method_name}] [{bar}] {pct:3d}% ({current_safe}/{total_safe})",
            end="",
            flush=True,
        )
        if current_safe >= total_safe:
            print()

    return _printer


def _cumulative_series(returns: pd.Series) -> pd.Series:
    """Convert daily returns into cumulative growth-minus-one series."""

    return (1.0 + returns).cumprod() - 1.0


def plot_cumulative_holdout(
    holdout_dates: pd.DatetimeIndex,
    benchmark_returns: pd.Series,
    method_returns: Dict[str, pd.Series],
    save_path: Path,
) -> None:
    """Plot holdout cumulative returns for benchmark and each method."""

    plt.figure(figsize=(12, 6))

    bench_curve = _cumulative_series(benchmark_returns.reindex(holdout_dates))
    plt.plot(holdout_dates, bench_curve, linewidth=2.5, label="Benchmark (^GSPC)")

    for method_name, ret in method_returns.items():
        curve = _cumulative_series(ret.reindex(holdout_dates))
        plt.plot(holdout_dates, curve, linewidth=2.0, label=method_name)

    plt.title("Holdout Cumulative Returns: Jul 2025 - Dec 2025")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_active_returns(
    holdout_dates: pd.DatetimeIndex,
    benchmark_returns: pd.Series,
    method_returns: Dict[str, pd.Series],
    save_path: Path,
) -> None:
    """Plot cumulative active returns (portfolio minus benchmark) in holdout."""

    plt.figure(figsize=(12, 6))

    for method_name, ret in method_returns.items():
        active = ret.reindex(holdout_dates) - benchmark_returns.reindex(holdout_dates)
        plt.plot(holdout_dates, active.cumsum(), linewidth=1.8, label=f"{method_name} active")

    plt.axhline(0.0, color="black", linewidth=1.0, alpha=0.5)
    plt.title("Holdout Cumulative Active Returns")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Active Return (simple sum)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def run_pipeline(
    data_dir: Path,
    output_dir: Path,
    k_values: List[int] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Execute the full replication workflow and save outputs.

    Returns a summary DataFrame sorted by lowest holdout tracking error.
    """

    if k_values is None:
        # Order: [greedy_k, swap_k, sparse_quadratic_k]
        k_values = [40, 40, 40]

    split_cfg = SplitConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build the aligned stock return matrix X and benchmark vector y.
    X, y = prepare_return_matrix(data_dir=data_dir, split_cfg=split_cfg)
    splits = split_by_dates(X, y, split_cfg)

    X_train, y_train = splits["train"]
    X_val, y_val = splits["validation"]
    X_hold, y_hold = splits["holdout"]

    results: List[ReplicationResult] = []

    # =========================
    # METHOD 1: GREEDY + NNLS
    # =========================
    if verbose:
        print("\nEntering Method 1: Greedy Forward Selection + NNLS")
    results.append(
        greedy_forward_nnls(
            X_train,
            y_train,
            k=k_values[0],
            progress_callback=_make_progress_printer("greedy_nnls") if verbose else None,
        )
    )

    # =====================================
    # METHOD 2: SWAP-REFINED GREEDY + NNLS
    # =====================================
    k_swap = k_values[1] if len(k_values) > 1 else k_values[0]
    if verbose:
        print("\nEntering Method 2: Forward-Backward Swap + NNLS")
    results.append(
        forward_backward_swap_nnls(
            X_train,
            y_train,
            k=k_swap,
            progress_callback=_make_progress_printer("swap_nnls") if verbose else None,
        )
    )

    # ==============================================
    # METHOD 3: SPARSE QUADRATIC OPTIMIZATION + NNLS
    # ==============================================
    k_sparse = k_values[2] if len(k_values) > 2 else k_values[0]
    if verbose:
        print("\nEntering Method 3: Sparse Quadratic Optimization + NNLS")
    results.append(
        sparse_quadratic_tracking(
            X_train,
            y_train,
            k=k_sparse,
            progress_callback=_make_progress_printer("sparse_quadratic") if verbose else None,
        )
    )

    rows = []
    holdout_ret_curves: Dict[str, pd.Series] = {}

    # Evaluate each fitted method on validation and holdout windows.
    for res in results:
        val_ret = portfolio_returns(X_val, res.weights)
        hold_ret = portfolio_returns(X_hold, res.weights)

        val_metrics = compute_metrics(val_ret, y_val)
        hold_metrics = compute_metrics(hold_ret, y_hold)

        row = {
            "method": res.method,
            "k": res.k,
            "validation_tracking_error": val_metrics["tracking_error"],
            "validation_correlation": val_metrics["correlation"],
            "validation_cumulative_active_return": val_metrics["cumulative_active_return"],
            "holdout_tracking_error": hold_metrics["tracking_error"],
            "holdout_mean_active_return_annualized": hold_metrics["mean_active_return_annualized"],
            "holdout_annualized_portfolio_return": hold_metrics["annualized_portfolio_return"],
            "holdout_annualized_benchmark_return": hold_metrics["annualized_benchmark_return"],
            "holdout_correlation": hold_metrics["correlation"],
            "holdout_active_return_std_daily": hold_metrics["active_return_std_daily"],
            "holdout_cumulative_active_return": hold_metrics["cumulative_active_return"],
            "selected": ",".join(res.selected),
        }
        rows.append(row)
        holdout_ret_curves[res.method] = hold_ret

        # Persist holdings so composition can be inspected independently.
        weights_df = (
            res.weights.sort_values(ascending=False)
            .rename_axis("ticker")
            .reset_index(name="weight")
        )
        weights_df.to_csv(output_dir / f"weights_{res.method}.csv", index=False)

    result_df = pd.DataFrame(rows).sort_values(by="holdout_tracking_error", ascending=True)
    result_df.to_csv(output_dir / "final_results.csv", index=False)

    plot_cumulative_holdout(
        holdout_dates=X_hold.index,
        benchmark_returns=y_hold,
        method_returns=holdout_ret_curves,
        save_path=output_dir / "holdout_cumulative_returns.png",
    )
    plot_active_returns(
        holdout_dates=X_hold.index,
        benchmark_returns=y_hold,
        method_returns=holdout_ret_curves,
        save_path=output_dir / "holdout_active_returns.png",
    )

    return result_df
