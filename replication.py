from __future__ import annotations

"""Executable entrypoint for the S&P 500 replication assignment."""

from pathlib import Path

from pipeline import run_pipeline


def main() -> None:
    """Resolve paths, run pipeline, and print a compact summary."""

    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    output_dir = project_root / "outputs"

    # k-values map to [greedy_k, swap_k, sparse_quadratic_k].
    results = run_pipeline(data_dir=data_dir, output_dir=output_dir, k_values=[40, 40, 40])
    print("Portfolio replication run complete.")
    print(results[["method", "k", "validation_tracking_error", "holdout_tracking_error"]])


if __name__ == "__main__":
    main()
