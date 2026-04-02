from __future__ import annotations

"""Portfolio replication method implementations.

Each method returns selected tickers and long-only normalized weights.
"""

from dataclasses import dataclass
from typing import Callable, List

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from data_utils import normalize_nonnegative_weights


ProgressCallback = Callable[[int, int], None]


@dataclass
class ReplicationResult:
    """Container for one method's selected names and fitted weights."""

    method: str
    k: int
    selected: List[str]
    weights: pd.Series


def _sse_for_selection(X: pd.DataFrame, y: pd.Series, selected: List[str]) -> float:
    """Return in-sample sum of squared errors after NNLS fit on selected names."""

    if not selected:
        return np.inf
    x_sel = X[selected].to_numpy()
    y_vals = y.to_numpy()
    w, _ = nnls(x_sel, y_vals)
    residual = y_vals - x_sel @ w
    return float(np.dot(residual, residual))


def _fit_nnls_weights(X: pd.DataFrame, y: pd.Series, selected: List[str]) -> pd.Series:
    """Fit final nonnegative least squares weights on a selected subset."""

    x_sel = X[selected].to_numpy()
    y_vals = y.to_numpy()

    raw_w, _ = nnls(x_sel, y_vals)
    weights = pd.Series(raw_w, index=selected, dtype=float)
    weights = normalize_nonnegative_weights(weights)
    return weights


# ============================================================
# METHOD 1: GREEDY FORWARD SELECTION + NNLS
# ============================================================
def greedy_forward_nnls(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k: int,
    candidate_pool: List[str] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> ReplicationResult:
    """Greedy cardinality selection with NNLS objective minimization.

    Iteratively adds the stock that most reduces in-sample SSE.
    """

    if candidate_pool is None:
        candidate_pool = list(X_train.columns)

    selected: List[str] = []
    candidates = set(candidate_pool)
    y_vals = y_train.to_numpy()

    total_steps = min(k, len(candidate_pool))
    if progress_callback is not None:
        progress_callback(0, max(1, total_steps))

    # Build the portfolio one stock at a time until k names are selected.
    for step in range(total_steps):
        best_stock = None
        best_sse = np.inf

        for stock in list(candidates):
            trial = selected + [stock]
            x_trial = X_train[trial].to_numpy()
            w_trial, _ = nnls(x_trial, y_vals)
            residual = y_vals - x_trial @ w_trial
            sse = float(np.dot(residual, residual))

            if sse < best_sse:
                best_sse = sse
                best_stock = stock

        if best_stock is None:
            break

        selected.append(best_stock)
        candidates.remove(best_stock)

        if progress_callback is not None:
            progress_callback(step + 1, max(1, total_steps))

    if progress_callback is not None:
        progress_callback(max(1, total_steps), max(1, total_steps))

    weights = _fit_nnls_weights(X_train, y_train, selected)
    return ReplicationResult(method="greedy_nnls", k=len(selected), selected=selected, weights=weights)


# ============================================================
# METHOD 2: FORWARD-BACKWARD SWAP LOCAL SEARCH + NNLS
# ============================================================
def forward_backward_swap_nnls(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k: int,
    max_rounds: int = 8,
    swap_candidate_limit: int = 80,
    tolerance: float = 1e-10,
    progress_callback: ProgressCallback | None = None,
) -> ReplicationResult:
    """Refine a greedy portfolio by one-for-one swaps to reduce tracking SSE.

    Workflow:
    - Seed with greedy forward solution.
    - Evaluate remove-one/add-one swaps.
    - Keep improving swaps until convergence.
    """
    # Start from a strong initial feasible solution.
    seed = greedy_forward_nnls(X_train=X_train, y_train=y_train, k=k)
    selected = list(seed.selected)
    all_names = list(X_train.columns)
    current_sse = _sse_for_selection(X_train, y_train, selected)

    if progress_callback is not None:
        progress_callback(0, max(1, max_rounds))

    for round_idx in range(max_rounds):
        # Residual-driven candidate ranking focuses search on explanatory names.
        current_weights = _fit_nnls_weights(X_train, y_train, selected)
        residual = y_train - X_train[selected].dot(current_weights)
        unselected = [name for name in all_names if name not in selected]

        if not unselected:
            break

        ranked_add = (
            X_train[unselected].corrwith(residual).abs().sort_values(ascending=False).index.tolist()
        )
        add_pool = ranked_add[: min(swap_candidate_limit, len(ranked_add))]

        improved = False
        best_trial = selected
        best_trial_sse = current_sse

        for remove_name in list(selected):
            base = [name for name in selected if name != remove_name]
            for add_name in add_pool:
                trial = base + [add_name]
                trial_sse = _sse_for_selection(X_train, y_train, trial)
                if trial_sse + tolerance < best_trial_sse:
                    best_trial_sse = trial_sse
                    best_trial = trial
                    improved = True

        if not improved:
            if progress_callback is not None:
                progress_callback(round_idx + 1, max(1, max_rounds))
            break

        selected = best_trial
        current_sse = best_trial_sse

        if progress_callback is not None:
            progress_callback(round_idx + 1, max(1, max_rounds))

    if progress_callback is not None:
        progress_callback(max(1, max_rounds), max(1, max_rounds))

    weights = _fit_nnls_weights(X_train, y_train, selected)
    return ReplicationResult(
        method="swap_nnls",
        k=len(selected),
        selected=selected,
        weights=weights,
    )


# ============================================================
# METHOD 3: SPARSE QUADRATIC OPTIMIZATION (HARD-THRESHOLD PGD)
# ============================================================
def sparse_quadratic_tracking(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k: int,
    max_iter: int = 300,
    tolerance: float = 1e-9,
    progress_callback: ProgressCallback | None = None,
) -> ReplicationResult:
    """Solve a sparse tracking objective via projected gradient + top-k thresholding.

    Objective (up to constants):
        min_w  w'Qw - 2 c'w
    subject to:
        w >= 0, sum(w)=1, ||w||_0 <= k
    """
    x_mat = X_train.to_numpy()
    y_vec = y_train.to_numpy()
    names = list(X_train.columns)

    n = x_mat.shape[0]
    q_mat = (x_mat.T @ x_mat) / max(1, n)
    c_vec = (x_mat.T @ y_vec) / max(1, n)

    # Initialize from NNLS over full universe, then enforce top-k sparsity.
    full_w, _ = nnls(x_mat, y_vec)
    w = pd.Series(full_w, index=names, dtype=float)
    w = normalize_nonnegative_weights(w)

    if int((w > 0).sum()) > k:
        keep = w.nlargest(k).index
        w = w.where(w.index.isin(keep), 0.0)
        w = normalize_nonnegative_weights(w)

    # Gradient step size from Lipschitz bound of quadratic gradient.
    lip = max(1e-12, 2.0 * float(np.linalg.norm(q_mat, ord=2)))
    step = 1.0 / lip

    prev_obj = np.inf
    if progress_callback is not None:
        progress_callback(0, max(1, max_iter))

    for iter_idx in range(max_iter):
        w_vec = w.reindex(names).fillna(0.0).to_numpy()
        grad = 2.0 * (q_mat @ w_vec - c_vec)

        # Projected gradient step under non-negativity.
        candidate = np.maximum(w_vec - step * grad, 0.0)

        # Hard-threshold to enforce exact cardinality upper bound.
        if np.count_nonzero(candidate) > k:
            top_idx = np.argpartition(candidate, -k)[-k:]
            mask = np.zeros_like(candidate, dtype=bool)
            mask[top_idx] = True
            candidate = np.where(mask, candidate, 0.0)

        total = float(candidate.sum())
        if total > 1e-12:
            candidate = candidate / total

        obj = float(candidate @ q_mat @ candidate - 2.0 * c_vec @ candidate)
        if prev_obj - obj < tolerance:
            w = pd.Series(candidate, index=names)
            if progress_callback is not None:
                progress_callback(iter_idx + 1, max(1, max_iter))
            break

        w = pd.Series(candidate, index=names)
        prev_obj = obj

        if progress_callback is not None:
            progress_callback(iter_idx + 1, max(1, max_iter))

    if progress_callback is not None:
        progress_callback(max(1, max_iter), max(1, max_iter))

    selected = w[w > 0].sort_values(ascending=False).head(k).index.tolist()
    final_weights = _fit_nnls_weights(X_train, y_train, selected)
    return ReplicationResult(
        method="sparse_quadratic",
        k=len(selected),
        selected=selected,
        weights=final_weights,
    )
