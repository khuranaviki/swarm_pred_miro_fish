"""
pipeline/batch_generator.py — Pluggable batch generators for the SwarmPred training loop.

Two strategies with a shared BatchResult interface so trainer.py works
identically regardless of problem type:

  RollingWindowBatchGenerator  — TIME_SERIES
    Slides a fixed training window forward through ordered data.
    Each batch = (train_window rows, val_window rows immediately after).
    Advances by step_size rows per batch.
    Warm-started models learn progressively across time.

  StratifiedBatchGenerator  — CROSS_SECTIONAL
    Draws non-overlapping stratified samples from the full dataset.
    Maintains target class balance per batch (important for attrition, churn).
    For regression, falls back to simple random sampling.
    A single holdout validation set is drawn once and reused across all batches.

Factory:
  make_batch_generator(X, y, problem_spec, **kwargs)
  → returns the appropriate generator based on problem_spec.batch_strategy.

Context dict (attached to every BatchResult):
  Used by OrchestratorMemory to bucket predictions by data regime so the
  system learns "in volatile Q4 weekday batches, agent_3 is most reliable".
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Iterator, List, Callable


# ── Shared result ─────────────────────────────────────────────────────

@dataclass
class BatchResult:
    """One batch of training + validation data, plus context metadata."""
    batch_num:     int
    total_batches: int
    X_train:       pd.DataFrame
    y_train:       np.ndarray
    X_val:         pd.DataFrame
    y_val:         np.ndarray
    context:       dict   # regime metadata for memory bucketing


# ── Rolling window (time series) ──────────────────────────────────────

class RollingWindowBatchGenerator:
    """
    Sliding window batch generator for ordered (time-series) data.

    Window layout for each batch i:
      |← train_window →|← val_window →|
      start_i           end_train_i     end_val_i

    Between batches the whole window advances by step_size rows.

    Defaults (if not specified):
      train_window = 60% of data
      val_window   = 10% of data
      step_size    = val_window   (non-overlapping validation windows)

    Context keys per batch:
      batch_num, start_idx, end_idx, val_start, val_end,
      y_mean, y_std, y_cv
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        train_window: Optional[int] = None,
        val_window:   Optional[int] = None,
        step_size:    Optional[int] = None,
        min_train_rows: int = 100,
    ):
        self.X = X.reset_index(drop=True)
        self.y = np.asarray(y)
        n = len(self.X)

        self.train_window   = train_window or max(min_train_rows, int(n * 0.60))
        self.val_window     = val_window   or max(10, int(n * 0.10))
        self.step_size      = step_size    or self.val_window
        self.min_train_rows = min_train_rows

        # Precompute all valid batch start positions
        self._starts: List[int] = []
        start = 0
        while True:
            end_train = start + self.train_window
            end_val   = end_train + self.val_window
            if end_val > n:
                break
            if (end_train - start) >= self.min_train_rows:
                self._starts.append(start)
            start += self.step_size

    @property
    def total_batches(self) -> int:
        return len(self._starts)

    def __len__(self) -> int:
        return self.total_batches

    def __iter__(self) -> Iterator[BatchResult]:
        for i, start in enumerate(self._starts):
            end_train = start + self.train_window
            end_val   = end_train + self.val_window

            X_tr  = self.X.iloc[start:end_train]
            y_tr  = self.y[start:end_train]
            X_val = self.X.iloc[end_train:end_val]
            y_val = self.y[end_train:end_val]

            y_mean = float(np.mean(y_tr))
            y_std  = float(np.std(y_tr))  + 1e-9
            y_cv   = y_std / (abs(y_mean) + 1e-9)

            context = {
                "batch_num":    i + 1,
                "total_batches": self.total_batches,
                "start_idx":    start,
                "end_idx":      end_train,
                "val_start":    end_train,
                "val_end":      end_val,
                "y_mean":       y_mean,
                "y_std":        y_std,
                "y_cv":         y_cv,
                "window_size":  self.train_window,
            }

            yield BatchResult(
                batch_num     = i + 1,
                total_batches = self.total_batches,
                X_train       = X_tr,
                y_train       = y_tr,
                X_val         = X_val,
                y_val         = y_val,
                context       = context,
            )


# ── Stratified random (cross-sectional) ───────────────────────────────

class StratifiedBatchGenerator:
    """
    Non-overlapping stratified batch generator for cross-sectional data.

    Procedure:
      1. Draw a stratified holdout validation set once at init.
      2. Partition remaining rows into non-overlapping batches,
         each stratified to match the overall class balance.
      3. For regression, falls back to random sampling.

    The same X_val / y_val is reused across all batches so the
    training loop can track validation improvement across batches
    on a consistent holdout.

    Context keys per batch:
      batch_num, batch_size, positive_rate (classification),
      y_mean, y_std, y_cv
    """

    def __init__(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        batch_size:  Optional[int] = None,
        val_ratio:   float = 0.10,
        stratify:    bool  = True,
        seed:        int   = 42,
    ):
        self._rng     = np.random.RandomState(seed)
        self.stratify = stratify
        y             = np.asarray(y)
        n             = len(X)

        # Draw validation holdout (stratified, drawn once)
        val_n    = max(50, int(n * val_ratio))
        val_idx, train_idx = self._split_indices(np.arange(n), y, val_n, stratify)

        self.X_val = X.iloc[val_idx].reset_index(drop=True)
        self.y_val = y[val_idx]

        X_pool = X.iloc[train_idx].reset_index(drop=True)
        y_pool = y[train_idx]

        # Batch size default: ~10% of pool, min 200
        self.batch_size = batch_size or max(200, len(X_pool) // 10)

        # Partition pool into non-overlapping batches
        self._batches = self._partition(X_pool, y_pool, self.batch_size, stratify)

    # ── Batch partition helpers ───────────────────────────────────────

    def _split_indices(
        self,
        indices: np.ndarray,
        y: np.ndarray,
        n_val: int,
        stratify: bool,
    ):
        """Return (val_indices, train_indices) with optional stratification."""
        classes = np.unique(y[indices])
        is_classif = stratify and 2 <= len(classes) <= 20

        if not is_classif:
            val_idx = self._rng.choice(indices, size=n_val, replace=False)
            train_idx = np.setdiff1d(indices, val_idx)
            return val_idx, train_idx

        val_idx = []
        for cls in classes:
            cls_mask = y[indices] == cls
            cls_idx  = indices[cls_mask]
            n_cls    = max(1, int(n_val * cls_mask.mean()))
            chosen   = self._rng.choice(cls_idx, size=min(n_cls, len(cls_idx)), replace=False)
            val_idx.extend(chosen.tolist())

        val_idx   = np.array(val_idx)
        train_idx = np.setdiff1d(indices, val_idx)
        return val_idx, train_idx

    def _partition(
        self,
        X_pool: pd.DataFrame,
        y_pool: np.ndarray,
        batch_size: int,
        stratify: bool,
    ):
        """Shuffle pool and cut into fixed-size non-overlapping batches."""
        n       = len(X_pool)
        indices = np.arange(n)
        self._rng.shuffle(indices)

        batches = []
        for start in range(0, n, batch_size):
            end  = min(start + batch_size, n)
            size = end - start
            if size < 10:
                break
            idx = indices[start:end]
            batches.append((
                X_pool.iloc[idx].reset_index(drop=True),
                y_pool[idx],
            ))
        return batches

    # ── Iterator ─────────────────────────────────────────────────────

    @property
    def total_batches(self) -> int:
        return len(self._batches)

    def __len__(self) -> int:
        return self.total_batches

    def __iter__(self) -> Iterator[BatchResult]:
        for i, (X_tr, y_tr) in enumerate(self._batches):
            classes      = np.unique(y_tr)
            is_clf       = 2 <= len(classes) <= 20
            pos_rate     = float(np.mean(y_tr == y_tr.max())) if is_clf else 1.0
            y_mean       = float(np.mean(y_tr))
            y_std        = float(np.std(y_tr)) + 1e-9

            context = {
                "batch_num":     i + 1,
                "total_batches": self.total_batches,
                "batch_size":    len(X_tr),
                "positive_rate": pos_rate,
                "y_mean":        y_mean,
                "y_std":         y_std,
                "y_cv":          y_std / (abs(y_mean) + 1e-9),
            }

            yield BatchResult(
                batch_num     = i + 1,
                total_batches = self.total_batches,
                X_train       = X_tr,
                y_train       = y_tr,
                X_val         = self.X_val,
                y_val         = self.y_val,
                context       = context,
            )


# ── Factory ───────────────────────────────────────────────────────────

def make_batch_generator(
    X: pd.DataFrame,
    y: np.ndarray,
    problem_spec,
    batch_size:   Optional[int] = None,
    train_window: Optional[int] = None,
    val_window:   Optional[int] = None,
    step_size:    Optional[int] = None,
) -> "RollingWindowBatchGenerator | StratifiedBatchGenerator":
    """
    Factory: return the right BatchGenerator for a ProblemSpec.

    Args:
        X, y           — full feature matrix and target (pre-split by caller)
        problem_spec   — ProblemSpec from problem_detector.detect_problem()
        batch_size     — cross-sectional: rows per batch
        train_window   — time-series: rows in training window
        val_window     — time-series: rows in validation window
        step_size      — time-series: rows to advance per batch
    """
    strategy = problem_spec.batch_strategy

    if strategy == "ROLLING_WINDOW":
        gen = RollingWindowBatchGenerator(
            X=X, y=y,
            train_window=train_window,
            val_window=val_window,
            step_size=step_size,
        )
        print(f"  RollingWindow: {gen.total_batches} batches  "
              f"(train={gen.train_window} rows, val={gen.val_window} rows, "
              f"step={gen.step_size} rows)")

    elif strategy in ("RANDOM", "STRATIFIED"):
        gen = StratifiedBatchGenerator(
            X=X, y=y,
            batch_size=batch_size,
            stratify=(strategy == "STRATIFIED"),
        )
        print(f"  {strategy}: {gen.total_batches} batches  "
              f"(batch_size={gen.batch_size} rows, "
              f"val_holdout={len(gen.X_val)} rows)")

    else:
        raise ValueError(
            f"Unknown batch_strategy '{strategy}'. "
            f"Expected ROLLING_WINDOW | RANDOM | STRATIFIED."
        )

    return gen


# ── Adaptive batch generator ──────────────────────────────────────────

class AdaptiveBatchGenerator:
    """
    Two-phase batch generator for time-series data.

    Cold phase: first `cold_batches` batches use a large window (`cold_window`)
                for robust bootstrap training.
    Warm phase: remaining data uses a small window (`warm_window`) to give
                more evolution cycles over the tail of the dataset.

    Both phases use the same `val_window`.
    Batches are renumbered globally (1..total) and each batch context
    carries a "phase" key: "cold" or "warm".
    """

    def __init__(self, X, y, cold_window, warm_window, val_window, cold_batches=3):
        # Cold gen covers first cold_batches worth of rows
        cold_n = cold_batches * (cold_window + val_window)
        cold_n = min(cold_n, len(X))
        self._cold = RollingWindowBatchGenerator(
            X=X.iloc[:cold_n], y=y[:cold_n],
            train_window=cold_window, val_window=val_window, step_size=cold_window,
        )
        # Warm gen covers the rest
        self._warm = None
        if cold_n < len(X):
            self._warm = RollingWindowBatchGenerator(
                X=X.iloc[cold_n:].reset_index(drop=True),
                y=y[cold_n:],
                train_window=warm_window, val_window=val_window, step_size=warm_window,
            )
        n_warm = self._warm.total_batches if self._warm else 0
        self._total = self._cold.total_batches + n_warm
        print(f"  AdaptiveBatch: {self._cold.total_batches} cold batches "
              f"(window={cold_window}) + {n_warm} warm batches (window={warm_window})")

    @property
    def total_batches(self): return self._total
    def __len__(self): return self._total

    def __iter__(self):
        g = 0
        for b in self._cold:
            g += 1
            yield BatchResult(g, self._total, b.X_train, b.y_train, b.X_val, b.y_val,
                              {**b.context, "batch_num": g, "total_batches": self._total, "phase": "cold"})
        if self._warm:
            for b in self._warm:
                g += 1
                yield BatchResult(g, self._total, b.X_train, b.y_train, b.X_val, b.y_val,
                                  {**b.context, "batch_num": g, "total_batches": self._total, "phase": "warm"})


def make_batch_generator_factory(
    X: pd.DataFrame,
    y: np.ndarray,
    problem_spec,
    batch_size=None,
    train_window=None,
    val_window=None,
    step_size=None,
    cold_window=None,
    warm_window=None,
    cold_batches=3,
) -> Callable:
    """
    Returns a zero-argument factory that creates a fresh BatchGenerator each call.
    Used by BatchTrainer for cycling (re-running data when convergence not yet reached).
    If cold_window and warm_window are both set, creates AdaptiveBatchGenerator.
    Otherwise delegates to make_batch_generator.
    """
    def factory():
        if cold_window is not None and warm_window is not None:
            vw = val_window or max(100, warm_window // 10)
            return AdaptiveBatchGenerator(
                X=X, y=y,
                cold_window=cold_window,
                warm_window=warm_window,
                val_window=vw,
                cold_batches=cold_batches,
            )
        return make_batch_generator(
            X=X, y=y,
            problem_spec=problem_spec,
            batch_size=batch_size,
            train_window=train_window,
            val_window=val_window,
            step_size=step_size,
        )
    return factory
