"""Benign-only unsupervised anomaly detectors enforcing Protocol P4.

Both detectors:
- Fit strictly on BENIGN training rows (verified via ``assert_benign_only_labels``).
- Emit higher-is-more-anomalous continuous scores.
- Set a label-free binary anomaly threshold at the 99th percentile of benign training
  scores inside each fold, producing ``[score, binary_decision, vote_count]`` meta-features
  without touching attack labels or validation/test rows.
"""

from __future__ import annotations

import gc
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.nids.pipeline_utils import assert_benign_only_labels


UNSUP_META_FEATURE_NAMES: tuple[str, ...] = (
    "unsup_if_score",
    "unsup_pca_score",
    "unsup_if_bin",
    "unsup_pca_bin",
    "unsup_vote_count",
)


class BenignIsolationForest:
    """Isolation Forest fit strictly on benign-only training flows."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_samples: int = 2048,
        benign_quantile: float = 0.99,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.benign_quantile = benign_quantile
        self.random_state = random_state
        self.n_jobs = n_jobs
        self._model: IsolationForest | None = None
        self.benign_threshold_: float = float("nan")
        self.fit_rows_: int = 0

    def fit(self, X_benign: np.ndarray, y_benign: np.ndarray | None = None) -> "BenignIsolationForest":
        if y_benign is not None:
            assert_benign_only_labels(y_benign)
        X_arr = np.asarray(X_benign, dtype=np.float32)
        if len(X_arr) == 0:
            raise ValueError("BenignIsolationForest.fit received zero rows.")
        ms = min(self.max_samples, len(X_arr))
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=ms,
            contamination="auto",
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self._model.fit(X_arr)
        self.fit_rows_ = int(len(X_arr))
        # Estimate benign tail threshold on a deterministic cap of benign train rows for speed
        if len(X_arr) > 100_000:
            rng = np.random.default_rng(self.random_state)
            sub_idx = rng.choice(len(X_arr), size=100_000, replace=False)
            train_scores = self.score(X_arr[sub_idx])
        else:
            train_scores = self.score(X_arr)
        self.benign_threshold_ = float(np.quantile(train_scores, self.benign_quantile))
        return self

    def score(self, X: np.ndarray, batch_size: int = 100_000) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("BenignIsolationForest must be fit before scoring.")
        X_arr = np.asarray(X, dtype=np.float32)
        n = len(X_arr)
        out = np.empty(n, dtype=np.float64)
        # Chunk scoring to avoid large joblib worker buffers on 1M+ rows
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            out[start:end] = -self._model.decision_function(X_arr[start:end])
        return out

    def predict_binary(self, scores: np.ndarray) -> np.ndarray:
        return (np.asarray(scores, dtype=np.float64) >= self.benign_threshold_).astype(np.float32)


class BenignPCAReconstruction:
    """PCA reconstruction-error detector fit strictly on benign-only training flows."""

    def __init__(
        self,
        n_components: int = 15,
        benign_quantile: float = 0.99,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.benign_quantile = benign_quantile
        self.random_state = random_state
        self._scaler: StandardScaler | None = None
        self._pca: PCA | None = None
        self.benign_threshold_: float = float("nan")
        self.fit_rows_: int = 0

    def fit(self, X_benign: np.ndarray, y_benign: np.ndarray | None = None) -> "BenignPCAReconstruction":
        if y_benign is not None:
            assert_benign_only_labels(y_benign)
        X_arr = np.asarray(X_benign, dtype=np.float32)
        if len(X_arr) == 0:
            raise ValueError("BenignPCAReconstruction.fit received zero rows.")
        self._scaler = StandardScaler()
        Xs = self._scaler.fit_transform(X_arr).astype(np.float32, copy=False)
        k = min(self.n_components, Xs.shape[1], max(1, Xs.shape[0] - 1))
        self._pca = PCA(n_components=k, svd_solver="randomized", random_state=self.random_state)
        self._pca.fit(Xs)
        self.fit_rows_ = int(len(X_arr))
        train_scores = self._score_scaled(Xs)
        self.benign_threshold_ = float(np.quantile(train_scores, self.benign_quantile))
        del Xs, train_scores
        gc.collect()
        return self

    def _score_scaled(self, Xs: np.ndarray, batch_size: int = 100_000) -> np.ndarray:
        assert self._pca is not None
        n = len(Xs)
        out = np.empty(n, dtype=np.float64)
        # Chunked float64 MSE keeps peak RAM < 80 MB even on 1M+ rows (bit-identical)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            chunk = Xs[start:end]
            proj = self._pca.transform(chunk)
            recon = self._pca.inverse_transform(proj)
            diff = chunk.astype(np.float64) - recon.astype(np.float64)
            mse = np.mean(diff * diff, axis=1)
            out[start:end] = np.log1p(np.maximum(0.0, mse))
        return out

    def score(self, X: np.ndarray, batch_size: int = 100_000) -> np.ndarray:
        if self._scaler is None or self._pca is None:
            raise RuntimeError("BenignPCAReconstruction must be fit before scoring.")
        X_arr = np.asarray(X, dtype=np.float32)
        n = len(X_arr)
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            Xs = self._scaler.transform(X_arr[start:end]).astype(np.float32, copy=False)
            out[start:end] = self._score_scaled(Xs, batch_size=batch_size)
        return out

    def predict_binary(self, scores: np.ndarray) -> np.ndarray:
        return (np.asarray(scores, dtype=np.float64) >= self.benign_threshold_).astype(np.float32)


def assemble_unsup_meta_matrix(
    if_scores: np.ndarray,
    pca_scores: np.ndarray,
    if_bin: np.ndarray,
    pca_bin: np.ndarray,
) -> np.ndarray:
    """Assemble the 5-column unsupervised meta-feature matrix: [scores, binary decisions, vote count]."""
    votes = (np.asarray(if_bin, dtype=np.float32) + np.asarray(pca_bin, dtype=np.float32)).astype(np.float32)
    return np.column_stack(
        [
            np.asarray(if_scores, dtype=np.float32),
            np.asarray(pca_scores, dtype=np.float32),
            np.asarray(if_bin, dtype=np.float32),
            np.asarray(pca_bin, dtype=np.float32),
            votes,
        ]
    ).astype(np.float32, copy=False)
