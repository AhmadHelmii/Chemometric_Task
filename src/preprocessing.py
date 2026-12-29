"""Spectral preprocessing transforms — sklearn-compatible."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SNVTransformer(BaseEstimator, TransformerMixin):
    """Standard Normal Variate (SNV) transform applied row-wise.

    For each spectrum (row), computes:
        x_snv = (x - mean(x)) / std(x)

    where mean and std are computed across the 257 wavenumber values.
    Safe zero-std check: if std(x) == 0, returns x unchanged.
    """

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> SNVTransformer:
        """Fit method — compatible with sklearn pipeline, but SNV is unparameterled.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_wavenumbers)
            Input spectra.
        y : np.ndarray, optional
            Ignored. Present for sklearn compatibility.

        Returns
        -------
        self : SNVTransformer
        """
        return self

    def transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """Apply SNV to each row of X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_wavenumbers)
            Input spectra.
        y : np.ndarray, optional
            Ignored.

        Returns
        -------
        X_snv : np.ndarray of shape (n_samples, n_wavenumbers)
            SNV-transformed spectra.
        """
        X = np.asarray(X, dtype=float)
        means = X.mean(axis=1, keepdims=True)
        stds = X.std(axis=1, keepdims=True)
        # Safe division: if std is 0, leave row unchanged
        X_snv = np.where(stds != 0, (X - means) / stds, X)
        return X_snv
