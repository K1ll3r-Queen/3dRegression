"""Shared helpers: legacy (0.1.0) argument names, missing values and prediction limits."""
import warnings

import numpy as np
from scipy import stats

# 0.1.0 used Turkish argument names. They are still accepted, with a warning.
LEGACY_ARGS = {
    "kup_sayisi": "n_cubes",
    "topluluk": "n_ensemble",
    "kup_adaylari": "cube_options",
    "egri": "curve",
    "ornek": "n_samples",
    "dogrusal_temel": "linear_base",
    "maxiter": "max_iter",
    "cesitlilik": "diversity",
    "ozellik_orani": "feature_fraction",
}
LEGACY_DIVERSITY = {"egri": "curve", "ozellik": "features", "ozellik_korumali": "protected_features"}


def translate_legacy(cls_name, legacy, allowed):
    """Map 0.1.0 argument names to the current ones. Unknown names raise TypeError."""
    out = {}
    for old, value in legacy.items():
        new = LEGACY_ARGS.get(old)
        if new is None or new not in allowed:
            raise TypeError(f"{cls_name}() got an unexpected keyword argument '{old}'")
        warnings.warn(f"'{old}' is the old name of '{new}' and will be removed in a future "
                      f"version; use {new}= instead.", FutureWarning, stacklevel=3)
        if new == "diversity":
            value = tuple(LEGACY_DIVERSITY.get(v, v) for v in value)
        out[new] = value
    return out


class InputMixin:
    """Missing-value handling and prediction limits, shared by FastCube and MultiCube.

    Missing values (NaN): each column is filled with its training median. A 0/1 column
    marking the missing values can also be added, so that a player with a missing
    measurement is not mistaken for a player with an average one. With
    missing_flags="auto" a marker column is kept only when being missing is related to
    the target (p < 0.05); random gaps get no marker, because it would only add noise.
    Data without missing values is left exactly as it is.
    """

    def _prepare_fit(self, X, y):
        X = np.array(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        missing = np.isnan(X)
        has_missing = np.flatnonzero(missing.any(0))
        if len(has_missing) == 0:
            self.fill_values_ = None
            self.missing_columns_ = has_missing
            self.train_medians_ = np.median(X, axis=0)
            return X
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-missing columns
            med = np.nanmedian(X, axis=0)
        self.fill_values_ = np.where(np.isnan(med), 0.0, med)   # an all-missing column becomes 0
        if self.missing_flags == "auto":
            keep = []
            for j in has_missing:
                flag = missing[:, j]
                if 0 < flag.sum() < len(flag) and stats.pearsonr(flag.astype(float), y)[1] < 0.05:
                    keep.append(j)
            self.missing_columns_ = np.array(keep, dtype=int)
        elif self.missing_flags:
            self.missing_columns_ = has_missing
        else:
            self.missing_columns_ = np.array([], dtype=int)
        return self._fill(X, missing)

    def _prepare_predict(self, X):
        X = np.array(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[-1]} features, but the model was fitted with "
                             f"{self.n_features_in_}.")
        missing = np.isnan(X)
        if self.fill_values_ is None:
            if missing.any():
                # No missing values in training: fill with training medians, no extra columns
                X[missing] = np.take(self.train_medians_, np.nonzero(missing)[1])
            return X
        return self._fill(X, missing)

    def _fill(self, X, missing):
        X = np.where(missing, self.fill_values_, X)
        flags = missing[:, self.missing_columns_].astype(float)
        return np.hstack([X, flags])

    def _clip(self, y):
        if self.min_value is not None or self.max_value is not None:
            y = np.clip(y, self.min_value, self.max_value)
        return y

    # 0.1.0 names of fitted attributes
    @property
    def etki_(self):
        return self.importance_

    @property
    def guven_(self):
        return self.trust_
