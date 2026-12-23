"""
Fast Cube: regression by shaping importance-ordered vectors in one 3D cube.

How it works:
  1. Linear base: a ridge regression first learns the overall trend. The cube then
     learns only what the linear model misses (its residuals).
  2. Importance: the effect of each feature on the residual is measured with mutual
     information and normalized so the largest is 1.
  3. Arrows: features are sorted by importance and split into groups of three. Each
     group is an arrow; its three features are the arrow's i, j and k components.
     The length of each component is "importance + floor".
  4. S-curve: every value passes through tanh, so typical values take up most of the
     space and extreme values are pushed toward the edge without leaving the cube.
  5. Tip to tail: starting from the center, the arrows are added tip to tail. The tip
     of the last arrow is the data point's position in the cube.
  6. Prediction: the residuals of the nearest training points are averaged, weighted
     by 1 / (distance + margin).

What is learned:
  - Feature weights, the floor and the neighborhood width are learned with an analytic
    gradient (L-BFGS-B) on a random sample of rows (n_samples).
  - The margin is chosen by the model: if duplicate rows are reliable it leans on them,
    if they are noisy it averages over neighbors.
  - Trust coefficient: how much of the cube's correction to use (0 to 1). If the cube
    only captures noise, the correction is scaled down.
  - Optional ensemble (n_cubes > 1): several cubes trained on different samples are
    averaged. Each cube always keeps the three most important features (the first
    arrow) and uses a random subset of the rest.
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import NearestNeighbors

from ._common import InputMixin, translate_legacy


class SingleCube:
    """One cube: learns the given target (here, the residuals of the linear model)."""

    FLOOR_MAX = 0.3

    def __init__(self, curve=1.5, n_samples=300, k=12, max_iter=80, random_state=0):
        self.curve, self.n_samples, self.k, self.random_state = curve, n_samples, k, random_state
        self.max_iter = max_iter

    def _lengths(self, floor):
        return self.importance_g_ + floor * self.filled_g_

    def _place(self, Zs, w, floor):
        """Zs: importance-ordered inputs (n, G*3). Returns points (n, 3) and tanh values."""
        T = np.tanh(Zs * w / self.curve)
        P = (T.reshape(len(Zs), -1, 3) * self._lengths(floor)).sum(1)
        return P, T

    def fit(self, Zs, y, importance_g, filled_g):
        self.importance_g_, self.filled_g_ = importance_g, filled_g
        G = importance_g.shape[0]
        nw = G * 3
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(y), size=min(self.n_samples, len(y)), replace=False)
        Z, yy = Zs[idx], (y[idx] - y.mean()) / (y.std() + 1e-12)
        n = len(yy)
        axis = np.tile(np.arange(3), G)                 # axis (i, j, k) of each feature
        lengths_f = lambda floor: self._lengths(floor).ravel()
        filled_f = filled_g.ravel()

        def loss_and_grad(p):
            w, floor, logtau = p[:nw] * filled_f, p[nw], p[nw + 1]
            tau = np.exp(logtau)
            P, T = self._place(Z, w, floor)
            sq = (P ** 2).sum(1)
            d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * P @ P.T, 0.0)
            np.fill_diagonal(d2, np.inf)
            A = np.exp(-(d2 - d2.min(1, keepdims=True)) / tau)
            S = A.sum(1)
            yhat = (A @ yy) / S
            err = yhat - yy
            reg = 1e-3 * np.sum((p[:nw] - 1) ** 2 * filled_f)
            L = np.mean(err ** 2) + reg

            # --- analytic gradient: how the loss changes with each parameter ---
            g = 2 * err / n
            Gm = (g / S)[:, None] * (yy[None, :] - yhat[:, None]) * (-A / tau)  # dL/d(d2)
            np.fill_diagonal(Gm, 0.0)
            M = Gm + Gm.T
            dP = 2 * (M.sum(1)[:, None] * P - M @ P)                          # dL/dP
            dPf = dP[:, axis]                                                  # per feature axis
            lf = lengths_f(floor)
            grad_w = (dPf * lf * (1 - T ** 2) * Z / self.curve).sum(0) * filled_f
            grad_w += 2e-3 * (p[:nw] - 1) * filled_f
            grad_floor = (dPf * T * filled_f).sum()
            d2f = np.where(np.isfinite(d2), d2, 0.0)
            grad_logtau = -(Gm * d2f).sum()
            return L, np.r_[grad_w, grad_floor, grad_logtau]

        p0 = np.r_[np.ones(nw), 0.05, np.log(1e-3)]
        bounds = [(-4, 4)] * nw + [(0, self.FLOOR_MAX), (np.log(1e-5), np.log(1e-1))]
        s = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": self.max_iter})
        self.w_, self.floor_ = s.x[:nw] * filled_f, float(s.x[nw])
        P, _ = self._place(Zs, self.w_, self.floor_)
        self.P_, self.y_ = P, np.asarray(y, float)
        self.k_ = min(self.k, len(P) - 1)
        self.tree_ = NearestNeighbors().fit(P)
        # Neighbor weight: 1 / (distance + margin). Without a margin, an exact duplicate
        # (distance zero) gets infinite weight and the model copies a single neighbor
        # instead of averaging.
        d, _ = self.tree_.kneighbors(P[:min(2000, len(P))], self.k_ + 1)
        scale = float(np.median(d[:, -1])) + 1e-12
        # The model chooses the margin. If duplicates are truly the same sample (two
        # records of the same wine), a small margin is best: trust the duplicate. If
        # duplicates are noisy, a large margin is best: average the neighbors. Each
        # candidate is scored by predicting every point without itself.
        dk, ik = self._neighbors_without_self()
        best = np.inf
        for ratio in (1e-6, 0.01, 0.03, 0.1, 0.3):
            self.margin_ = ratio * scale
            err = np.mean((self._average(dk, ik) - self.y_) ** 2)
            if err < best:
                best, chosen = err, self.margin_
        self.margin_ = chosen
        self.body_size_ = 2 * self._lengths(self.floor_).sum(0)
        return self

    def _average(self, d, idx):
        w = 1.0 / (d + self.margin_)
        return (w * self.y_[idx]).sum(1) / w.sum(1)

    def predict(self, Zs):
        P, _ = self._place(Zs, self.w_, self.floor_)
        d, idx = self.tree_.kneighbors(P, self.k_)
        return self._average(d, idx)

    def _neighbors_without_self(self):
        d, idx = self.tree_.kneighbors(self.P_, self.k_ + 1)
        own = idx == np.arange(len(idx))[:, None]
        missing = ~own.any(1)
        own[missing, -1] = True                    # if self is not listed, drop the farthest
        return (d[~own].reshape(len(idx), self.k_), idx[~own].reshape(len(idx), self.k_))

    def predict_without_self(self):
        """Predict each training point without counting itself as a neighbor.
        Used during training to measure how well the cube works on unseen points."""
        return self._average(*self._neighbors_without_self())


class FastCube(InputMixin):
    """One 3D cube. Best when a few features dominate and relationships are smooth.

    Parameters
    ----------
    n_cubes : int, default 1
        Number of cubes in the ensemble; their predictions are averaged.
    curve : float, default 1.5
        Softness of the tanh S-curve. Larger values squeeze extreme values less.
    n_samples : int, default 300
        Number of rows used to learn the feature weights.
    k : int, default 12
        Number of nearest neighbors used for prediction.
    linear_base : bool, default True
        Fit a ridge regression first; the cube learns only its residuals.
    max_iter : int, default 80
        Maximum optimizer iterations.
    diversity : tuple of str, default ("protected_features",)
        What differs between cubes when n_cubes > 1:
          "k"                  each cube uses a different number of neighbors (6 to 24)
          "curve"              each cube uses a different S-curve (1.0 to 3.0)
          "features"           each cube uses a random subset of features
          "protected_features" the first arrow (three most important features) is
                               always kept; the rest are a random subset
        With n_cubes = 1 no diversity is applied. Pass () for identical cubes.
    feature_fraction : float, default 0.7
        Share of features each cube sees when feature diversity is used.
    min_value, max_value : float or None, default None
        Limits for the predictions, e.g. min_value=0 for counts that cannot be negative.
    random_state : int, default 0

    missing_flags : "auto", True or False, default "auto"
        Missing values (NaN) are filled with the training median. A 0/1 column marking
        them is added: "auto" only when being missing is related to the target,
        True for every column with missing values, False never.

    Fitted attributes
    -----------------
    importance_ : normalized importance of each feature (largest = 1)
    order_      : feature indices in arrow order (-1 = empty slot)
    trust_      : how much of the cube correction is used (0 to 1)
    cubes_      : list of fitted SingleCube objects
    """

    def __init__(self, n_cubes=1, curve=1.5, n_samples=300, k=12, linear_base=True,
                 max_iter=80, diversity=("protected_features",), feature_fraction=0.7,
                 min_value=None, max_value=None, missing_flags="auto", random_state=0, **legacy):
        if legacy:   # 0.1.0 argument names
            names = ["n_cubes", "curve", "n_samples", "k", "linear_base", "max_iter",
                     "diversity", "feature_fraction"]
            new = translate_legacy("FastCube", legacy, names)
            n_cubes = new.get("n_cubes", n_cubes); curve = new.get("curve", curve)
            n_samples = new.get("n_samples", n_samples); linear_base = new.get("linear_base", linear_base)
            max_iter = new.get("max_iter", max_iter); diversity = new.get("diversity", diversity)
            feature_fraction = new.get("feature_fraction", feature_fraction)
        self.min_value, self.max_value = min_value, max_value
        self.missing_flags = missing_flags
        self.diversity = tuple(diversity)
        self.feature_fraction = feature_fraction
        self.n_cubes = n_cubes
        self.max_iter = max_iter
        self.curve, self.n_samples, self.k = curve, n_samples, k
        self.linear_base = linear_base
        self.random_state = random_state

    def _scale(self, X):
        Z = (X - self.center_) / self.spread_
        Zp = np.hstack([Z, np.zeros((len(Z), 1))])
        return Zp[:, self.order_]

    def fit(self, X, y):
        y = np.asarray(y, float)
        X = self._prepare_fit(X, y)
        # Robust scaling: median and interquartile range are not thrown off by outliers
        self.center_ = np.median(X, 0)
        q75, q25 = np.percentile(X, [75, 25], 0)
        iqr, std = (q75 - q25) / 1.349, X.std(0)
        self.spread_ = np.where(iqr > 1e-9, iqr, np.where(std > 1e-9, std, 1.0))
        Z = (X - self.center_) / self.spread_

        # Linear base: the overall trend
        if self.linear_base:
            self.base_ = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Z, y)
            resid = y - self.base_.predict(Z)
        else:
            self.base_, resid = None, y

        # Importance is measured against what the cube will learn (the residuals)
        rng0 = np.random.default_rng(self.random_state)
        sub = rng0.choice(len(y), size=min(1000, len(y)), replace=False)  # subsample for speed
        imp = mutual_info_regression(Z[sub], resid[sub], random_state=self.random_state)
        self.importance_ = imp / (imp.max() + 1e-12)
        order = list(np.argsort(-self.importance_))
        while len(order) % 3:
            order.append(-1)
        self.order_ = np.array(order)
        G = len(order) // 3
        importance_g = np.array([self.importance_[i] if i >= 0 else 0.0 for i in order]).reshape(G, 3)
        filled_g = (self.order_ >= 0).reshape(G, 3).astype(float)

        Zs = self._scale(X)
        rng = np.random.default_rng(self.random_state)
        self.cubes_ = []
        real = np.flatnonzero(filled_g.ravel())             # slots holding a real feature
        div = self.diversity if self.n_cubes > 1 else ()
        for b in range(self.n_cubes):
            k = int(rng.choice([6, 8, 12, 16, 24])) if "k" in div else self.k
            curve = float(np.exp(rng.uniform(np.log(1.0), np.log(3.0)))) \
                if "curve" in div else self.curve
            imp_g, fill_g = importance_g, filled_g
            if "features" in div or "protected_features" in div:
                kept = real[:3] if "protected_features" in div else real[:0]
                pool = np.setdiff1d(real, kept)
                n_pick = max(3, int(round(self.feature_fraction * len(real)))) - len(kept)
                n_pick = int(np.clip(n_pick, 0, len(pool)))
                picked = np.r_[kept, rng.choice(pool, size=n_pick, replace=False)].astype(int)
                mask = np.zeros(filled_g.size)
                mask[picked] = 1.0
                mask = mask.reshape(filled_g.shape)
                imp_g, fill_g = importance_g * mask, filled_g * mask
            cube = SingleCube(curve, self.n_samples, k, self.max_iter,
                              random_state=int(rng.integers(1e9)))
            self.cubes_.append(cube.fit(Zs, resid, imp_g, fill_g))

        # Trust coefficient: how much should the cube correction be trusted? (0 to 1)
        # Each training point is predicted from its neighbors without itself, and we check
        # how much of the linear model's error these predictions explain. If the cube only
        # captures noise, the coefficient drops to 0 and the model falls back to the line.
        self.trust_ = 1.0
        if self.base_ is not None:
            c = np.mean([cube.predict_without_self() for cube in self.cubes_], axis=0)
            cc = float(c @ c)
            self.trust_ = float(np.clip((resid @ c) / cc, 0.0, 1.0)) if cc > 0 else 0.0
        return self

    def predict(self, X):
        X = self._prepare_predict(X)
        Zs = self._scale(X)
        correction = np.mean([cube.predict(Zs) for cube in self.cubes_], axis=0)
        if self.base_ is None:
            return self._clip(correction)
        return self._clip(self.base_.predict((X - self.center_) / self.spread_) + self.trust_ * correction)
