"""
Multi Cube: for data where many features are about equally important.

It differs from Fast Cube in one thing: the arrows are not added into a single cube but
distributed across several cubes. Like the front, side and top drawings of a building,
each cube is a real, visualizable 3D body, and together they describe the data.

  - Features are still sorted by importance and split into groups of three; each group
    is an arrow, and each component's length is still "importance + floor".
  - Arrows are dealt to the cubes in turn: cube 1 gets arrows 1, 4, 7...; cube 2 gets
    arrows 2, 5, 8... So the first and longest arrow of every cube is a different
    important group.
  - A data point lands at one position in every cube. The distance between two points
    is computed over all cubes together.
  - The model chooses how many cubes to use: it tries several counts and keeps the
    smallest one that works. With one cube it does the same as Fast Cube.

Shared with Fast Cube: linear base, fast learning with an analytic gradient, trust
coefficient, margin chosen by the model, protected feature diversity in ensembles.
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import NearestNeighbors

from ._common import InputMixin, translate_legacy


class CubeSpace:
    """A space made of several cubes: learns the given target (the linear model's residuals)."""

    FLOOR_MAX = 0.3

    def __init__(self, n_cubes=2, curve=1.5, n_samples=300, k=12, max_iter=80, random_state=0):
        self.n_cubes = n_cubes
        self.curve, self.n_samples, self.k, self.max_iter = curve, n_samples, k, max_iter
        self.random_state = random_state

    def _lengths(self, floor):
        return (self.importance_g_ + floor * self.filled_g_).ravel()

    def _place(self, Zs, w, floor):
        """Each feature's component is added to its own cube's axis: (n, 3 * n_cubes)."""
        T = np.tanh(Zs * w / self.curve)
        return (T * self._lengths(floor)) @ self.A_, T

    def fit(self, Zs, y, importance_g, filled_g):
        self.importance_g_, self.filled_g_ = importance_g, filled_g
        G = importance_g.shape[0]
        nw = G * 3
        m = self.n_cubes
        # Assignment table: arrow g goes to cube (g mod m); its i, j, k components go to
        # that cube's axes.
        self.A_ = np.zeros((nw, 3 * m))
        for g in range(G):
            for j in range(3):
                self.A_[g * 3 + j, 3 * (g % m) + j] = 1.0
        filled_f = filled_g.ravel()

        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(y), size=min(self.n_samples, len(y)), replace=False)
        Z, yy = Zs[idx], (y[idx] - y.mean()) / (y.std() + 1e-12)
        n = len(yy)

        def loss_and_grad(p):
            w, floor, tau = p[:nw] * filled_f, p[nw], np.exp(p[nw + 1])
            P, T = self._place(Z, w, floor)
            sq = (P ** 2).sum(1)
            d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * P @ P.T, 0.0)
            np.fill_diagonal(d2, np.inf)
            A = np.exp(-(d2 - d2.min(1, keepdims=True)) / tau)
            S = A.sum(1)
            yhat = (A @ yy) / S
            err = yhat - yy
            L = np.mean(err ** 2) + 1e-3 * np.sum((p[:nw] - 1) ** 2 * filled_f)
            # analytic gradient (same as Fast Cube; only the axis assignment differs)
            g = 2 * err / n
            Gm = (g / S)[:, None] * (yy[None, :] - yhat[:, None]) * (-A / tau)
            np.fill_diagonal(Gm, 0.0)
            M = Gm + Gm.T
            dP = 2 * (M.sum(1)[:, None] * P - M @ P)
            dPf = dP @ self.A_.T
            lf = self._lengths(floor)
            grad_w = (dPf * lf * (1 - T ** 2) * Z / self.curve).sum(0) * filled_f
            grad_w += 2e-3 * (p[:nw] - 1) * filled_f
            grad_floor = (dPf * T * filled_f).sum()
            grad_logtau = -(Gm * np.where(np.isfinite(d2), d2, 0.0)).sum()
            return L, np.r_[grad_w, grad_floor, grad_logtau]

        p0 = np.r_[np.ones(nw), 0.05, np.log(1e-3 * m)]
        bounds = [(-4, 4)] * nw + [(0, self.FLOOR_MAX), (np.log(1e-5), np.log(1.0))]
        s = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": self.max_iter})
        self.w_, self.floor_ = s.x[:nw] * filled_f, float(s.x[nw])

        P, _ = self._place(Zs, self.w_, self.floor_)
        self.P_, self.y_ = P, np.asarray(y, float)
        self.k_ = min(self.k, len(P) - 1)
        self.tree_ = NearestNeighbors().fit(P)
        d, _ = self.tree_.kneighbors(P[:min(2000, len(P))], self.k_ + 1)
        scale = float(np.median(d[:, -1])) + 1e-12
        dk, ik = self._neighbors_without_self()
        best = np.inf
        for ratio in (1e-6, 0.01, 0.03, 0.1, 0.3):           # the model chooses the margin
            self.margin_ = ratio * scale
            err = np.mean((self._average(dk, ik) - self.y_) ** 2)
            if err < best:
                best, chosen = err, self.margin_
        self.margin_ = chosen
        return self

    def _average(self, d, idx):
        w = 1.0 / (d + self.margin_)
        return (w * self.y_[idx]).sum(1) / w.sum(1)

    def _neighbors_without_self(self):
        d, idx = self.tree_.kneighbors(self.P_, self.k_ + 1)
        own = idx == np.arange(len(idx))[:, None]
        own[~own.any(1), -1] = True
        return (d[~own].reshape(len(idx), self.k_), idx[~own].reshape(len(idx), self.k_))

    def predict_without_self(self):
        return self._average(*self._neighbors_without_self())

    def predict(self, Zs):
        P, _ = self._place(Zs, self.w_, self.floor_)
        return self._average(*self.tree_.kneighbors(P, self.k_))

    def cube_positions(self, Zs):
        """For visualization: the 3D points in each cube, as a list."""
        P, _ = self._place(Zs, self.w_, self.floor_)
        return [P[:, 3 * c:3 * c + 3] for c in range(self.n_cubes)]


class MultiCube(InputMixin):
    """Several 3D cubes. Best when many features are about equally important.

    Parameters
    ----------
    cube_options : tuple of int, default (1, 2, 3, 4)
        Cube counts to try; the smallest count within 1% of the best is chosen.
    n_ensemble : int, default 1
        Number of cube spaces in the ensemble; their predictions are averaged.
    curve, n_samples, k, linear_base, max_iter, feature_fraction,
    min_value, max_value, missing_flags, random_state
        Same as in FastCube.

    Fitted attributes
    -----------------
    n_cubes_      : number of cubes the model chose
    trial_errors_ : validation error for each cube count tried
    importance_   : normalized importance of each feature (largest = 1)
    trust_        : how much of the cube correction is used (0 to 1)
    spaces_       : list of fitted CubeSpace objects
    """

    def __init__(self, cube_options=(1, 2, 3, 4), n_ensemble=1, curve=1.5, n_samples=300,
                 k=12, linear_base=True, max_iter=80, feature_fraction=0.7,
                 min_value=None, max_value=None, missing_flags="auto", random_state=0, **legacy):
        if legacy:   # 0.1.0 argument names
            names = ["cube_options", "n_ensemble", "curve", "n_samples", "linear_base",
                     "max_iter", "feature_fraction"]
            new = translate_legacy("MultiCube", legacy, names)
            cube_options = new.get("cube_options", cube_options); n_ensemble = new.get("n_ensemble", n_ensemble)
            curve = new.get("curve", curve); n_samples = new.get("n_samples", n_samples)
            linear_base = new.get("linear_base", linear_base); max_iter = new.get("max_iter", max_iter)
            feature_fraction = new.get("feature_fraction", feature_fraction)
        self.min_value, self.max_value = min_value, max_value
        self.missing_flags = missing_flags
        self.cube_options = tuple(cube_options)
        self.n_ensemble = n_ensemble
        self.curve, self.n_samples, self.k, self.max_iter = curve, n_samples, k, max_iter
        self.linear_base = linear_base
        self.feature_fraction = feature_fraction
        self.random_state = random_state

    def _scale(self, X):
        Z = (X - self.center_) / self.spread_
        return np.hstack([Z, np.zeros((len(Z), 1))])[:, self.order_]

    def _build_spaces(self, m, Zs, resid, importance_g, filled_g):
        rng = np.random.default_rng(self.random_state + m)
        real = np.flatnonzero(filled_g.ravel())
        spaces = []
        for b in range(self.n_ensemble):
            imp_g, fill_g = importance_g, filled_g
            if self.n_ensemble > 1:
                # protected diversity: the first arrow of every cube (first m groups) is kept
                kept = real[:3 * m]
                pool = np.setdiff1d(real, kept)
                n_pick = int(np.clip(round(self.feature_fraction * len(real)) - len(kept), 0, len(pool)))
                picked = np.r_[kept, rng.choice(pool, n_pick, replace=False)].astype(int)
                mask = np.zeros(filled_g.size); mask[picked] = 1.0
                mask = mask.reshape(filled_g.shape)
                imp_g, fill_g = importance_g * mask, filled_g * mask
            space = CubeSpace(m, self.curve, self.n_samples, self.k, self.max_iter,
                              random_state=int(rng.integers(1e9)))
            spaces.append(space.fit(Zs, resid, imp_g, fill_g))
        c = np.mean([s.predict_without_self() for s in spaces], axis=0)
        if self.linear_base:
            cc = float(c @ c)
            trust = float(np.clip((resid @ c) / cc, 0, 1)) if cc > 0 else 0.0
        else:
            trust = 1.0
        err = float(np.mean((resid - trust * c) ** 2))
        return spaces, trust, err

    def fit(self, X, y):
        y = np.asarray(y, float)
        X = self._prepare_fit(X, y)
        self.center_ = np.median(X, 0)
        q75, q25 = np.percentile(X, [75, 25], 0)
        iqr, std = (q75 - q25) / 1.349, X.std(0)
        self.spread_ = np.where(iqr > 1e-9, iqr, np.where(std > 1e-9, std, 1.0))
        Z = (X - self.center_) / self.spread_
        if self.linear_base:
            self.base_ = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Z, y)
            resid = y - self.base_.predict(Z)
        else:
            self.base_, resid = None, y

        rng0 = np.random.default_rng(self.random_state)
        sub = rng0.choice(len(y), size=min(1000, len(y)), replace=False)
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

        # Choose the number of cubes: try each option; keep the fewest within 1% of the best
        trials = {}
        for m in self.cube_options:
            if m > G:
                continue
            trials[m] = self._build_spaces(m, Zs, resid, importance_g, filled_g)
        lowest = min(e for _, _, e in trials.values())
        self.n_cubes_ = min(m for m, (_, _, e) in trials.items() if e <= lowest * 1.01)
        self.spaces_, self.trust_, _ = trials[self.n_cubes_]
        self.trial_errors_ = {m: round(e, 6) for m, (_, _, e) in trials.items()}
        return self

    def predict(self, X):
        X = self._prepare_predict(X)
        Zs = self._scale(X)
        correction = np.mean([s.predict(Zs) for s in self.spaces_], axis=0)
        if self.base_ is None:
            return self._clip(correction)
        return self._clip(self.base_.predict((X - self.center_) / self.spread_) + self.trust_ * correction)

    @property
    def kup_sayisi_(self):   # 0.1.0 name of n_cubes_
        return self.n_cubes_
