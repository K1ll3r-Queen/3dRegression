# 3D: Regression by Shaping Vectors in 3D Space

An original regression approach for tabular data. Features are sorted by importance and turned into vectors in 3D space. Placed **tip to tail**, these vectors carry each data point to a position inside a 3D body. Predictions are made by looking at the point's nearest neighbors in that space.

The project contains two models:

| Model | When to use it |
|---|---|
| **Fast Cube** (`FastCube`) | Data where a few features dominate and relationships are smooth and gradual. A single 3D cube, so it can be fully visualized. |
| **Multi Cube** (`MultiCube`) | Data where many features are roughly equally important. Arrows are distributed across several 3D cubes, and each cube can still be visualized. |

---

## The idea

Think of a robot arm: shoulder, elbow, wrist and fingertip. Where the fingertip ends up depends on how each joint is set. In this model, every data point is carried to a position by a similar "arm":

1. **Importance:** The effect of each feature on the target is measured.
2. **Groups of three:** Features are sorted by importance and split into groups of three. Each group becomes an arrow, and its three features are the arrow's i, j and k components.
3. **Arrow lengths:** The length of each component is `importance + floor`. The most important features form the longest arrows. The floor keeps features with low measured importance from disappearing completely, and the model learns its value.
4. **S-curve:** Every value passes through `tanh`. Typical values take up most of the space, while extreme values are pushed toward the edge of the body without ever leaving it.
5. **Tip to tail:** Starting from the center, the arrows are added tip to tail. The tip of the last arrow is the data point's position in the body.
6. **Prediction:** For a new point, the targets of its nearest training points are averaged, weighted by distance.

## How it works

- **Linear base + cube correction:** A Ridge regression first learns the overall trend. The cube learns only what the linear model misses (the residual).
- **Learning:** The weight of each feature, the floor and the neighborhood width are learned. The loss is the error of predicting each point from its neighbors, excluding itself (a soft, leave-one-out nearest-neighbor regression):

  ```
  LOSS = (1/n) · Σ (ŷ_a − r_a)²  +  0.001 · Σ (w_i − 1)²
  ŷ_a  = Σ_b exp(−‖P_a − P_b‖² / τ) · r_b  /  Σ_b exp(−‖P_a − P_b‖² / τ)
  ```

  Optimization uses L-BFGS-B with an analytic gradient.
- **Trust coefficient:** During training, the model measures how much of the cube's correction to use (0–1). If the cube only captures noise on a dataset, the correction is scaled down.
- **Margin for duplicate rows:** Neighbor weights are `1 / (distance + margin)`, and the model chooses the margin. If duplicate rows are reliable, it leans on them; if they are noisy, it averages over neighbors.
- **Cube ensemble (optional):** Several cubes are trained on different samples and their predictions are averaged. Each cube always uses the most important features and a random subset of the rest.
- **Number of cubes in Multi Cube:** The model tries 1, 2, 3 and 4 cubes and picks the smallest number that works.

## Installation

From PyPI:

```bash
pip install kup3d
```

Or the latest version directly from GitHub:

```bash
pip install git+https://github.com/YOUR_USERNAME/3dRegression.git
```

Dependencies (numpy, scipy, scikit-learn) are installed automatically.

## Usage

Same interface as scikit-learn: train with `fit`, predict with `predict`.

```python
from kup3d import FastCube, MultiCube

model = FastCube()                      # or: MultiCube()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

The data must be numeric: encode text columns first (for example with one-hot encoding). Missing values (`NaN`) are allowed; see [Missing values](#missing-values).

### Parameters

| Parameter | Model | Default | Meaning |
|---|---|---|---|
| `n_cubes` | Fast Cube | 1 | Number of cubes in the ensemble (3–5 is usually enough) |
| `n_ensemble` | Multi Cube | 1 | Number of cube spaces in the ensemble |
| `cube_options` | Multi Cube | (1, 2, 3, 4) | Cube counts the model tries |
| `k` | both | 12 | Number of neighbors used for prediction |
| `curve` | both | 1.5 | Softness of the S-curve |
| `n_samples` | both | 300 | Number of rows used to learn the weights |
| `linear_base` | both | True | Learn the overall trend with a linear model first |
| `feature_fraction` | both | 0.7 | Share of features each ensemble member sees |
| `min_value`, `max_value` | both | None | Limits for the predictions, e.g. `min_value=0` for counts |
| `missing_flags` | both | "auto" | Add 0/1 columns marking missing values: `"auto"`, `True` or `False` |

After fitting, you can inspect the model:

```python
model.importance_   # normalized importance of each feature (largest = 1)
model.trust_        # how much of the cube correction is used (0 to 1)
model.n_cubes_      # Multi Cube only: the number of cubes it chose
```

### Missing values

Missing values are filled with the training median. Filling alone can mislead a nearest-neighbor model: every player who skipped a test would land at the same "average" position. So the model can also add a 0/1 column that marks which values were missing. With `missing_flags="auto"` (the default), a marker column is kept only when being missing is related to the target (p < 0.05). For example, players who skip a Combine drill may be weaker on average; random gaps get no marker, because it would only add noise.

### Upgrading from 0.1.0

Version 0.1.0 used Turkish argument names (`kup_sayisi`, `topluluk`, `egri`, ...) and class names (`HizliKupModeli`, `CokKupModeli`). They still work in 0.2.0 and give exactly the same results, but they show a warning and will be removed in a future version. See [CHANGELOG.md](CHANGELOG.md) for the full list.

## Results

The models were tested on **35 real datasets** from **OpenML-CTR23**, a benchmark suite researchers use to evaluate regression methods. All models were tuned with the same budget (random search), and hyperparameters were selected on a validation split taken from the training data.

| Model | Average rank (1 = best) | Datasets won |
|---|---|---|
| XGBoost | 2.20 | 17 |
| Random Forest | 2.94 | 5 |
| **Multi Cube** | **3.04** | **8** |
| LightGBM | 3.37 | 2 |
| **Fast Cube** | **4.07** | **1** |
| Linear (Ridge) | 5.37 | 1 |

Datasets where Multi Cube came first include **kin8nm** (robot arm kinematics, R² 0.816 vs. 0.771 for the best competitor), **sarcos** (robot arm dynamics), **space_ga** (US county election data), **pumadyn32nh** and **naval_propulsion_plant** (ship engine).

**Test conditions:** The short test mode was used: 2 folds per dataset, 5 tuning trials per model and at most 5,000 training rows. The folds are not the official OpenML splits; they were created with a fixed seed (`random_state=0`), and all models were compared on the same folds. See `benchmark.py` to reproduce the test.

### Strengths and weaknesses

**Where it does well**
- Smooth, gradual relationships (physics, engineering and robotics data)
- Relationships that are mostly linear with a curve on top, driven by a few dominant features (price data)
- On noisy data, the trust coefficient keeps it from falling below the linear model
- Interpretable: you can see which arrow each feature belongs to and where each data point lands in the body

**Where it struggles**
- Sharp threshold rules ("above this value, behave completely differently"): tree-based models do better
- Training time: noticeably slower than XGBoost and LightGBM
- Regression only; no classification
- Struggles to predict values outside the range seen during training

## Running the benchmark yourself

```bash
pip install kup3d openml xgboost lightgbm pandas matplotlib
python benchmark.py --quick      # short test (about 1 hour)
python benchmark.py              # full test (several hours)
```

If the program is interrupted, run the same command again and it resumes where it stopped. To rerun a single model:

```bash
python benchmark.py --quick --rerun "Fast Cube"
```

## Files

| File | Contents |
|---|---|
| `src/kup3d/fast_cube.py` | Fast Cube model (one cube, 3D) |
| `src/kup3d/multi_cube.py` | Multi Cube model (several 3D cubes) |
| `src/kup3d/_common.py` | Missing values, prediction limits, 0.1.0 argument names |
| `benchmark.py` | Benchmark on OpenML-CTR23 |
| `pyproject.toml` | Package settings for `pip install` |
| `CHANGELOG.md` | What changed in each version |

## Roadmap

- [ ] Suitability check: tell, before training, whether a dataset fits the model's strengths
- [ ] Bring Multi Cube's wider neighborhood bound to Fast Cube
- [ ] Faster training
- [ ] 3D visualization of the cubes

## License

MIT. See [LICENSE](LICENSE).

## Author

<!-- Your name and contact details -->
