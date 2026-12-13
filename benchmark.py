"""
Benchmark: Fast Cube and Multi Cube against strong models on OpenML-CTR23.

OpenML-CTR23 is a curated suite of 35 real regression datasets that researchers use
to evaluate regression methods (health, prices, physics, energy, sports ...).

Fair comparison rules:
  - Every model is tuned, and every model gets the SAME tuning budget
    (the same number of random hyperparameter trials).
  - Hyperparameters are chosen on a validation split taken from the training data.
    No model sees the test data before its hyperparameters are fixed.
  - Every dataset uses fixed-seed folds, so all models are compared on the same folds.
  - All models see the same preprocessed data.

Install (once):
    pip install kup3d openml xgboost lightgbm scikit-learn pandas scipy matplotlib

Run:
    python benchmark.py               # full test (can take several hours)
    python benchmark.py --quick       # short test (about an hour)
    python benchmark.py --smoke       # offline check with small local datasets

If the run is interrupted, run the same command again: finished work is skipped and
the run resumes where it stopped. Results are written to a CSV file.

Rerun only one model (other models' results are kept):
    python benchmark.py --quick --rerun "Fast Cube"
Only selected datasets:
    python benchmark.py --quick --rerun "Fast Cube" --datasets solar_flare,naval_propulsion_plant
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import KFold, ParameterSampler, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from kup3d import FastCube, MultiCube

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ settings
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--quick", action="store_true", help="short test")
parser.add_argument("--smoke", action="store_true", help="offline check with small local datasets")
parser.add_argument("--output", default=None, help="name of the results file")
parser.add_argument("--rerun", default=None,
                    help='delete this model\'s previous results and run it again, e.g. --rerun "Fast Cube"')
parser.add_argument("--datasets", default=None,
                    help="only these datasets (comma separated), e.g. --datasets solar_flare,naval_propulsion_plant")
args = parser.parse_args()

if args.quick or args.smoke:
    N_FOLDS, N_TRIALS, MAX_TRAIN_ROWS = 2, 5, 5000
else:
    N_FOLDS, N_TRIALS, MAX_TRAIN_ROWS = 3, 12, 20000
RESULTS = args.output or ("benchmark_smoke.csv" if args.smoke else
                          "benchmark_quick.csv" if args.quick else "benchmark_results.csv")
SEED = 0


# ------------------------------------------------------------------ models and search spaces
def model_list():
    m = {}
    m["Fast Cube"] = (lambda **a: FastCube(random_state=SEED, **a), {
        "n_cubes": [1, 3, 5],
        "k": [6, 8, 12, 16, 24],
        "curve": [1.0, 1.5, 2.0, 3.0],
        "n_samples": [300, 500],
    })
    m["Multi Cube"] = (lambda **a: MultiCube(random_state=SEED, **a), {
        "n_ensemble": [1, 3],
        "k": [6, 8, 12, 16, 24],
        "curve": [1.0, 1.5, 2.0, 3.0],
        "n_samples": [300, 500],
    })
    try:
        from xgboost import XGBRegressor
        m["XGBoost"] = (lambda **a: XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist",
                                                 verbosity=0, **a), {
            "n_estimators": [200, 500, 1000],
            "learning_rate": loguniform(0.01, 0.3),
            "max_depth": randint(3, 11),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5),
            "min_child_weight": loguniform(1, 20),
            "reg_lambda": loguniform(1e-3, 10),
        })
    except ImportError:
        print("WARNING: xgboost is not installed, skipping XGBoost (pip install xgboost)")
    try:
        from lightgbm import LGBMRegressor
        m["LightGBM"] = (lambda **a: LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1,
                                                   subsample_freq=1, **a), {
            "n_estimators": [200, 500, 1000],
            "learning_rate": loguniform(0.01, 0.3),
            "num_leaves": randint(8, 256),
            "min_child_samples": randint(5, 100),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5),
            "reg_lambda": loguniform(1e-3, 10),
        })
    except ImportError:
        print("WARNING: lightgbm is not installed, skipping LightGBM (pip install lightgbm)")
    m["Random Forest"] = (lambda **a: RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                                            random_state=SEED, **a), {
        "max_features": [0.3, 0.5, 0.7, 1.0],
        "min_samples_leaf": [1, 2, 5, 10],
    })
    # Ridge tunes itself internally (RidgeCV)
    m["Linear (Ridge)"] = (lambda **a: RidgeCV(alphas=np.logspace(-3, 3, 13)), {})
    return m


# ------------------------------------------------------------------ datasets
def datasets():
    """Yields (name, X, y, [(train_idx, test_idx), ...])."""
    if args.smoke:
        from sklearn.datasets import load_diabetes, make_friedman1
        rng = np.random.default_rng(0)
        Xs = pd.DataFrame(rng.normal(size=(1500, 6)), columns=[f"x{i}" for i in range(6)])
        ys = 2 * Xs.x0 + np.sin(3 * Xs.x1) + Xs.x2 * Xs.x3 + rng.normal(0, 0.3, 1500)
        Xs["category"] = rng.choice(["A", "B", "C", None], 1500)      # text column with gaps
        Xs.loc[rng.random(1500) < 0.05, "x4"] = np.nan                 # missing values
        d = load_diabetes(as_frame=True)
        Xf, yf = make_friedman1(n_samples=2000, noise=1.0, random_state=0)
        for name, X, y in [("synthetic (mixed types)", Xs, ys.values),
                           ("diabetes", d.data, d.target.values),
                           ("friedman1", pd.DataFrame(Xf), yf)]:
            folds = list(KFold(N_FOLDS, shuffle=True, random_state=0).split(X))
            yield name, X, np.asarray(y, float), folds
        return

    import shutil
    import openml
    # Clear a corrupted task cache left by earlier runs (on Windows, split files can be
    # downloaded broken and then cannot be deleted). The dataset cache is kept.
    root = openml.config.get_cache_directory()
    for path in [os.path.join(root, "tasks"), os.path.join(root, "org", "openml", "www", "tasks"),
                 os.path.expanduser(os.path.join("~", ".openml", "org", "openml", "www", "tasks"))]:
        shutil.rmtree(path, ignore_errors=True)
    suite = openml.study.get_suite(353)
    print(f"Benchmark suite: {suite.name} ({len(suite.tasks)} datasets)\n")
    for task_id in suite.tasks:
        try:
            # We do not download OpenML's split files; we build our own fixed-seed folds.
            try:
                task = openml.tasks.get_task(task_id, download_splits=False, download_data=False,
                                             download_qualities=False,
                                             download_features_meta_data=False)
            except TypeError:                       # older openml versions
                task = openml.tasks.get_task(task_id, download_splits=False)
            try:
                ds = openml.datasets.get_dataset(task.dataset_id, download_data=True,
                                                 download_qualities=False,
                                                 download_features_meta_data=False)
            except TypeError:
                ds = openml.datasets.get_dataset(task.dataset_id)
            X, y, _, _ = ds.get_data(target=task.target_name, dataset_format="dataframe")
            folds = list(KFold(N_FOLDS, shuffle=True, random_state=0).split(X))
            yield ds.name, X, np.asarray(y, float), folds
        except Exception as e:
            print(f"  could not download task {task_id}: {e}")


def preprocessor(X):
    """Median imputation for numeric columns; one-hot encoding for text/category columns.
    All models see the same preprocessed data."""
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                          max_categories=30, sparse_output=False)), categorical),
    ], sparse_threshold=0)


def tune_and_fit(build, space, X, y, rng):
    """Hold out 20% of the training data for tuning; refit the best setting on all of it."""
    if not space:
        return build().fit(X, y), {}
    Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.2, random_state=int(rng.integers(1e9)))
    best, best_params = np.inf, None
    for params in ParameterSampler(space, n_iter=N_TRIALS, random_state=int(rng.integers(1e9))):
        try:
            err = mean_squared_error(yv, build(**params).fit(Xa, ya).predict(Xv))
        except Exception:
            continue
        if err < best:
            best, best_params = err, params
    return build(**best_params).fit(X, y), best_params


# ------------------------------------------------------------------ main loop
def main():
    models = model_list()
    done = set()
    if args.rerun and os.path.exists(RESULTS):
        old = pd.read_csv(RESULTS)
        old[old.model != args.rerun].to_csv(RESULTS, index=False)
        print(f"Previous results of '{args.rerun}' deleted; it will run again.")
    selected = set(args.datasets.split(",")) if args.datasets else None
    if os.path.exists(RESULTS):
        old = pd.read_csv(RESULTS)
        done = set(zip(old.dataset, old.fold, old.model))
        print(f"Found {len(done)} finished runs, resuming.\n")
    start = time.time()

    for name, X, y, folds in datasets():
        if selected and name not in selected:
            continue
        print(f"■ {name}: {len(X)} rows, {X.shape[1]} columns")
        for fold, (tr, te) in enumerate(folds):
            todo = [m for m in models if (name, fold, m) not in done]
            if not todo:
                continue
            rng = np.random.default_rng(SEED + fold)
            if len(tr) > MAX_TRAIN_ROWS:                  # limit run time on large datasets
                tr = rng.choice(tr, MAX_TRAIN_ROWS, replace=False)
            prep = preprocessor(X)
            Xtr = prep.fit_transform(X.iloc[tr]).astype(float)
            Xte = prep.transform(X.iloc[te]).astype(float)
            ytr, yte = y[tr], y[te]
            rows = []
            for model_name in todo:
                build, space = models[model_name]
                t = time.perf_counter()
                try:
                    model, params = tune_and_fit(build, space, Xtr, ytr, np.random.default_rng(SEED + fold))
                    fit_s = time.perf_counter() - t
                    t2 = time.perf_counter(); pred = model.predict(Xte); pred_s = time.perf_counter() - t2
                    r2, rmse = r2_score(yte, pred), mean_squared_error(yte, pred) ** 0.5
                except Exception as e:
                    print(f"    {model_name} failed: {e}")
                    fit_s, pred_s, r2, rmse, params = np.nan, np.nan, np.nan, np.nan, {}
                rows.append(dict(dataset=name, fold=fold, model=model_name, r2=r2, rmse=rmse,
                                 fit_seconds=fit_s, predict_seconds=pred_s, n_features=Xtr.shape[1],
                                 train_rows=len(tr), params=str(params)))
                print(f"    fold {fold + 1}  {model_name:18s} R²={r2:7.4f}  ({fit_s:6.1f} s)")
            pd.DataFrame(rows).to_csv(RESULTS, mode="a", header=not os.path.exists(RESULTS), index=False)
        print(f"  elapsed: {(time.time() - start) / 60:.1f} min\n")
    summary()


# ------------------------------------------------------------------ summary
def summary():
    df = pd.read_csv(RESULTS)
    df = df.dropna(subset=["rmse"])
    # Mean error of each model on each dataset (averaged over folds)
    avg = df.groupby(["dataset", "model"]).agg(rmse=("rmse", "mean"), r2=("r2", "mean"),
                                              seconds=("fit_seconds", "mean")).reset_index()
    full = avg.pivot(index="dataset", columns="model", values="rmse").dropna()
    rank = full.rank(axis=1)                              # 1 = best on that dataset
    r2 = avg.pivot(index="dataset", columns="model", values="r2").loc[full.index]

    print("=" * 70)
    print(f"RESULTS: {len(full)} datasets\n")
    table = pd.DataFrame({
        "average rank (1 = best)": rank.mean(),
        "datasets won": (rank == 1).sum(),
        "median R²": r2.median(),
        "mean fit time (s)": avg.groupby("model").seconds.mean(),
    }).sort_values("average rank (1 = best)").round(3)
    print(table.to_string())

    for cube in [c for c in ("Fast Cube", "Multi Cube") if c in full.columns]:
        print(f"\nOn how many datasets did {cube} have a lower error than each competitor?")
        for m in full.columns:
            if m != cube:
                print(f"  {m:18s}: {(full[cube] < full[m]).sum()} / {len(full)}")

    print("\nR² per dataset (best in each row marked *):")
    shown = r2.round(3).astype(str)
    for d in r2.index:
        best = full.loc[d].idxmin()
        shown.loc[d, best] = shown.loc[d, best] + "*"
    print(shown.to_string())
    table.to_csv(RESULTS.replace(".csv", "_summary.csv"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = table["average rank (1 = best)"].sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 0.6 * len(s) + 1.2))
        colors = ["#257de0" if "Cube" in i else "#c9c9c9" for i in s.index]
        ax.barh(s.index, s.values, color=colors, height=0.6)
        for i, v in enumerate(s.values):
            ax.text(v + 0.03, i, f"{v:.2f}", va="center")
        ax.set_title(f"Average rank over {len(full)} datasets (lower is better)", loc="left")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        plt.tight_layout()
        fig.savefig(RESULTS.replace(".csv", "_chart.png"), dpi=130)
        print(f"\nChart: {RESULTS.replace('.csv', '_chart.png')}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
