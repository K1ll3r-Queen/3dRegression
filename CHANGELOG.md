# Changelog

## 0.2.0

**New**
- English argument names. The old 0.1.0 names still work, give exactly the same results, and show a warning:

  | 0.1.0 | 0.2.0 |
  |---|---|
  | `HizliKupModeli` | `FastCube` |
  | `CokKupModeli` | `MultiCube` |
  | `kup_sayisi` | `n_cubes` |
  | `topluluk` | `n_ensemble` |
  | `kup_adaylari` | `cube_options` |
  | `egri` | `curve` |
  | `ornek` | `n_samples` |
  | `dogrusal_temel` | `linear_base` |
  | `maxiter` | `max_iter` |
  | `cesitlilik` | `diversity` |
  | `ozellik_orani` | `feature_fraction` |
  | `etki_`, `guven_`, `kup_sayisi_` | `importance_`, `trust_`, `n_cubes_` |

- Missing values (`NaN`) are accepted. They are filled with the training median, and with `missing_flags="auto"` a 0/1 column marking them is added when being missing is related to the target.
- `min_value` and `max_value` limit the predictions (for example `min_value=0` for counts).
- A clear error when `predict` gets a different number of columns than `fit`.

**Unchanged**
- Data without missing values gives exactly the same predictions as 0.1.0.

## 0.1.0
- First release: `FastCube` and `MultiCube`.
