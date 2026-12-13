"""
GERÇEK TEST: Hızlı Küp, OpenML-CTR23'te bilinen en güçlü modellere karşı.

OpenML-CTR23: araştırmacıların yeni regresyon modellerini sınamak için seçtiği
35 gerçek veri seti (sağlık, fiyat, fizik, enerji, spor ...).

Adil yarış kuralları:
  - Her modelin ayarları yapılır, hepsine EŞİT ayar bütçesi verilir
    (her model aynı sayıda ayar kombinasyonu dener).
  - Ayar seçimi sadece eğitim verisinin içinden ayrılan bir parçayla yapılır.
    Test verisi, ayarlar seçilene kadar hiçbir modele gösterilmez.
  - Her veri setinde sabit tohumlu bölmeler kullanılır: bütün modeller aynı bölmelerde yarışır.
  - Bütün modeller aynı hazırlanmış veriyi görür.

Gerekenler: pip install kup3d (ya da aynı klasörde hizli_kup.py ve cok_kup.py)

Kurulum (bir kez):
    pip install openml xgboost lightgbm scikit-learn pandas scipy matplotlib

Çalıştırma (hizli_kup.py ile aynı klasörde):
    python gercek_test.py              # tam test (birkaç saat sürebilir)
    python gercek_test.py --hizli      # kısa ön test (yaklaşık yarım saat)

Program yarıda kesilirse aynı komutla tekrar çalıştır: bitmiş işleri atlayıp
kaldığı yerden devam eder. Sonuçlar gercek_test_sonuclari.csv dosyasına yazılır.

Sadece Hızlı Küp'ü yeniden çalıştırmak (rakiplerin sonuçları korunur):
    python gercek_test.py --hizli --yeniden "Hızlı Küp"
Sadece belirli veri setleri:
    python gercek_test.py --hizli --yeniden "Hızlı Küp" --veri solar_flare,naval_propulsion_plant
"""
import argparse
import os
import sys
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
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

try:                                    # pip install kup3d ile kurulduysa
    from kup3d import HizliKupModeli, CokKupModeli
except ImportError:                     # dosyalar aynı klasördeyse
    from hizli_kup import HizliKupModeli
    from cok_kup import CokKupModeli

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ ayarlar
p = argparse.ArgumentParser()
p.add_argument("--hizli", action="store_true", help="kısa ön test")
p.add_argument("--deneme", action="store_true", help="internetsiz, yerel verilerle program denemesi")
p.add_argument("--dosya", default=None, help="sonuç dosyasının adı")
p.add_argument("--yeniden", default=None,
               help='bu modelin eski sonuçlarını silip yeniden çalıştır, örn. --yeniden "Hızlı Küp"')
p.add_argument("--veri", default=None,
               help="sadece bu veri setleri (virgülle), örn. --veri solar_flare,naval_propulsion_plant")
arg = p.parse_args()

if arg.hizli or arg.deneme:
    KAT_SAYISI, AYAR_DENEMESI, EN_FAZLA_EGITIM = 2, 5, 5000
else:
    KAT_SAYISI, AYAR_DENEMESI, EN_FAZLA_EGITIM = 3, 12, 20000
SONUC = arg.dosya or ("gercek_test_deneme.csv" if arg.deneme else
                      "gercek_test_hizli.csv" if arg.hizli else "gercek_test_sonuclari.csv")
TOHUM = 0

# ------------------------------------------------------------------ modeller ve ayar alanları
def model_listesi():
    m = {}
    m["Hızlı Küp"] = (lambda **a: HizliKupModeli(random_state=TOHUM, **a), {
        "kup_sayisi": [1, 3, 5],
        "k": [6, 8, 12, 16, 24],
        "egri": [1.0, 1.5, 2.0, 3.0],
        "ornek": [300, 500],
    })
    m["Çok Küp"] = (lambda **a: CokKupModeli(random_state=TOHUM, **a), {
        "topluluk": [1, 3],
        "k": [6, 8, 12, 16, 24],
        "egri": [1.0, 1.5, 2.0, 3.0],
        "ornek": [300, 500],
    })
    try:
        from xgboost import XGBRegressor
        m["XGBoost"] = (lambda **a: XGBRegressor(random_state=TOHUM, n_jobs=-1, tree_method="hist",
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
        print("UYARI: xgboost kurulu değil, XGBoost atlanıyor (pip install xgboost)")
    try:
        from lightgbm import LGBMRegressor
        m["LightGBM"] = (lambda **a: LGBMRegressor(random_state=TOHUM, n_jobs=-1, verbose=-1,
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
        print("UYARI: lightgbm kurulu değil, LightGBM atlanıyor (pip install lightgbm)")
    m["Random Forest"] = (lambda **a: RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                                            random_state=TOHUM, **a), {
        "max_features": [0.3, 0.5, 0.7, 1.0],
        "min_samples_leaf": [1, 2, 5, 10],
    })
    # Ridge kendi ayarını kendi içinde yapar (RidgeCV)
    m["Doğrusal (Ridge)"] = (lambda **a: RidgeCV(alphas=np.logspace(-3, 3, 13)), {})
    return m


# ------------------------------------------------------------------ veri setleri
def veri_setleri():
    """(ad, X, y, [(egitim_idx, test_idx), ...]) döndürür."""
    if arg.deneme:
        from sklearn.datasets import load_diabetes, make_friedman1
        from sklearn.model_selection import KFold
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from deney import ev_verisi
        listeler = []
        Xe, ye = ev_verisi()
        Xe["semt"] = np.random.default_rng(0).choice(["A", "B", "C", None], len(Xe))  # metin + boş
        d = load_diabetes(as_frame=True)
        Xf, yf = make_friedman1(n_samples=2000, noise=1.0, random_state=0)
        for ad, X, y in [("ev (yapay)", Xe, ye), ("diyabet", d.data, d.target.values),
                         ("friedman1", pd.DataFrame(Xf), yf)]:
            bol = list(KFold(KAT_SAYISI, shuffle=True, random_state=0).split(X))
            listeler.append((ad, X, np.asarray(y, float), bol))
        yield from listeler
        return

    import shutil
    import openml
    from sklearn.model_selection import KFold
    # Önceki denemelerden kalan bozuk görev önbelleğini temizle (Windows'ta bölme dosyaları
    # bozuk inip silinemeyebiliyor). Veri setlerinin önbelleği korunur.
    kok = openml.config.get_cache_directory()
    for yol in [os.path.join(kok, "tasks"), os.path.join(kok, "org", "openml", "www", "tasks"),
                os.path.expanduser(os.path.join("~", ".openml", "org", "openml", "www", "tasks"))]:
        shutil.rmtree(yol, ignore_errors=True)
    suite = openml.study.get_suite(353)
    print(f"Test seti: {suite.name} ({len(suite.tasks)} veri seti)\n")
    for task_id in suite.tasks:
        try:
            # Bölme dosyalarını OpenML'den indirmiyoruz; sabit tohumlu kendi bölmelerimizi kuruyoruz.
            try:
                task = openml.tasks.get_task(task_id, download_splits=False, download_data=False,
                                             download_qualities=False,
                                             download_features_meta_data=False)
            except TypeError:                       # eski openml sürümleri
                task = openml.tasks.get_task(task_id, download_splits=False)
            try:
                ds = openml.datasets.get_dataset(task.dataset_id, download_data=True,
                                                 download_qualities=False,
                                                 download_features_meta_data=False)
            except TypeError:
                ds = openml.datasets.get_dataset(task.dataset_id)
            X, y, _, _ = ds.get_data(target=task.target_name, dataset_format="dataframe")
            bol = list(KFold(KAT_SAYISI, shuffle=True, random_state=0).split(X))
            yield ds.name, X, np.asarray(y, float), bol
        except Exception as e:
            print(f"  görev {task_id} indirilemedi: {e}")


def hazirlayici(X):
    """Sayısal sütunlara ortanca doldurma; metin/kategori sütunlarına one-hot.
    Bütün modeller bu aynı hazırlanmış veriyi görür."""
    kategorik = X.select_dtypes(exclude="number").columns.tolist()
    sayisal = [c for c in X.columns if c not in kategorik]
    return ColumnTransformer([
        ("sayi", SimpleImputer(strategy="median"), sayisal),
        ("kat", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                          max_categories=30, sparse_output=False)), kategorik),
    ], sparse_threshold=0)


def ayarla_ve_egit(yap, alan, X, y, rng):
    """Eğitim verisinin %20'sini ayar seçimi için ayır; en iyi ayarla tüm eğitim verisinde yeniden eğit."""
    if not alan:
        return yap().fit(X, y), {}
    Xa, Xd, ya, yd = train_test_split(X, y, test_size=0.2, random_state=int(rng.integers(1e9)))
    en_iyi, en_iyi_ayar = np.inf, None
    for ayar in ParameterSampler(alan, n_iter=AYAR_DENEMESI, random_state=int(rng.integers(1e9))):
        try:
            hata = mean_squared_error(yd, yap(**ayar).fit(Xa, ya).predict(Xd))
        except Exception:
            continue
        if hata < en_iyi:
            en_iyi, en_iyi_ayar = hata, ayar
    return yap(**en_iyi_ayar).fit(X, y), en_iyi_ayar


# ------------------------------------------------------------------ ana döngü
def main():
    modeller = model_listesi()
    bitmis = set()
    if arg.yeniden and os.path.exists(SONUC):
        eski = pd.read_csv(SONUC)
        eski[eski.model != arg.yeniden].to_csv(SONUC, index=False)
        print(f"'{arg.yeniden}' modelinin eski sonuçları silindi, yeniden çalıştırılacak.")
    secili = set(arg.veri.split(",")) if arg.veri else None
    if os.path.exists(SONUC):
        eski = pd.read_csv(SONUC)
        bitmis = set(zip(eski.veri, eski.kat, eski.model))
        print(f"{len(bitmis)} bitmiş iş bulundu, kaldığı yerden devam ediliyor.\n")
    baslangic = time.time()

    for ad, X, y, bolmeler in veri_setleri():
        if secili and ad not in secili:
            continue
        print(f"■ {ad}: {len(X)} satır, {X.shape[1]} sütun")
        for kat, (tr, te) in enumerate(bolmeler):
            yapilacak = [m for m in modeller if (ad, kat, m) not in bitmis]
            if not yapilacak:
                continue
            rng = np.random.default_rng(TOHUM + kat)
            if len(tr) > EN_FAZLA_EGITIM:                 # çok büyük verilerde süreyi sınırla
                tr = rng.choice(tr, EN_FAZLA_EGITIM, replace=False)
            h = hazirlayici(X)
            Xtr = h.fit_transform(X.iloc[tr]).astype(float)
            Xte = h.transform(X.iloc[te]).astype(float)
            ytr, yte = y[tr], y[te]
            satirlar = []
            for isim in yapilacak:
                yap, alan = modeller[isim]
                t = time.perf_counter()
                try:
                    model, ayar = ayarla_ve_egit(yap, alan, Xtr, ytr, np.random.default_rng(TOHUM + kat))
                    sure = time.perf_counter() - t
                    t2 = time.perf_counter(); tahmin = model.predict(Xte); tsure = time.perf_counter() - t2
                    r2, rmse = r2_score(yte, tahmin), mean_squared_error(yte, tahmin) ** 0.5
                except Exception as e:
                    print(f"    {isim} hata verdi: {e}")
                    sure, tsure, r2, rmse, ayar = np.nan, np.nan, np.nan, np.nan, {}
                satirlar.append(dict(veri=ad, kat=kat, model=isim, r2=r2, rmse=rmse,
                                     sure_sn=sure, tahmin_sn=tsure, ozellik=Xtr.shape[1],
                                     egitim_satir=len(tr), ayar=str(ayar)))
                print(f"    kat {kat + 1}  {isim:18s} R²={r2:7.4f}  ({sure:6.1f} sn)")
            pd.DataFrame(satirlar).to_csv(SONUC, mode="a", header=not os.path.exists(SONUC), index=False)
        print(f"  geçen toplam süre: {(time.time() - baslangic) / 60:.1f} dk\n")
    ozet()


# ------------------------------------------------------------------ özet
def ozet():
    df = pd.read_csv(SONUC)
    df = df.dropna(subset=["rmse"])
    # Her veri setinde her modelin ortalama hatası (katların ortalaması)
    ort = df.groupby(["veri", "model"]).agg(rmse=("rmse", "mean"), r2=("r2", "mean"),
                                           sure=("sure_sn", "mean")).reset_index()
    tam = ort.pivot(index="veri", columns="model", values="rmse").dropna()
    sira = tam.rank(axis=1)                               # 1 = o veri setinde en iyi
    r2 = ort.pivot(index="veri", columns="model", values="r2").loc[tam.index]

    print("=" * 70)
    print(f"SONUÇ: {len(tam)} veri seti\n")
    tablo = pd.DataFrame({
        "ortalama sıra (1 = en iyi)": sira.mean(),
        "birinci olduğu veri": (sira == 1).sum(),
        "ortanca R²": r2.median(),
        "ortalama süre (sn)": ort.groupby("model").sure.mean(),
    }).sort_values("ortalama sıra (1 = en iyi)").round(3)
    print(tablo.to_string())

    for kup in [k for k in ("Hızlı Küp", "Çok Küp") if k in tam.columns]:
        print(f"\n{kup} kaç veri setinde rakibinden daha az hata yaptı?")
        for m in tam.columns:
            if m != kup:
                kazandi = (tam[kup] < tam[m]).sum()
                print(f"  {m:18s}: {kazandi} / {len(tam)}")

    print("\nVeri seti bazında R² (her satırda en iyisi *):")
    goster = r2.round(3).astype(str)
    for v in r2.index:
        en_iyi = tam.loc[v].idxmin()
        goster.loc[v, en_iyi] = goster.loc[v, en_iyi] + "*"
    print(goster.to_string())
    tablo.to_csv(SONUC.replace(".csv", "_ozet.csv"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = tablo["ortalama sıra (1 = en iyi)"].sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 0.6 * len(s) + 1.2))
        renk = ["#257de0" if "Küp" in i else "#c9c9c9" for i in s.index]
        ax.barh(s.index, s.values, color=renk, height=0.6)
        for i, v in enumerate(s.values):
            ax.text(v + 0.03, i, f"{v:.2f}", va="center")
        ax.set_title(f"Ortalama sıra, {len(tam)} veri seti (küçük olan daha iyi)", loc="left")
        for k in ("top", "right", "left"):
            ax.spines[k].set_visible(False)
        ax.tick_params(axis="y", length=0)
        plt.tight_layout()
        fig.savefig(SONUC.replace(".csv", "_grafik.png"), dpi=130)
        print(f"\nGrafik: {SONUC.replace('.csv', '_grafik.png')}")
    except Exception:
        pass


if __name__ == "__main__":
    main()
