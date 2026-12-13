"""
Çok Küp Modeli — birçok özelliğin aynı derecede önemli olduğu veriler için.

3 boyutlu Hızlı Küp'ten farkı tek bir şey: oklar tek bir küpe değil, birden çok küpe
dağıtılır. Bir binanın önden, yandan ve üstten çizimleri gibi: her küp gerçek, 3 boyutlu
ve canlandırılabilir bir cisimdir; hepsi birlikte veriyi anlatır.

  - Özellikler yine etkiye göre sıralanır, üçlü gruplara ayrılır; her grup bir ok olur,
    ok boyu yine "etki + taban".
  - Oklar küplere sırayla dağıtılır: 1. küp 1., 4., 7. oku; 2. küp 2., 5., 8. oku alır...
    Böylece her küpün ilk ve en uzun oku farklı bir önemli gruptur.
  - Bir veri her küpte bir noktaya düşer. İki verinin uzaklığı bütün küplerdeki
    uzaklıklarından birlikte hesaplanır.
  - Kaç küp kullanılacağına model karar verir: birkaç adayı dener, işe yarayan en az
    sayıda küpü seçer. 1 küp seçerse, 3 boyutlu modelle aynı şeyi yapar.

Hızlı Küp'ten aynen gelenler: doğrusal temel, analitik gradyanla hızlı öğrenme,
güven katsayısı, kopya satırlar için payı kendi seçme, korumalı özellik çeşitliliği.
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import NearestNeighbors


class KupUzayi:
    """Birden çok küpten oluşan tek bir uzay: verilen hedefi (doğrusal modelin artığını) öğrenir."""

    TABAN_UST_SINIR = 0.3

    def __init__(self, kup_sayisi=2, egri=1.5, ornek=300, k=12, maxiter=80, random_state=0):
        self.kup_sayisi = kup_sayisi
        self.egri, self.ornek, self.k, self.maxiter = egri, ornek, k, maxiter
        self.random_state = random_state

    def _parcalar(self, taban):
        return (self.etki_g_ + taban * self.dolu_g_).ravel()

    def _yerlestir(self, Zs, w, taban):
        """Her özelliğin parçası kendi küpünün kendi eksenine eklenir: (n, 3 * küp sayısı)."""
        T = np.tanh(Zs * w / self.egri)
        return (T * self._parcalar(taban)) @ self.A_, T

    def fit(self, Zs, y, etki_g, dolu_g):
        self.etki_g_, self.dolu_g_ = etki_g, dolu_g
        G = etki_g.shape[0]
        nw = G * 3
        m = self.kup_sayisi
        # Atama tablosu: g. ok (g mod m). küpe gider; okun i, j, k parçaları o küpün eksenlerine.
        self.A_ = np.zeros((nw, 3 * m))
        for g in range(G):
            for j in range(3):
                self.A_[g * 3 + j, 3 * (g % m) + j] = 1.0
        dolu_f = dolu_g.ravel()

        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(y), size=min(self.ornek, len(y)), replace=False)
        Z, yy = Zs[idx], (y[idx] - y.mean()) / (y.std() + 1e-12)
        n = len(yy)

        def kayip_ve_yon(p):
            w, taban, tau = p[:nw] * dolu_f, p[nw], np.exp(p[nw + 1])
            P, T = self._yerlestir(Z, w, taban)
            kare = (P ** 2).sum(1)
            d2 = np.maximum(kare[:, None] + kare[None, :] - 2 * P @ P.T, 0.0)
            np.fill_diagonal(d2, np.inf)
            A = np.exp(-(d2 - d2.min(1, keepdims=True)) / tau)
            S = A.sum(1)
            yhat = (A @ yy) / S
            hata = yhat - yy
            L = np.mean(hata ** 2) + 1e-3 * np.sum((p[:nw] - 1) ** 2 * dolu_f)
            # analitik gradyan (Hızlı Küp'tekiyle aynı; tek fark eksenlerin atama tablosu)
            g = 2 * hata / n
            Gm = (g / S)[:, None] * (yy[None, :] - yhat[:, None]) * (-A / tau)
            np.fill_diagonal(Gm, 0.0)
            M = Gm + Gm.T
            dP = 2 * (M.sum(1)[:, None] * P - M @ P)
            dPf = dP @ self.A_.T
            pf = self._parcalar(taban)
            turev_w = (dPf * pf * (1 - T ** 2) * Z / self.egri).sum(0) * dolu_f
            turev_w += 2e-3 * (p[:nw] - 1) * dolu_f
            turev_taban = (dPf * T * dolu_f).sum()
            turev_logtau = -(Gm * np.where(np.isfinite(d2), d2, 0.0)).sum()
            return L, np.r_[turev_w, turev_taban, turev_logtau]

        p0 = np.r_[np.ones(nw), 0.05, np.log(1e-3 * m)]
        sinir = [(-4, 4)] * nw + [(0, self.TABAN_UST_SINIR), (np.log(1e-5), np.log(1.0))]
        s = minimize(kayip_ve_yon, p0, jac=True, method="L-BFGS-B", bounds=sinir,
                     options={"maxiter": self.maxiter})
        self.w_, self.taban_ = s.x[:nw] * dolu_f, float(s.x[nw])

        P, _ = self._yerlestir(Zs, self.w_, self.taban_)
        self.P_, self.y_ = P, np.asarray(y, float)
        self.k_ = min(self.k, len(P) - 1)
        self.agac_ = NearestNeighbors().fit(P)
        d, _ = self.agac_.kneighbors(P[:min(2000, len(P))], self.k_ + 1)
        olcek = float(np.median(d[:, -1])) + 1e-12
        dk, ik = self._kendisiz_komsular()
        en_iyi = np.inf
        for oran in (1e-6, 0.01, 0.03, 0.1, 0.3):            # payı model seçer
            self.pay_ = oran * olcek
            hata = np.mean((self._ortala(dk, ik) - self.y_) ** 2)
            if hata < en_iyi:
                en_iyi, secilen = hata, self.pay_
        self.pay_ = secilen
        return self

    def _ortala(self, d, idx):
        w = 1.0 / (d + self.pay_)
        return (w * self.y_[idx]).sum(1) / w.sum(1)

    def _kendisiz_komsular(self):
        d, idx = self.agac_.kneighbors(self.P_, self.k_ + 1)
        kendi = idx == np.arange(len(idx))[:, None]
        kendi[~kendi.any(1), -1] = True
        return (d[~kendi].reshape(len(idx), self.k_), idx[~kendi].reshape(len(idx), self.k_))

    def kendisiz_tahmin(self):
        return self._ortala(*self._kendisiz_komsular())

    def predict(self, Zs):
        P, _ = self._yerlestir(Zs, self.w_, self.taban_)
        return self._ortala(*self.agac_.kneighbors(P, self.k_))

    def kupteki_yerler(self, Zs):
        """Görselleştirme için: her küpteki 3 boyutlu noktalar, liste hâlinde."""
        P, _ = self._yerlestir(Zs, self.w_, self.taban_)
        return [P[:, 3 * c:3 * c + 3] for c in range(self.kup_sayisi)]


class CokKupModeli:
    def __init__(self, kup_adaylari=(1, 2, 3, 4), topluluk=1, egri=1.5, ornek=300, k=12,
                 dogrusal_temel=True, maxiter=80, ozellik_orani=0.7, random_state=0):
        # kup_adaylari: modelin deneyeceği küp sayıları; işe yarayan en azı seçilir
        # topluluk: kaç ayrı küp uzayının ortalaması alınacağı (Hızlı Küp'teki kup_sayisi gibi)
        self.kup_adaylari = tuple(kup_adaylari)
        self.topluluk = topluluk
        self.egri, self.ornek, self.k, self.maxiter = egri, ornek, k, maxiter
        self.dogrusal_temel = dogrusal_temel
        self.ozellik_orani = ozellik_orani
        self.random_state = random_state

    def _olcekle(self, X):
        Z = (X - self.orta_) / self.yayilim_
        return np.hstack([Z, np.zeros((len(Z), 1))])[:, self.sira_]

    def _uzaylari_kur(self, m, Zs, artik, etki_g, dolu_g):
        rng = np.random.default_rng(self.random_state + m)
        gercek = np.flatnonzero(dolu_g.ravel())
        uzaylar = []
        for b in range(self.topluluk):
            e_g, d_g = etki_g, dolu_g
            if self.topluluk > 1:
                # korumalı çeşitlilik: her küpün ilk oku (ilk m grup) her zaman kalır
                korunan = gercek[:3 * m]
                havuz = np.setdiff1d(gercek, korunan)
                kac = int(np.clip(round(self.ozellik_orani * len(gercek)) - len(korunan), 0, len(havuz)))
                secilen = np.r_[korunan, rng.choice(havuz, kac, replace=False)].astype(int)
                maske = np.zeros(dolu_g.size); maske[secilen] = 1.0
                maske = maske.reshape(dolu_g.shape)
                e_g, d_g = etki_g * maske, dolu_g * maske
            uz = KupUzayi(m, self.egri, self.ornek, self.k, self.maxiter,
                          random_state=int(rng.integers(1e9)))
            uzaylar.append(uz.fit(Zs, artik, e_g, d_g))
        c = np.mean([u.kendisiz_tahmin() for u in uzaylar], axis=0)
        if self.dogrusal_temel:
            pay = float(c @ c)
            guven = float(np.clip((artik @ c) / pay, 0, 1)) if pay > 0 else 0.0
        else:
            guven = 1.0
        hata = float(np.mean((artik - guven * c) ** 2))
        return uzaylar, guven, hata

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.orta_ = np.median(X, 0)
        q75, q25 = np.percentile(X, [75, 25], 0)
        yay, std = (q75 - q25) / 1.349, X.std(0)
        self.yayilim_ = np.where(yay > 1e-9, yay, np.where(std > 1e-9, std, 1.0))
        Z = (X - self.orta_) / self.yayilim_
        if self.dogrusal_temel:
            self.temel_ = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Z, y)
            artik = y - self.temel_.predict(Z)
        else:
            self.temel_, artik = None, y

        rng0 = np.random.default_rng(self.random_state)
        alt = rng0.choice(len(y), size=min(1000, len(y)), replace=False)
        etki = mutual_info_regression(Z[alt], artik[alt], random_state=self.random_state)
        self.etki_ = etki / (etki.max() + 1e-12)
        sira = list(np.argsort(-self.etki_))
        while len(sira) % 3:
            sira.append(-1)
        self.sira_ = np.array(sira)
        G = len(sira) // 3
        etki_g = np.array([self.etki_[i] if i >= 0 else 0.0 for i in sira]).reshape(G, 3)
        dolu_g = (self.sira_ >= 0).reshape(G, 3).astype(float)
        Zs = self._olcekle(X)

        # Küp sayısını seç: her aday denenir; en iyiye %1'den yakın olan en az küp seçilir
        self.denemeler_ = {}
        for m in self.kup_adaylari:
            if m > G:
                continue
            self.denemeler_[m] = self._uzaylari_kur(m, Zs, artik, etki_g, dolu_g)
        en_az_hata = min(h for _, _, h in self.denemeler_.values())
        self.kup_sayisi_ = min(m for m, (_, _, h) in self.denemeler_.items() if h <= en_az_hata * 1.01)
        self.uzaylar_, self.guven_, _ = self.denemeler_[self.kup_sayisi_]
        self.deneme_hatalari_ = {m: round(h, 6) for m, (_, _, h) in self.denemeler_.items()}
        del self.denemeler_
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        Zs = self._olcekle(X)
        duzeltme = np.mean([u.predict(Zs) for u in self.uzaylar_], axis=0)
        if self.temel_ is None:
            return duzeltme
        return self.temel_.predict((X - self.orta_) / self.yayilim_) + self.guven_ * duzeltme
