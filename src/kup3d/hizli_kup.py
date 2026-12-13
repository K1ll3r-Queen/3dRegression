"""
Hızlı Küp Modeli — Küp Modeli'nin hızlandırılmış ve güçlendirilmiş hâli.

Küp Modeli'nden farkları:
  1. Hızlı öğrenme: ağırlıklar ve taban, yönü deneme yanılmayla değil, matematiksel
     olarak doğrudan hesaplanan bir yönle (analitik gradyan) öğrenilir.
  2. Doğrusal temel: önce basit bir doğrusal model "genel eğilimi" öğrenir
     (metrekare arttıkça fiyat artar gibi). Küp ise sadece doğrusal modelin
     kaçırdığı kısmı, yani düz çizgiye uymayan inceliği öğrenir.
  3. Küp topluluğu (isteğe bağlı, kup_sayisi > 1): birkaç küp, verinin farklı
     parçalarıyla eğitilir ve tahminlerin ortalaması alınır. Her küp en etkili 3 özelliği
     (ilk oku) mutlaka kullanır, geri kalan özelliklerin ise rastgele bir kısmını alır.
     Böylece küpler farklı düşünür ve ortalamaları daha isabetli olur.
  5. Güven katsayısı: küpün düzeltmesinin ne kadarının kullanılacağı eğitimde ölçülür.
     Küp bir veride sadece gürültü yakalıyorsa düzeltme kısılır, sonuç bozulmaz.
  6. Komşu ağırlıklarında bir pay vardır ve büyüklüğünü model seçer: kopya satırlar
     güvenilirse onlara yaslanır, gürültülüyse komşuların ortalamasını alır.
  4. Ağırlıklar verinin tamamıyla değil, rastgele seçilmiş 300 örnekle öğrenilir.
     Tahmin yine bütün eğitim verisini kullanır. Bu, eğitimi birkaç kat hızlandırır.

Değişmeyenler: etkiye göre sıralanmış üçlü gruplar, S eğrisi, boyu
"etki + taban" olan oklar, okların uç uca eklenmesi, 3B cisimde komşulara bakarak tahmin.
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import NearestNeighbors


class TekKup:
    """Tek bir küp: verilen hedefi (burada doğrusal modelin artığını) öğrenir."""

    TABAN_UST_SINIR = 0.3

    def __init__(self, egri=1.5, ornek=300, k=12, maxiter=80, random_state=0):
        self.egri, self.ornek, self.k, self.random_state = egri, ornek, k, random_state
        self.maxiter = maxiter

    def _parcalar(self, taban):
        return self.etki_g_ + taban * self.dolu_g_

    def _yerlestir(self, Zs, w, taban):
        """Zs: etkiye göre sıralanmış (n, G*3). Dönen: noktalar (n, 3) ve tanh değerleri."""
        T = np.tanh(Zs * w / self.egri)
        P = (T.reshape(len(Zs), -1, 3) * self._parcalar(taban)).sum(1)
        return P, T

    def fit(self, Zs, y, etki_g, dolu_g):
        self.etki_g_, self.dolu_g_ = etki_g, dolu_g
        G = etki_g.shape[0]
        nw = G * 3
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(y), size=min(self.ornek, len(y)), replace=False)
        Z, yy = Zs[idx], (y[idx] - y.mean()) / (y.std() + 1e-12)
        n = len(yy)
        eksen = np.tile(np.arange(3), G)               # her özelliğin gittiği eksen (i, j, k)
        parca_f = lambda taban: self._parcalar(taban).ravel()
        dolu_f = dolu_g.ravel()

        def kayip_ve_yon(p):
            w, taban, logtau = p[:nw] * dolu_f, p[nw], p[nw + 1]
            tau = np.exp(logtau)
            P, T = self._yerlestir(Z, w, taban)
            kare = (P ** 2).sum(1)
            d2 = np.maximum(kare[:, None] + kare[None, :] - 2 * P @ P.T, 0.0)
            np.fill_diagonal(d2, np.inf)
            A = np.exp(-(d2 - d2.min(1, keepdims=True)) / tau)
            S = A.sum(1)
            yhat = (A @ yy) / S
            hata = yhat - yy
            reg = 1e-3 * np.sum((p[:nw] - 1) ** 2 * dolu_f)
            L = np.mean(hata ** 2) + reg

            # --- analitik gradyan: kayıp, her parametre değişince ne kadar değişir ---
            g = 2 * hata / n
            Gm = (g / S)[:, None] * (yy[None, :] - yhat[:, None]) * (-A / tau)  # dL/d(d2)
            np.fill_diagonal(Gm, 0.0)
            M = Gm + Gm.T
            dP = 2 * (M.sum(1)[:, None] * P - M @ P)                          # dL/dP
            dPf = dP[:, eksen]                                                 # her özelliğin ekseni
            pf = parca_f(taban)
            turev_w = (dPf * pf * (1 - T ** 2) * Z / self.egri).sum(0) * dolu_f
            turev_w += 2e-3 * (p[:nw] - 1) * dolu_f
            turev_taban = (dPf * T * dolu_f).sum()
            d2f = np.where(np.isfinite(d2), d2, 0.0)
            turev_logtau = -(Gm * d2f).sum()
            return L, np.r_[turev_w, turev_taban, turev_logtau]

        p0 = np.r_[np.ones(nw), 0.05, np.log(1e-3)]
        sinir = [(-4, 4)] * nw + [(0, self.TABAN_UST_SINIR), (np.log(1e-5), np.log(1e-1))]
        s = minimize(kayip_ve_yon, p0, jac=True, method="L-BFGS-B", bounds=sinir,
                     options={"maxiter": self.maxiter})
        self.w_, self.taban_ = s.x[:nw] * dolu_f, float(s.x[nw])
        P, _ = self._yerlestir(Zs, self.w_, self.taban_)
        self.P_, self.y_ = P, np.asarray(y, float)
        self.k_ = min(self.k, len(P) - 1)
        self.agac_ = NearestNeighbors().fit(P)
        # Uzaklığa göre ağırlık: 1 / (uzaklık + pay). Pay olmadan, uzaklığı sıfır olan
        # (birebir aynı) bir komşu sonsuz ağırlık alıyor ve model ortalama almak yerine
        # tek bir komşuyu kopyalıyordu. Pay, tipik komşu uzaklığının onda biri.
        d, _ = self.agac_.kneighbors(P[:min(2000, len(P))], self.k_ + 1)
        olcek = float(np.median(d[:, -1])) + 1e-12
        # Payı model kendisi seçer. Kopya satırlar gerçekten aynı örnekse (aynı şarabın iki
        # kaydı gibi) küçük pay iyidir: kopyaya güvenilir. Kopyalar gürültülüyse büyük pay
        # iyidir: komşuların ortalaması alınır. Her aday, kendisini komşu saymadan
        # yapılan tahminlerle denenir.
        dk, ik = self._kendisiz_komsular()
        en_iyi = np.inf
        for oran in (1e-6, 0.01, 0.03, 0.1, 0.3):
            self.pay_ = oran * olcek
            hata = np.mean((self._ortala(dk, ik) - self.y_) ** 2)
            if hata < en_iyi:
                en_iyi, secilen = hata, self.pay_
        self.pay_ = secilen
        self.cisim_boyutu_ = 2 * self._parcalar(self.taban_).sum(0)
        return self

    def _ortala(self, d, idx):
        w = 1.0 / (d + self.pay_)
        return (w * self.y_[idx]).sum(1) / w.sum(1)

    def predict(self, Zs):
        P, _ = self._yerlestir(Zs, self.w_, self.taban_)
        d, idx = self.agac_.kneighbors(P, self.k_)
        return self._ortala(d, idx)

    def _kendisiz_komsular(self):
        d, idx = self.agac_.kneighbors(self.P_, self.k_ + 1)
        kendi = idx == np.arange(len(idx))[:, None]
        yok = ~kendi.any(1)
        kendi[yok, -1] = True                     # kendisi listede yoksa en uzak komşuyu at
        return (d[~kendi].reshape(len(idx), self.k_), idx[~kendi].reshape(len(idx), self.k_))

    def kendisiz_tahmin(self):
        """Her eğitim noktasını, kendisini komşu saymadan tahmin et.
        Küpün görmediği veride ne kadar işe yaradığını eğitim sırasında ölçmek için."""
        return self._ortala(*self._kendisiz_komsular())


class HizliKupModeli:
    def __init__(self, kup_sayisi=1, egri=1.5, ornek=300, k=12, dogrusal_temel=True,
                 maxiter=80, cesitlilik=("ozellik_korumali",), ozellik_orani=0.7,
                 random_state=0):
        # cesitlilik: küplerin birbirinden farklı düşünmesi için hangi şeyler değişsin?
        #   "k"       : her küp tahminde farklı sayıda komşuya bakar (6 ile 24 arası)
        #   "egri"    : her küpün S eğrisi farklı yumuşaklıkta olur (1.0 ile 3.0 arası)
        #   "ozellik" : her küp özelliklerin rastgele bir kısmını (ozellik_orani) kullanır
        #   "ozellik_korumali": ilk ok (en etkili 3 özellik) her küpte kalır, sadece geri
        #                       kalanlardan rastgele bir kısım seçilir
        # Varsayılan: "ozellik_korumali" (testlerde üç veri setinde de hatayı azalttı).
        # Tek küpte (kup_sayisi=1) çeşitlilik uygulanmaz: tek küp bütün özellikleri kullanır.
        # cesitlilik=() verilirse bütün küpler aynı ayarla çalışır.
        self.cesitlilik = tuple(cesitlilik)
        self.ozellik_orani = ozellik_orani
        self.kup_sayisi = kup_sayisi
        self.maxiter = maxiter
        self.egri, self.ornek, self.k = egri, ornek, k
        self.dogrusal_temel = dogrusal_temel
        self.random_state = random_state

    def _olcekle(self, X):
        Z = (X - self.orta_) / self.yayilim_
        Zp = np.hstack([Z, np.zeros((len(Z), 1))])
        return Zp[:, self.sira_]

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.orta_ = np.median(X, 0)
        q75, q25 = np.percentile(X, [75, 25], 0)
        yay, std = (q75 - q25) / 1.349, X.std(0)
        self.yayilim_ = np.where(yay > 1e-9, yay, np.where(std > 1e-9, std, 1.0))
        Z = (X - self.orta_) / self.yayilim_

        # Doğrusal temel: genel eğilim
        if self.dogrusal_temel:
            self.temel_ = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Z, y)
            artik = y - self.temel_.predict(Z)
        else:
            self.temel_, artik = None, y

        # Etki ölçümü küpün öğreneceği şeye (artığa) göre yapılır
        rng0 = np.random.default_rng(self.random_state)
        alt = rng0.choice(len(y), size=min(1000, len(y)), replace=False)  # hız için alt örnek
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
        rng = np.random.default_rng(self.random_state)
        self.kupler_ = []
        gercek = np.flatnonzero(dolu_g.ravel())            # boş olmayan özellik yerleri
        cesit = self.cesitlilik if self.kup_sayisi > 1 else ()
        for b in range(self.kup_sayisi):
            k = int(rng.choice([6, 8, 12, 16, 24])) if "k" in cesit else self.k
            egri = float(np.exp(rng.uniform(np.log(1.0), np.log(3.0)))) \
                if "egri" in cesit else self.egri
            e_g, d_g = etki_g, dolu_g
            if "ozellik" in cesit or "ozellik_korumali" in cesit:
                korunan = gercek[:3] if "ozellik_korumali" in cesit else gercek[:0]
                havuz = np.setdiff1d(gercek, korunan)
                kac = max(3, int(round(self.ozellik_orani * len(gercek)))) - len(korunan)
                kac = int(np.clip(kac, 0, len(havuz)))
                secilen = np.r_[korunan, rng.choice(havuz, size=kac, replace=False)].astype(int)
                maske = np.zeros(dolu_g.size)
                maske[secilen] = 1.0
                maske = maske.reshape(dolu_g.shape)
                e_g, d_g = etki_g * maske, dolu_g * maske
            kup = TekKup(egri, self.ornek, k, self.maxiter, random_state=int(rng.integers(1e9)))
            self.kupler_.append(kup.fit(Zs, artik, e_g, d_g))

        # Güven katsayısı: küpün düzeltmesine ne kadar güvenilsin? (0 = hiç, 1 = tamamen)
        # Her eğitim noktası kendisi hariç komşularıyla tahmin edilir; bu tahminlerin doğrusal
        # modelin hatasını ne kadar kapattığına bakılır. Küp gürültüden başka bir şey
        # yakalamıyorsa katsayı 0'a iner ve model doğrusal modele geri döner.
        self.guven_ = 1.0
        if self.temel_ is not None:
            c = np.mean([k.kendisiz_tahmin() for k in self.kupler_], axis=0)
            pay = float(c @ c)
            self.guven_ = float(np.clip((artik @ c) / pay, 0.0, 1.0)) if pay > 0 else 0.0
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        Zs = self._olcekle(X)
        duzeltme = np.mean([k.predict(Zs) for k in self.kupler_], axis=0)
        if self.temel_ is None:
            return duzeltme
        return self.temel_.predict((X - self.orta_) / self.yayilim_) + self.guven_ * duzeltme
