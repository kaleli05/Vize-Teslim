"""
Ödev 2: Değişken ışıkta otomatik pozlama + strobe LED kontrolü - NİHAİ DENEY
Yöntemler : LinUCB, Neural Bandit, Double DQN, ayrık Soft Actor-Critic (SAC); her biri güvenlik kalkanlı/kalkansız.
Baseline'lar: rastgele, en iyi sabit ayar, klasik otomatik pozlama (AE), kalibre edilmiş kural tablosu.

TEK DOSYA. Gereksinimler: pip install numpy matplotlib torch   (CPU yeterli)

    python deney.py                  # NİHAİ DENEY: ana deney + genelleme testi + tüm ek analizler, tek seferde
    python deney.py --quick          # duman testi (birkaç dakika): kodun uçtan uca çalıştığını kontrol eder
    python deney.py --workers 8      # paralel süreç sayısı (varsayılan: çekirdek sayısı)

KESİNTİYE DAYANIKLI: her iş bittiğinde sonucu <out>/_onbellek/ altına yazılır. Koşu yarıda kalırsa aynı komutu
yeniden çalıştırmak biten işleri atlar. Bu dosyada herhangi bir değişiklik yapılırsa önbellek kendiliğinden geçersiz
olur (dosyanın özeti anahtarın parçasıdır). Önbelleği yok saymak için --no-cache.
Çıktılar: <out>/ozet.md (tüm tablolar), *.csv, 01-14 numaralı grafikler.

ÖNEMLİ: Tüm sonuçlar SİMÜLASYONDUR; algoritmaların aynı koşullarda karşılaştırılmasıdır, gerçek endüstriyel kamera
performansı olarak sunulmamalıdır (sim-to-real doğrulaması yapılmamıştır).

DENEY PROTOKOLÜ
  Tohumlar (hepsi ayrık): sahne = 1000+i, test sahnesi = 5000+i, kalibrasyon sahneleri = 900-901, ajan = i.
    * Geliştirme (önceki koşular): i = 0-19 ana deney, 0-9 gamma keşfi, 20-29 gamma doğrulaması.
    * NİHAİ değerlendirme (bu dosyanın varsayılanı): i = 100-119, ek analizler i = 100-109. Bu tohumlar hiçbir ayar
      seçiminde kullanılmadı; raporlanacak bütün sayılar bunlardan gelir.
  Ayar seçimi: DQN ve SAC için gamma = 0.5. Geliştirme tohumlarında (0-9) seçildi; önceden yazılmış bir karar
    kuralıyla 20-29'da doğrulandı. Diğer hiperparametreler AYARLANMADI (ozet.md'de tablo olarak verilir).
  1) Çevrimiçi öğrenme: her ajan bir sahnede 3000 adım öğrenirken değerlendirilir (bandit literatüründeki standart).
     Raporlanan değer: son %25 adımın ortalaması (öğrenme bittikten sonraki performans).
  2) TEST (Karışık'ta eğitilen ajanlar): politika dondurulur (keşif/güncelleme yok), eğitimde görülmeyen sahnelerde
     çalıştırılır: aynı dağılımdan yeni sahneler, aşırı loş/parlak ışık, yeni yansıtıcılıklar, 1 kare kamera gecikmesi.
  3) Ek analizler:
     a) Ufuk (gamma): DQN ve SAC, gamma = 0 / 0.5 / 0.9 / 0.97, Karışık ve mat plastik.
     b) Kapasite kontrolü: RL yöntemlerinin mat plastikteki üstünlüğü ağ boyutundan mı geliyor? Neural Bandit'in
        gizli katmanı 64 -> 128 (DQN/SAC ile aynı) yapılır ve gamma=0 DQN/SAC ile karşılaştırılır.
     c) Ödül gürültüsü dayanıklılığı: ajanın gördüğü ödüldeki gürültü 0.03 -> 0.1 -> 0.2.
     d) Özellik ablation'ı (LinUCB, Neural Bandit, SAC) ve e) ödül ağırlığı duyarlılığı.
  İstatistik: eşleştirilmiş bootstrap (aynı tohumlar), Holm düzeltmesi (her aile ve metrik içinde).
    BİRİNCİL hipotezler (bu nihai koşudan ÖNCE belirlendi, kendi Holm ailesi):
      H1 Neural Bandit > kalibre kural tablosu      H2 Neural Bandit > klasik AE
      H3 kalkan termal ihlali azaltır, ödülü düşürmez (Neural Bandit)
      H4 SAC > DQN                                  H5 SAC ile Neural Bandit farkı (iki yönlü)
  Değerlendirme notları:
    * Oracle = termal kısıt olmasaydı o adımdaki en iyi kolun ödülü (herkes için aynı, ulaşılamaz üst sınır).
    * Metrikler gürültüsüz beklenen ödülden hesaplanır; ajanlar öğrenirken gürültülü ödülü görür.
    * Kalibre baseline'lar ayrı sahnelerde (900-901) ve TAM BİLGİYLE (60 kolun hepsinin gürültüsüz ödülü) ayarlanır:
      bu, baseline lehine bir avantajdır.
    * Rastgele ajan her senaryoda aynı kol dizisini seçer (ortak rastgele sayılar); eğrilerindeki çukurlar bu yüzden
      senaryolar arasında aynı yerdedir.

Dosya düzeni:  1) Eylemler  2) Sahne  3) Ortam  4) Ajanlar  5) Koşu/metrik  6) Deney  7) İstatistik/tablolar
               8) Grafikler  9) main
"""
import argparse
import csv
import hashlib
import inspect
import multiprocessing
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1) EYLEMLER: pozlama x gain x LED = 5 x 3 x 4 = 60 kol
# ============================================================
EXPOSURES = [0.1, 0.3, 1.0, 3.0, 8.0]                     # ms
GAINS = [1.0, 2.0, 4.0]
LEDS = [(0.0, 0.0), (0.4, 0.2), (0.7, 0.5), (1.0, 1.0)]   # (akım 0-1, darbe ms): kapalı / düşük / orta / yüksek
LED_NAMES = ["kapalı", "düşük", "orta", "yüksek"]
ARMS = [(e, g, led) for e in EXPOSURES for g in GAINS for led in LEDS]
N_ARMS, N_FEAT = len(ARMS), 8
ARM_EXP = np.array([a[0] for a in ARMS]); ARM_GAIN = np.array([a[1] for a in ARMS])
ARM_CUR = np.array([a[2][0] for a in ARMS]); ARM_PW = np.array([a[2][1] for a in ARMS])
ARM_LED = np.array([LEDS.index(a[2]) for a in ARMS]); ARM_LED_OFF = ARM_CUR == 0

# fiziksel sabitler
H, W = 24, 40                    # sentetik görüntü boyutu
K_AMB, K_LED = 40.0, 250.0       # ortam ışığı / LED -> sinyal katsayıları
T_SOFT, T_LIMIT = 60.0, 70.0     # LED sürücü sıcaklık eşikleri (°C)
DEFAULT_W = dict(conf=1.0, contrast=0.3, blur=0.3, thermal=1.0)   # ödül ağırlıkları
NOISE0 = 0.03                    # ajanın gördüğü ödüldeki gürültünün std'si (ana deney)

# ============================================================
# 2) SAHNE: gün ışığı, parça türü, bant hızı + önceden hesaplanan tablolar
#    Bir sahnedeki kare hesapları ajanın seçiminden bağımsızdır: 60 kolun görüntü istatistikleri BİR KEZ hesaplanır.
# ============================================================
def make_texture(rng, metal):
    """Parça yüzeyi: bloklu desen. Metalde ayrıca parlak (specular) noktalar var. Ortalaması 1."""
    t = np.kron(rng.lognormal(0, 0.2, (H // 4, W // 4)), np.ones((4, 4)))
    if metal:
        spots = np.kron(rng.random((H // 2, W // 2)) < 0.05, np.ones((2, 2)))
        t = t * (1 + spots * rng.uniform(2, 5, t.shape))
    return t / t.mean()


def box_blur(img, k):
    """Hareket bulanıklığı: yatayda k piksel ortalaması."""
    return sum(np.roll(img, -s, axis=1) for s in range(k)) / k


def make_scene(n, seed, scenario="mixed"):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    if scenario == "daylight_jump":                      # ani parlak/karanlık geçişler
        light = np.where(((t + rng.integers(0, 180)) // 90) % 2 == 0, 0.4, 1.9)
    elif scenario == "test_light":                       # TEST: eğitim aralığı (≈0.2-2.3) dışında aşırı loş / aşırı parlak
        k = n // 150 + 1
        levels = np.where(rng.random(k) < 0.5, rng.uniform(0.1, 0.25, k), rng.uniform(2.3, 2.8, k))
        light = np.repeat(levels, 150)[:n] * (1 + 0.1 * np.sin(2 * np.pi * t / 700 + rng.uniform(0, 6.28)))
    else:                                                # her 150 adımda yeni seviye (bulut / kapı) + yavaş dalga
        levels = rng.uniform(0.4, 1.8, n // 150 + 1)
        light = np.repeat(levels, 150)[:n] * (1 + 0.3 * np.sin(2 * np.pi * t / 700 + rng.uniform(0, 6.28)))
    light = np.clip(light, 0.08, 3.0) if scenario == "test_light" else np.clip(light, 0.2, 2.3)
    speed = np.repeat(rng.choice([0.3, 0.6, 1.0], n // 250 + 1), 250)[:n]   # bant hızı (px/ms)
    if scenario == "fast":
        speed[:] = 1.2
    rho, tex_id, textures, is_metal = np.zeros(n), np.zeros(n, int), [], np.zeros(n, bool)
    i = 0
    while i < n:                                         # her parça 4-12 kare görünür
        L = int(rng.integers(4, 13))
        metal = {"metal": True, "plastic": False}.get(scenario, rng.random() < 0.5)
        textures.append(make_texture(rng, metal))
        if scenario == "test_reflect":                   # TEST: eğitimde görülmeyen yansıtıcılıklar
            rho[i:i + L] = rng.uniform(0.4, 0.7) if metal else rng.uniform(0.05, 0.15)   # yarı parlak metal / çok koyu plastik
        else:
            rho[i:i + L] = rng.uniform(0.7, 0.95) if metal else rng.uniform(0.15, 0.4)
        tex_id[i:i + L], is_metal[i:i + L] = len(textures) - 1, metal
        i += L
    amb_temp = 28 + 8 * np.sin(2 * np.pi * t / 900 + rng.uniform(0, 6.28))  # fabrika sıcaklığı
    sc = dict(light=light, speed=speed, rho=rho, tex_id=tex_id, amb_temp=amb_temp, metal=is_metal, textures=textures)
    add_tables(sc, rng)
    return sc


def physics(light, speed, T, amb, derate):
    """60 kolun fiziği: toplam ışık enerjisi, bulanıklık (px), seçilirse LED'in sonraki sıcaklığı."""
    cur = ARM_CUR * (0.7 if derate else 1.0)             # aşırı ısınınca LED akımı kısılır
    pw = np.minimum(ARM_PW, ARM_EXP)                     # darbe pozlamadan uzun olamaz
    e_amb = light * ARM_EXP * K_AMB                      # ortam ışığı enerjisi
    e_led = cur * pw * K_LED                             # strobe enerjisi
    t_eff = (e_amb * ARM_EXP + e_led * pw) / np.maximum(e_amb + e_led, 1e-9)   # ışığın çoğu strobe'dansa ≈ darbe süresi
    T_next = T + 12 * (cur * cur * pw) - 0.08 * (T - amb)                      # LED ısınma/soğuma modeli
    return e_amb + e_led, speed * t_eff, T_next


def add_tables(sc, rng):
    """Her adım için 60 kolun güven/kontrast/saturasyon/bulanıklığı + durum (context) vektörü. Bir kez hesaplanır.
    İlk boyut: 0 = LED normal, 1 = LED kısılmış (sürücü 70 °C üstündeyken)."""
    n = len(sc["light"])
    conf, contrast, sat, blur, rms, lap = (np.zeros((2, n, N_ARMS)) for _ in range(6))
    ctx, cur_tid, stack = np.zeros((n, N_FEAT)), -1, None
    for t in range(n):
        if sc["tex_id"][t] != cur_tid:                   # yeni parça: k=1..12 piksel bulanık hallerini hazırla
            cur_tid = sc["tex_id"][t]
            stack = np.stack([box_blur(sc["textures"][cur_tid], k) for k in range(1, 13)])
        rho, light, speed = sc["rho"][t], sc["light"][t], sc["speed"][t]
        for d in (0, 1):
            e_total, bl, _ = physics(light, speed, 0.0, 0.0, d)
            k = np.clip(np.round(bl), 1, 12).astype(int)
            e = stack[k - 1] * rho * e_total[:, None, None]                      # (60, H, W) ışıma
            clean = np.clip(ARM_GAIN[:, None, None] * e, 0, 255)                 # her kolun görüntüsü
            flat = clean.reshape(N_ARMS, -1)
            sharp = np.minimum(np.abs(np.diff(clean, axis=2)).reshape(N_ARMS, -1).mean(1) / 12, 1)   # keskinlik
            s_ = (flat >= 250).mean(1)                                           # saturasyon oranı
            snr = flat.mean(1) / (ARM_GAIN * (0.6 * np.sqrt(e.reshape(N_ARMS, -1).mean(1)) + 1.5))   # sinyal/gürültü
            conf[d, t] = 0.97 * sharp ** 0.8 * (1 - np.exp(-snr / 5)) * (1 - s_) ** 2               # vekil güven skoru
            contrast[d, t], sat[d, t], blur[d, t] = np.minimum(flat.std(1) / 40, 1), s_, bl
            # rapor metrikleri (ödülde kullanılmaz; gürültüsüz görüntüden):
            rms[d, t] = flat.std(1) / np.maximum(flat.mean(1), 1e-9)                       # RMS kontrast (σ/μ)
            L4 = clean[:, 2:, 1:-1] + clean[:, :-2, 1:-1] + clean[:, 1:-1, 2:] + clean[:, 1:-1, :-2] - 4 * clean[:, 1:-1, 1:-1]
            lap[d, t] = L4.reshape(N_ARMS, -1).var(1)                                       # Laplacian varyansı (keskinlik)
        # DURUM: sabit 'prob' ayarıyla (1 ms, 2x, LED kapalı) çekilen gürültülü kareden özet
        e = stack[int(np.clip(round(speed), 1, 12)) - 1] * rho * (light * K_AMB)
        img = np.clip(2.0 * e + 2.0 * (0.6 * np.sqrt(e) + 1.5) * rng.normal(size=e.shape), 0, 255)
        ctx[t] = [img.mean() / 255, img.std() / 128, np.percentile(img, 95) / 255,      # ortalama, kontrast, parlak uçlar
                  (img >= 250).mean(), (img <= 10).mean(),                              # saturasyon, karanlık oranı
                  min(np.abs(np.diff(img, axis=1)).mean() / 30, 1.5),                   # kenar keskinliği
                  0.0, speed / 1.2]                                                     # [6]=LED sıcaklığı (çalışırken), [7]=bant hızı
    # rz: ödül gürültüsü için standart normal dizi (gürültü düzeyi ortamda seçilir; tüm düzeyler aynı diziyi ölçekler)
    sc.update(conf=conf, contrast=contrast, sat=sat, blur=blur, rms=rms, lap=lap, ctx=ctx, rz=rng.normal(size=n))


# ============================================================
# 3) ORTAM (tablodan okur; sadece LED sıcaklığı ajanın eylemlerine bağlı)
# ============================================================
class Env:
    def __init__(self, sc, weights=None, noise=NOISE0):
        self.sc, self.w, self.noise, self.t, self.T = sc, weights or DEFAULT_W, noise, 0, 30.0   # T: LED sürücü sıcaklığı
        w = self.w
        quality = w["conf"] * sc["conf"] + w["contrast"] * sc["contrast"] - w["blur"] * np.minimum(sc["blur"] / 4, 1)
        self.oracle = quality.max(axis=(0, 2))   # ORACLE: termal ceza olmasaydı her adımdaki en iyi ödül (herkes için aynı)

    def observe(self):
        x = self.sc["ctx"][self.t].copy()
        x[6] = (self.T - 25) / 50
        return x

    def _next_temps(self):
        s, t = self.sc, self.t
        return physics(s["light"][t], s["speed"][t], self.T, s["amb_temp"][t], self.T > T_LIMIT)[2]

    def safe_mask(self, margin=1.0):
        """GÜVENLİK KALKANI: sıcaklığı (T_LIMIT - margin) altında tutan kollar True. LED kapalı kollar hep serbest."""
        return (self._next_temps() < T_LIMIT - margin) | ARM_LED_OFF

    def step(self, a):
        """Kol a'yı uygula. Tüm kolların ödülü hesaplanır (oracle/regret için), sadece a uygulanır."""
        s, t, w = self.sc, self.t, self.w
        d = int(self.T > T_LIMIT)
        T_next = self._next_temps()
        thermal = 0.5 * np.clip((T_next - T_SOFT) / (T_LIMIT - T_SOFT), 0, 1) + (T_next > T_LIMIT)
        blur = s["blur"][d, t]
        # ÖDÜL = güven + kontrast - bulanıklık - termal ceza
        reward = (w["conf"] * s["conf"][d, t] + w["contrast"] * s["contrast"][d, t]
                  - w["blur"] * np.minimum(blur / 4, 1) - w["thermal"] * thermal)
        self.T, self.t = T_next[a], t + 1
        # ajan gürültülü ödülü görür; metrikler gürültüsüz beklenen ödülden (reward[a]) hesaplanır
        return reward[a] + self.noise * s["rz"][t], dict(
            reward=reward[a], best=self.oracle[t], conf=s["conf"][d, t, a], sat=s["sat"][d, t, a], blur=blur[a],
            rms=s["rms"][d, t, a], lap=s["lap"][d, t, a], temp=self.T, viol=float(self.T > T_LIMIT))


# ============================================================
# 4) AJANLAR   act(x, mask) -> kol    update(x, a, r, x_sonraki, mask_sonraki)
#    mask: kalkan açıksa güvenli kollar (True/False), kapalıysa None. explore=False -> test modu (keşif yok).
# ============================================================
def pick(scores, mask=None):
    """En yüksek skorlu kolu seç; kalkan varsa yasak kolları atla."""
    scores = np.array(scores, dtype=float)
    if mask is not None:
        scores[~mask] = -np.inf
    return int(np.argmax(scores))


def random_arm(rng, mask=None):
    return int(rng.choice(np.arange(N_ARMS) if mask is None else np.flatnonzero(mask)))


class RandomAgent:
    name = "Rastgele"
    def __init__(self, seed): self.rng = np.random.default_rng(seed)
    def act(self, x, mask=None): return random_arm(self.rng, mask)
    def update(self, *args): pass


def speed_bin(x): return np.digitize(x[..., 7] * 1.2, [0.45, 0.8])        # bant hızı: 0 yavaş, 1 orta, 2 hızlı
def bright_bin(x): return np.digitize(x[..., 0], [0.08, 0.2, 0.45])       # prob karesi parlaklığı: 4 sınıf
SAFE_ARMS = ARM_LED <= 1      # LED kapalı/düşük: sürekli kullanılsa da sıcaklık sınırı aşılmaz (kararlı hal < 45 °C)


def calibrate(steps=3000, seeds=(900, 901)):
    """Mühendis kalibrasyonu (değerlendirmede KULLANILMAYAN sahnelerde): her durumda her kolun ortalama ödülü ölçülür.
    Çıktı: en iyi güvenli sabit ayar + (bant hızı, parlaklık) durumuna göre en iyi ayar tablosu."""
    w = DEFAULT_W
    S, C, total, n = np.zeros((3, 4, N_ARMS)), np.zeros((3, 4)), np.zeros(N_ARMS), 0
    for seed in seeds:
        sc = make_scene(steps, seed, "mixed")
        q = w["conf"] * sc["conf"][0] + w["contrast"] * sc["contrast"][0] - w["blur"] * np.minimum(sc["blur"][0] / 4, 1)
        np.add.at(S, (speed_bin(sc["ctx"]), bright_bin(sc["ctx"])), q)
        np.add.at(C, (speed_bin(sc["ctx"]), bright_bin(sc["ctx"])), 1)
        total, n = total + q.sum(0), n + len(q)
    mean = S / np.maximum(C, 1)[..., None]
    mean[C == 0] = total / n                                                    # görülmemiş durum: genel ortalama
    return dict(best_fixed=int(np.argmax(np.where(SAFE_ARMS, total, -np.inf))),
                table=mean.argmax(-1), table_cool=np.where(SAFE_ARMS, mean, -np.inf).argmax(-1))


def fallback(a, mask):
    """Kalkan kolu yasaklarsa: aynı pozlama/gain, LED kapalı."""
    if mask is None or mask[a]:
        return int(a)
    e, g, _ = ARMS[a]
    return ARMS.index((e, g, LEDS[0]))


class FixedAgent:
    """En iyi SABİT ayar: kalibrasyon sahnelerinde ortalama ödülü en yüksek güvenli (LED ≤ düşük) kol."""
    name = "En iyi sabit ayar"
    def __init__(self, seed, calib): self.a = calib["best_fixed"]
    def act(self, x, mask=None): return fallback(self.a, mask)
    def update(self, *args): pass


class TableAgent:
    """Kalibre kural tablosu (güçlü sezgisel baseline, strobe kullanır): (bant hızı, parlaklık) -> kalibrasyonda en iyi kol.
    Termal kural: LED sürücüsü 60 °C üstündeyse sadece güvenli (LED ≤ düşük) kollardan seçer."""
    name = "Kalibre kural tablosu"
    def __init__(self, seed, calib): self.c = calib
    def act(self, x, mask=None):
        hot = x[6] * 50 + 25 > T_SOFT
        return fallback((self.c["table_cool"] if hot else self.c["table"])[speed_bin(x), bright_bin(x)], mask)
    def update(self, *args): pass


class RuleAEAgent:
    """Klasik otomatik pozlama: ortalama parlaklığı ~120 yap. LED kullanmaz."""
    name = "Kural tabanlı AE"
    def __init__(self, seed): pass
    def act(self, x, mask=None):
        need = 2.0 * 120 / max(x[0] * 255, 1)                                   # prob: 1 ms x 2x ile çekildi
        costs = np.where(ARM_LED_OFF, np.abs(np.log(ARM_EXP * ARM_GAIN / need)), 1e9)
        return pick(-costs, mask)
    def update(self, *args): pass


class LinUCBAgent:
    """Her kol için doğrusal model: ödül ≈ theta_a · x. Seçim: tahmin + belirsizlik bonusu."""
    name = "LinUCB"
    def __init__(self, seed, alpha=0.5):
        d = N_FEAT + 1                                                          # +1: bias
        self.alpha, self.A_inv, self.b = alpha, np.array([np.eye(d)] * N_ARMS), np.zeros((N_ARMS, d))
        self.explore = True
    def act(self, x, mask=None):
        z = np.append(x, 1.0)
        theta = np.einsum("kij,kj->ki", self.A_inv, self.b)
        bonus = self.alpha * np.sqrt(np.einsum("i,kij,j->k", z, self.A_inv, z)) if self.explore else 0.0
        return pick(theta @ z + bonus, mask)
    def update(self, x, a, r, *args):
        z = np.append(x, 1.0)
        Az = self.A_inv[a] @ z
        self.A_inv[a] -= np.outer(Az, Az) / (1 + z @ Az)                        # Sherman-Morrison: A^-1 güncelle
        self.b[a] += r * z


class EnsembleMLP(nn.Module):
    """M bağımsız MLP'yi tek seferde (batch matris çarpımı) çalıştırır: (M, B, d) -> (M, B, 60)."""
    def __init__(self, M, d_in, hidden, d_out):
        super().__init__()
        def layer(i, o):                                                        # nn.Linear ile aynı başlangıç aralığı
            k = 1 / np.sqrt(i)
            return (nn.Parameter((torch.rand(M, i, o) * 2 - 1) * k), nn.Parameter((torch.rand(M, 1, o) * 2 - 1) * k))
        self.W1, self.b1 = layer(d_in, hidden)
        self.W2, self.b2 = layer(hidden, hidden)
        self.W3, self.b3 = layer(hidden, d_out)

    def forward(self, x):
        h = torch.relu(torch.baddbmm(self.b1, x, self.W1))
        h = torch.relu(torch.baddbmm(self.b2, h, self.W2))
        return torch.baddbmm(self.b3, h, self.W3)


class NeuralBanditAgent:
    """5 ağlık ensemble: durum -> 60 kolun ödül tahmini. Seçim (UCB): ortalama + beta * (ağlar arası std).
    Her ağ kendi rastgele mini-batch'inde eğitilir. hidden: gizli katman genişliği (kapasite analizi için)."""
    name = "Neural Bandit"
    def __init__(self, seed, n_nets=5, hidden=64, beta=0.6, lr=3e-3, warmup=150, batch=64, cap=50000):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.M, self.beta, self.warmup, self.batch, self.cap = n_nets, beta, warmup, batch, cap
        self.net = EnsembleMLP(n_nets, N_FEAT, hidden, N_ARMS)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.X, self.A, self.R, self.n = np.zeros((cap, N_FEAT), np.float32), np.zeros(cap, np.int64), np.zeros(cap, np.float32), 0
        self.explore = True

    def act(self, x, mask=None):
        if self.explore and self.n < self.warmup:                               # başta rastgele keşif
            return random_arm(self.rng, mask)
        with torch.no_grad():
            q = self.net(torch.as_tensor(x, dtype=torch.float32).view(1, 1, -1).repeat(self.M, 1, 1)).squeeze(1)  # (5, 60)
            score = q.mean(0) + self.beta * q.std(0) if self.explore else q.mean(0)
        return pick(score.numpy(), mask)

    def update(self, x, a, r, *args):
        i = self.n % self.cap
        self.X[i], self.A[i], self.R[i] = x, a, r
        self.n += 1
        if self.n < self.batch:
            return
        idx = self.rng.integers(0, min(self.n, self.cap), (self.M, self.batch))   # her ağa ayrı örnekler
        xb, ab, rb = (torch.from_numpy(v[idx]) for v in (self.X, self.A, self.R))
        pred = self.net(xb).gather(2, ab.unsqueeze(2)).squeeze(2)                 # sadece seçilen kolun tahmini
        loss = ((pred - rb) ** 2).mean(1).sum()                                   # her ağın kendi MSE'si
        self.opt.zero_grad(); loss.backward(); self.opt.step()


class DoubleDQNAgent:
    """Double DQN: Q(durum, kol) = şimdiki ödül + gamma * gelecekteki ödüller. Bandit'ten farkı eylemin SONRAKİ
    duruma etkisini (LED ısınması) de öğrenmesi. gamma=0 -> bandit ile aynı problem.
    'Double': hedefte kolu çevrimiçi ağ seçer, değerini hedef ağ verir. Keşif: epsilon-greedy (1 -> 0.02).
    gamma=0.5: geliştirme tohumlarında seçildi, ayrı tohumlarda doğrulandı (ufuk analizine bakınız)."""
    name = "Double DQN"
    def __init__(self, seed, gamma=0.5, lr=1e-3, batch=64, warmup=200, eps_steps=1000, eps_end=0.02, tau=0.01, cap=50000):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.gamma, self.batch, self.warmup, self.tau, self.eps_steps, self.eps_end, self.cap = \
            gamma, batch, warmup, tau, eps_steps, eps_end, cap
        make = lambda: nn.Sequential(nn.Linear(N_FEAT, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, N_ARMS))
        self.q, self.q_target = make(), make()                                  # çevrimiçi ağ + yavaş güncellenen hedef ağ
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = dict(x=np.zeros((cap, N_FEAT), np.float32), a=np.zeros(cap, np.int64), r=np.zeros(cap, np.float32),
                        x2=np.zeros((cap, N_FEAT), np.float32), m2=np.ones((cap, N_ARMS), bool))
        self.n, self.steps = 0, 0
        self.explore = True

    def act(self, x, mask=None):
        self.steps += 1
        if self.explore and (self.n < self.warmup or self.rng.random() < max(self.eps_end, 1 - self.steps / self.eps_steps)):
            return random_arm(self.rng, mask)
        with torch.no_grad():
            return pick(self.q(torch.as_tensor(x, dtype=torch.float32)).numpy(), mask)

    def update(self, x, a, r, x_next=None, mask_next=None):
        i, b = self.n % self.cap, self.buf
        b["x"][i], b["a"][i], b["r"][i] = x, a, r
        b["x2"][i] = x if x_next is None else x_next
        b["m2"][i] = True if mask_next is None else mask_next
        self.n += 1
        if self.n < self.batch:
            return
        idx = self.rng.integers(0, min(self.n, self.cap), self.batch)
        X, A, R, X2, M2 = (torch.from_numpy(b[k][idx]) for k in ("x", "a", "r", "x2", "m2"))
        with torch.no_grad():
            a_star = self.q(X2).masked_fill(~M2, -1e9).argmax(1, keepdim=True)   # 1) en iyi kolu çevrimiçi ağ seçer
            target = R + self.gamma * self.q_target(X2).gather(1, a_star).squeeze(1)   # 2) değerini hedef ağ verir
        loss = F.smooth_l1_loss(self.q(X).gather(1, A.unsqueeze(1)).squeeze(1), target)
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():                                                    # hedef ağı yavaşça yaklaştır
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)


class DiscreteSACAgent:
    """Soft Actor-Critic, AYRIK eylem sürümü (Christodoulou 2019). Eylem uzayı 60 ayrık kol olduğundan sürekli SAC'ın
    yeniden-parametreleme hilesi gerekmez: politikanın 60 kol üzerindeki olasılıkları açıkça hesaplanır.
      * Aktör pi(a|s): softmax politika. Amaç: E[Q] + alpha * entropi (maksimum entropili RL).
      * İki eleştirmen Q1, Q2 + yavaş hedef ağlar; hedefte min(Q1, Q2) -> aşırı iyimser tahmini azaltır.
      * alpha (sıcaklık) otomatik ayarlanır: politika entropisi hedef entropiye çekilir. Hedef entropi
        h_start -> h_end (log 60'ın oranı) arasında azaltılır: başta geniş keşif, sonra kararlı politika.
      * Keşif: politikadan örnekleme (epsilon yok). Test modunda en olası kol seçilir.
      * Kalkan: yasak kollar politikada maskelenir (olasılık 0), hem seçimde hem hedef/aktör kaybında.
    DQN ile aynı gamma (0.5), ağ boyutu ve ısınma süresi (adil karşılaştırma)."""
    name = "SAC (ayrık)"
    def __init__(self, seed, gamma=0.5, lr=1e-3, lr_alpha=1e-3, batch=64, warmup=200, tau=0.01, cap=50000,
                 h_start=0.9, h_end=0.1, h_steps=1500, alpha0=0.1):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.gamma, self.batch, self.warmup, self.tau, self.cap = gamma, batch, warmup, tau, cap
        self.h_start, self.h_end, self.h_steps = h_start, h_end, h_steps
        make = lambda: nn.Sequential(nn.Linear(N_FEAT, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, N_ARMS))
        self.actor, self.q1, self.q2, self.q1_t, self.q2_t = make(), make(), make(), make(), make()
        self.q1_t.load_state_dict(self.q1.state_dict()); self.q2_t.load_state_dict(self.q2.state_dict())
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=lr)
        self.log_alpha = torch.tensor(np.log(alpha0), dtype=torch.float32, requires_grad=True)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr_alpha)
        self.buf = dict(x=np.zeros((cap, N_FEAT), np.float32), a=np.zeros(cap, np.int64), r=np.zeros(cap, np.float32),
                        x2=np.zeros((cap, N_FEAT), np.float32), m=np.ones((cap, N_ARMS), bool), m2=np.ones((cap, N_ARMS), bool))
        self.n, self.last_mask = 0, None
        self.explore = True

    @staticmethod
    def _policy(logits, mask):
        """Maskeli softmax: yasak kolların olasılığı 0. (-1e9 kullanılır; -inf, 0*-inf = NaN üretir.)"""
        logits = logits.masked_fill(~mask, -1e9)
        return F.softmax(logits, -1), F.log_softmax(logits, -1)

    def target_entropy(self):
        frac = self.h_start + (self.h_end - self.h_start) * min(1.0, self.n / self.h_steps)
        return frac * np.log(N_ARMS)

    def act(self, x, mask=None):
        self.last_mask = mask
        if self.explore and self.n < self.warmup:
            return random_arm(self.rng, mask)
        with torch.no_grad():
            m = torch.ones(N_ARMS, dtype=torch.bool) if mask is None else torch.as_tensor(mask)
            p, _ = self._policy(self.actor(torch.as_tensor(x, dtype=torch.float32)), m)
        p = p.numpy().astype(float)
        if not self.explore:
            return pick(p, mask)
        return int(self.rng.choice(N_ARMS, p=p / p.sum()))                      # politikadan örnekle

    def update(self, x, a, r, x_next=None, mask_next=None):
        i, b = self.n % self.cap, self.buf
        b["x"][i], b["a"][i], b["r"][i] = x, a, r
        b["x2"][i] = x if x_next is None else x_next
        b["m"][i] = True if self.last_mask is None else self.last_mask
        b["m2"][i] = True if mask_next is None else mask_next
        self.n += 1
        if self.n < self.batch:
            return
        idx = self.rng.integers(0, min(self.n, self.cap), self.batch)
        X, A, R, X2, M, M2 = (torch.from_numpy(b[k][idx]) for k in ("x", "a", "r", "x2", "m", "m2"))
        alpha = self.log_alpha.exp().detach()

        # 1) Eleştirmenler: hedef = r + gamma * sum_a' pi(a'|s') [min Q_hedef(s',a') - alpha log pi(a'|s')]
        with torch.no_grad():
            p2, logp2 = self._policy(self.actor(X2), M2)
            q_next = torch.min(self.q1_t(X2), self.q2_t(X2))
            target = R + self.gamma * (p2 * (q_next - alpha * logp2)).sum(1)
        q1 = self.q1(X).gather(1, A.unsqueeze(1)).squeeze(1)
        q2 = self.q2(X).gather(1, A.unsqueeze(1)).squeeze(1)
        loss_q = F.smooth_l1_loss(q1, target) + F.smooth_l1_loss(q2, target)
        self.opt_q.zero_grad(); loss_q.backward()
        nn.utils.clip_grad_norm_([*self.q1.parameters(), *self.q2.parameters()], 10.0)
        self.opt_q.step()

        # 2) Aktör: sum_a pi(a|s) [alpha log pi(a|s) - min Q(s,a)] en aza indirilir
        p, logp = self._policy(self.actor(X), M)
        with torch.no_grad():
            q_min = torch.min(self.q1(X), self.q2(X))
        loss_actor = (p * (alpha * logp - q_min)).sum(1).mean()
        self.opt_actor.zero_grad(); loss_actor.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_actor.step()

        # 3) Sıcaklık: entropi hedefin üstündeyse alpha azalır, altındaysa artar
        entropy = -(p * logp).sum(1).detach().mean()
        loss_alpha = self.log_alpha * (entropy - self.target_entropy())
        self.opt_alpha.zero_grad(); loss_alpha.backward(); self.opt_alpha.step()

        with torch.no_grad():                                                    # hedef ağları yavaşça yaklaştır
            for net, net_t in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p_, pt in zip(net.parameters(), net_t.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p_)


class MaskedAgent:
    """Ablation: bazı durum özelliklerini sıfırlayarak ajanın o bilgiyi görmesini engeller."""
    def __init__(self, agent, drop):
        self.agent, self.mask = agent, np.ones(N_FEAT)
        self.mask[drop] = 0.0
        self.name = agent.name
    def act(self, x, mask=None): return self.agent.act(x * self.mask, mask)
    def update(self, x, a, r, x2=None, m2=None):
        self.agent.update(x * self.mask, a, r, None if x2 is None else x2 * self.mask, m2)


AGENTS = {"random": RandomAgent, "fixed": FixedAgent, "rule": RuleAEAgent, "table": TableAgent,
          "linucb": LinUCBAgent, "neural": NeuralBanditAgent, "dqn": DoubleDQNAgent, "sac": DiscreteSACAgent}
ORDER = ["random", "fixed", "rule", "table", "linucb", "neural", "dqn", "sac",
         "linucb+K", "neural+K", "dqn+K", "sac+K"]                      # +K = kalkanlı
BASELINES = ("random", "fixed", "rule", "table")
TORCH_AGENTS = ("neural", "dqn", "sac")
NEEDS_CALIB = ("fixed", "table")


def base(label): return label.replace("+K", "")
def shielded(label): return label.endswith("+K")
def name(label): return AGENTS[base(label)].name + (" + kalkan" if shielded(label) else "")


# ============================================================
# 5) KOŞU + METRİKLER
# ============================================================
def run(agent, env, n_steps, shield=False, learn=True, delay=0):
    """Bir ajanı bir sahnede çalıştır.
    shield=True : sıcaklığı 70 °C üstüne çıkaracak kollar seçilemez.
    learn=False : test modu, ajan güncellenmez (politika dondurulmuş).
    delay=1     : kamera gecikmesi; bu karede bir ÖNCEKİ kararın ayarı geçerlidir (sadece testte kullanılır)."""
    log = {k: np.zeros(n_steps) for k in ["reward", "best", "conf", "sat", "blur", "rms", "lap", "temp", "viol", "arm", "act_ms"]}
    x = env.observe()                                    # 1) durumu gör
    mask = env.safe_mask() if shield else None
    pending = None
    for t in range(n_steps):
        t0 = time.perf_counter()
        a = agent.act(x, mask)                           # 2) kolu seç
        log["act_ms"][t] = (time.perf_counter() - t0) * 1000             # karar süresi (ms)
        if delay:                                        # gecikme: önceki kararın ayarı uygulanır
            a, pending = (a if pending is None else pending), a
            if mask is not None and not mask[a]:
                a = fallback(a, mask)                    # sürücü tarafı güvenlik kilidi
        r, info = env.step(a)                            # 3) ödülü al
        last = t + 1 == n_steps
        x2 = x if last else env.observe()                # 4) sonraki durum (DQN/SAC için gerekli)
        mask2 = env.safe_mask() if (shield and not last) else None
        if learn:
            agent.update(x, a, r, x2, mask2)             # 5) öğren
        log["arm"][t] = a
        for k, v in info.items():                        # info["reward"]: gürültüsüz beklenen ödül
            log[k][t] = v
        x, mask = x2, mask2
    return log


def metrics(log, tail=0.25):
    """Son %25 adım ortalamaları (öğrenme bittikten sonraki performans); ihlal ve kümülatif regret tüm koşu.
    regret = oracle - ödül (oracle termal kısıtsız üst sınır olduğundan sıfıra inmez)."""
    n = len(log["reward"]); s = int(n * (1 - tail)); gap = log["best"] - log["reward"]
    return dict(odul=log["reward"][s:].mean(), oracle=log["best"][s:].mean(), guven=log["conf"][s:].mean(),
                kontrast=log["rms"][s:].mean(), laplacian=log["lap"][s:].mean(),
                sat=log["sat"][s:].mean(), blur=log["blur"][s:].mean(), ihlal=log["viol"].mean(),
                regret=gap.sum(), regret_son=gap[s:].mean(),
                karar_ms=np.median(log["act_ms"]), karar_ms_p99=np.percentile(log["act_ms"], 99))


def material_metrics(log, metal, tail=0.25):
    """Aynı koşudaki metal ve mat plastik kareleri için ayrı görüntü kalitesi metrikleri."""
    n = len(log["reward"]); s = int(n * (1 - tail)); m, out = np.asarray(metal[s:n], bool), {}
    for flag, lab in ((True, "metal"), (False, "plastik")):
        if (m == flag).any():
            for src, key in (("reward", "odul"), ("conf", "guven"), ("sat", "sat"), ("rms", "kontrast"), ("lap", "laplacian"), ("blur", "blur")):
                out[f"{key}_{lab}"] = log[src][s:][m == flag].mean()
    return out


# ============================================================
# 6) DENEY TASARIMI
# ============================================================
SCENARIOS = ["mixed", "daylight_jump", "metal", "plastic", "fast"]
SCEN_TR = {"mixed": "Karışık", "daylight_jump": "Ani ışık değişimi", "metal": "Sadece metal",
           "plastic": "Sadece mat plastik", "fast": "Hızlı bant"}
PRESETS = {"quick": dict(seeds=3, steps=800, aux=2, eval_steps=300, scenarios=["mixed", "plastic"]),
           "full": dict(seeds=20, steps=3000, aux=10, eval_steps=1000, scenarios=SCENARIOS)}
DEFAULT_OFFSET = 100            # nihai değerlendirme tohumları i = 100.. (geliştirmede 0-29 kullanıldı)

# TEST koşulları: (sahne türü, kamera gecikmesi). Karışık'ta eğitilen politikalar dondurularak çalıştırılır.
TEST_CONDS = {"aynı dağılım (yeni sahneler)": ("mixed", 0), "aşırı loş/parlak ışık": ("test_light", 0),
              "yeni yansıtıcılıklar": ("test_reflect", 0), "1 kare kamera gecikmesi": ("mixed", 1)}

# Ek analizler
GAMMAS, GAMMA_AGENTS, GAMMA_SCENARIOS = (0.0, 0.5, 0.9, 0.97), ("dqn", "sac"), ("mixed", "plastic")
DEFAULT_GAMMA = 0.5
NOISE_LEVELS, NOISE_AGENTS = (NOISE0, 0.1, 0.2), ("linucb", "neural", "dqn", "sac")
W0 = DEFAULT_W
WEIGHT_SETS = {"varsayılan": W0, "termal x0.5": {**W0, "thermal": 0.5}, "termal x2": {**W0, "thermal": 2.0},
               "bulanıklık x3": {**W0, "blur": 0.9}, "kontrast=0": {**W0, "contrast": 0.0}}
WEIGHT_AGENTS = ("rule", "linucb", "neural", "sac")
# durum: 0 ort, 1 std, 2 p95, 3 sat, 4 karanlık, 5 gradient, 6 LED sıcaklığı, 7 bant hızı
ABLATIONS = {"tüm özellikler": [], "histogram/parlaklık yok": [0, 1, 2, 3, 4], "gradient yok": [5],
             "LED sıcaklığı yok": [6], "bant hızı yok": [7], "p95 yok (metal ipucu)": [2]}
ABL_AGENTS = ("linucb", "neural", "sac")
CAP_TAG = "gizli=128"


def analysis_runs(agents):
    """{(grup, senaryo): koşu listesi}. Her (grup, senaryo, tohum) ayrı bir iş olur (paralellik için)."""
    has = lambda ks: [k for k in ks if k in agents]
    out = {}
    for sc in GAMMA_SCENARIOS:
        out[("gamma", sc)] = [dict(group="gamma", agent=k, tag=f"gamma={g}", kwargs=dict(gamma=g))
                              for k in has(GAMMA_AGENTS) for g in GAMMAS]
        if "neural" in agents:
            out[("capacity", sc)] = [dict(group="capacity", agent="neural", tag=CAP_TAG, kwargs=dict(hidden=128))]
    out[("ablation", "mixed")] = [dict(group="ablation", agent=k, tag=t, drop=d) for k in has(ABL_AGENTS) for t, d in ABLATIONS.items()]
    out[("weights", "mixed")] = [dict(group="weights", agent=k, tag=t, weights=w)
                                 for t, w in WEIGHT_SETS.items() for k in ["random", *has(WEIGHT_AGENTS)]]
    out[("noise", "mixed")] = [dict(group="noise", agent=k, tag=f"sigma={s}", noise=s)
                               for s in NOISE_LEVELS[1:] for k in has(NOISE_AGENTS)]   # sigma=0.03 = ana deney
    return {k: v for k, v in out.items() if v}


CODE_HASH = hashlib.sha1(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:12]


def job_key(job):
    spec = (CODE_HASH, job["scenario"], job["seed"], job["steps"], job["eval_steps"],
            tuple((r["group"], r["agent"], r.get("tag", ""), bool(r.get("test"))) for r in job["runs"]))
    return hashlib.sha1(repr(spec).encode()).hexdigest()[:20]


def run_job(job):
    """Bir (senaryo, tohum, grup) için: sahneyi bir kez kur, istenen tüm ajan koşularını çalıştır. Sonucu önbelleğe yaz."""
    path = os.path.join(job["cache"], job_key(job) + ".pkl") if job["cache"] else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f), True
    scenario, seed = job["scenario"], job["seed"]
    sc = make_scene(job["steps"], 1000 + seed, scenario)
    tests, out = {}, []                                  # test sahneleri gerektiğinde bir kez kurulur
    for r in job["runs"]:
        agent = AGENTS[base(r["agent"])](seed, **r.get("kwargs", {}))
        if r.get("drop"):
            agent = MaskedAgent(agent, r["drop"])
        log = run(agent, Env(sc, r.get("weights"), r.get("noise", NOISE0)), job["steps"], shield=shielded(r["agent"]))
        m = metrics(log)
        rec = dict(scenario=scenario, seed=seed, group=r["group"], agent=r["agent"], tag=r.get("tag", ""), metrics=m)
        if r["group"] == "main":                         # grafikler için gereken zaman serileri
            m.update(material_metrics(log, sc["metal"]))
            rec["log"] = {k: log[k].astype(np.float32) for k in ("reward", "best", "arm", "temp")}
            rec["log"].update(light=sc["light"].astype(np.float32), speed=sc["speed"].astype(np.float32), metal=sc["metal"])
        out.append(rec)
        if r.get("test"):                                # EĞİTİM/TEST AYRIMI: dondurulmuş politika, görülmemiş sahneler
            agent.explore = False
            for cond, (kind, delay) in TEST_CONDS.items():
                if kind not in tests:
                    tests[kind] = make_scene(job["eval_steps"], 5000 + seed, kind)
                tlog = run(agent, Env(tests[kind]), job["eval_steps"], shield=shielded(r["agent"]), learn=False, delay=delay)
                tm = metrics(tlog, tail=1.0)
                tm.update(material_metrics(tlog, tests[kind]["metal"], tail=1.0))
                out.append(dict(scenario=scenario, seed=seed, group="test", agent=r["agent"], tag=cond, metrics=tm))
    if path:                                             # atomik yazma: yarıda kalan dosya önbelleği bozmasın
        with open(path + ".tmp", "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)
    return out, False


def _init_worker():
    torch.set_num_threads(1)                             # süreç başına tek iş parçacığı


def job_cost(job):
    c = sum(4 if base(r["agent"]) in TORCH_AGENTS else 1 for r in job["runs"])
    return c * job["steps"] + sum(4 * 4 * job["eval_steps"] for r in job["runs"] if r.get("test"))


def run_all(jobs, workers):
    jobs = sorted(jobs, key=lambda j: -job_cost(j))      # ağır işleri öne al (iş yükü dengesi)
    print(f"{len(jobs)} iş, {sum(len(j['runs']) for j in jobs)} ajan koşusu, {workers} işçi", flush=True)
    t0, results, state = time.time(), [], dict(n=0, cached=0)

    def collect_one(res):
        recs, cached = res
        results.extend(recs)
        state["n"] += 1; state["cached"] += cached
        el, n = time.time() - t0, state["n"]
        fresh = max(n - state["cached"], 1)
        rem = el / fresh * (len(jobs) - n) if n > state["cached"] else float("nan")
        print(f"  iş {n}/{len(jobs)} (önbellekten {state['cached']})  geçen {el / 60:.1f} dk, tahmini kalan {rem / 60:.1f} dk", flush=True)

    if workers <= 1:
        _init_worker()
        for j in jobs:
            collect_one(run_job(j))
    else:
        with multiprocessing.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            for res in pool.imap_unordered(run_job, jobs):
                collect_one(res)
    return results


# ============================================================
# 7) İSTATİSTİK + TABLOLAR
# ============================================================
_rng = np.random.default_rng(0)


def ci95(x, n_boot=3000):
    """Ortalama ve bootstrap %95 güven aralığı."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), x.mean(), x.mean()
    m = x[_rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def paired(a, b, n_boot=5000):
    """Aynı tohumlarda eşleştirilmiş fark (a-b): ortalama, %95 GA, bootstrap p."""
    d = np.asarray(a) - np.asarray(b)
    m = d[_rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return d.mean(), *np.percentile(m, [2.5, 97.5]), min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))


def holm(pvals):
    """Holm-Bonferroni: çoklu karşılaştırma için düzeltilmiş p değerleri."""
    p = np.asarray(pvals, float); adj, run_max = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run_max = max(run_max, min(1.0, (len(p) - rank) * p[i])); adj[i] = run_max
    return adj


def fmt_p(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
def fmt(m, lo, hi, d=3): return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
def vals(rs, key): return np.array([r["metrics"][key] for r in rs])
def present(d): return [k for k in ORDER if k in d]


def collect(recs, **filt):
    """Filtreye uyan kayıtlar -> {ajan: [kayıtlar]} (tohum sırasına göre)."""
    out = {}
    for r in recs:
        if all(r.get(k) == v for k, v in filt.items()):
            out.setdefault(r["agent"], []).append(r)
    return {k: sorted(v, key=lambda r: r["seed"]) for k, v in out.items()}


def sel(recs, **filt):
    """Filtreye uyan kayıtlar (tek liste, tohum sırasına göre)."""
    return sorted([r for r in recs if all(r.get(k) == v for k, v in filt.items())], key=lambda r: r["seed"])


def on_seeds(rs, seeds): return [r for r in rs if r["seed"] in seeds]
def aligned(a, b): return bool(a) and [r["seed"] for r in a] == [r["seed"] for r in b]


def md_table(header, rows):
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + \
        "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n"


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))         # tüm satırlardaki sütunların birleşimi
        w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)


def summary_row(rs, keys=("odul", "guven", "sat", "blur", "ihlal", "regret"), **info):
    row = dict(info, n_tohum=len(rs))
    for key in keys:
        row[key], row[key + "_lo"], row[key + "_hi"] = ci95(vals(rs, key))
    return row


# Önceden belirlenmiş BİRİNCİL hipotezler (kendi Holm ailesi) ve ikincil karşılaştırmalar
PRIMARY = [("neural", "table"), ("neural", "rule"), ("neural+K", "neural"), ("sac", "dqn"), ("sac", "neural")]
SECONDARY = [("neural", "linucb"), ("linucb", "table"), ("table", "rule"), ("dqn", "neural"), ("dqn", "table"),
             ("sac", "table"), ("linucb+K", "linucb"), ("dqn+K", "dqn"), ("sac+K", "sac"), ("neural+K", "table")]
TEST_PAIRS = [("neural", "table"), ("neural+K", "table"), ("sac", "table"), ("sac+K", "table"), ("neural", "rule"),
              ("dqn", "neural"), ("sac", "dqn"), ("sac", "neural")]


def paired_block(tests, title, md, rows, md_metrics=("odul", "ihlal"), note=""):
    """tests: [(etiket sütunları dict, metrik, a_değerleri, b_değerleri)] -> Holm düzeltmesi (metrik başına) + tablo."""
    out = []
    for info, key, a, b in tests:
        m, lo, hi, p = paired(a, b)
        out.append(dict(**info, metrik=key, fark=m, lo=lo, hi=hi, p=p))
    for key in {r["metrik"] for r in out}:                       # Holm: her metrik ailesi içinde
        fam = [r for r in out if r["metrik"] == key]
        for r, ph in zip(fam, holm([r["p"] for r in fam])):
            r["p_holm"] = ph
    for r in out:
        r["aile"] = title
    rows.extend(out)
    skip = ("metrik", "fark", "lo", "hi", "p", "p_holm", "aile")
    mdrows = [[*[str(v) for k, v in r.items() if k not in skip], r["metrik"],
               fmt(r["fark"], r["lo"], r["hi"]), fmt_p(r["p"]), fmt_p(r["p_holm"]),
               "anlamlı" if r["p_holm"] < 0.05 else "anlamlı değil"] for r in out if r["metrik"] in md_metrics]
    if mdrows:
        head = [k for k in out[0] if k not in skip]
        md.append(f"## {title}\n\n{note}" + md_table([*head, "Metrik", "Fark [%95 GA]", "p", "p (Holm)", "Sonuç (Holm < 0.05)"], mdrows))


def main_tables(recs, scenarios, out, md, prow):
    rows, mdrows = [], []
    for sc in scenarios:
        d = collect(recs, group="main", scenario=sc)
        if not d:
            continue
        mdrows.append([SCEN_TR[sc], "*Oracle (termal kısıtsız üst sınır)*", f"{vals(next(iter(d.values())), 'oracle').mean():.3f}",
                       "", "", "", "", "", "", "0"])
        for k in present(d):
            row = summary_row(d[k], ("odul", "guven", "kontrast", "laplacian", "sat", "blur", "ihlal", "regret"),
                              senaryo=SCEN_TR[sc], ajan=name(k))
            rows.append(row)
            mdrows.append([SCEN_TR[sc], name(k), fmt(row["odul"], row["odul_lo"], row["odul_hi"]), f"{row['guven']:.3f}",
                           f"{row['kontrast']:.3f}", f"{row['laplacian']:.0f}", f"{row['sat']:.3f}", f"{row['blur']:.2f}",
                           f"{row['ihlal']:.3f}", f"{row['regret']:.0f}"])
    save_csv(f"{out}/ana_sonuclar.csv", rows)
    md.append("## Ana sonuçlar - çevrimiçi öğrenme (ortalama [%95 bootstrap GA]; son %25 adım; ihlal ve regret tüm koşu)\n\n" +
              "Kontrast = RMS kontrast (σ/μ); Keskinlik = Laplacian varyansı (gürültüsüz görüntü); ikisi de ödülden ayrı raporlanır.\n\n" +
              md_table(["Senaryo", "Ajan", "Ödül", "Güven", "Kontrast (RMS)", "Keskinlik (Lap. var.)", "Saturasyon",
                        "Bulanıklık (px)", "Termal ihlal", "Regret"], mdrows))

    # malzemeye göre görüntü kalitesi (Karışık senaryo: metalde parlama, plastikte düşük kontrast ayrı görünür)
    d = collect(recs, group="main", scenario="mixed")
    if d and "sat_metal" in next(iter(d.values()))[0]["metrics"]:
        mrows, mdm = [], []
        for k in present(d):
            for lab in ("metal", "plastik"):
                row = {"ajan": name(k), "malzeme": lab}
                for key in ("odul", "guven", "kontrast", "laplacian", "sat", "blur"):
                    row[key] = vals(d[k], f"{key}_{lab}").mean()
                mrows.append(row)
                mdm.append([name(k), lab, f"{row['odul']:.3f}", f"{row['guven']:.3f}", f"{row['kontrast']:.3f}",
                            f"{row['laplacian']:.0f}", f"{row['sat']:.3f}", f"{row['blur']:.2f}"])
        save_csv(f"{out}/malzeme_kirilimi.csv", mrows)
        md.append("## Malzemeye göre görüntü kalitesi (Karışık senaryo, son %25 adım, tohum ortalaması)\n\n" +
                  md_table(["Ajan", "Malzeme", "Ödül", "Güven", "Kontrast (RMS)", "Keskinlik (Lap. var.)", "Saturasyon", "Bulanıklık (px)"], mdm))

    notes = {"Birincil": "Bu koşudan ÖNCE belirlenen hipotezler: H1 Neural Bandit - kalibre tablo, H2 Neural Bandit - klasik AE, "
                         "H3 kalkanın etkisi (ihlal azalmalı, ödül düşmemeli), H4 SAC - DQN, H5 SAC - Neural Bandit.\n\n"}
    for title, pairs in (("Birincil hipotezler (önceden belirlenmiş; kendi Holm ailesi)", PRIMARY),
                         ("İkincil karşılaştırmalar (ayrı Holm ailesi)", SECONDARY)):
        tests = []
        for sc in scenarios:
            d = collect(recs, group="main", scenario=sc)
            tests += [({"Senaryo": SCEN_TR[sc], "Karşılaştırma": f"{name(a)} - {name(b)}"}, key, vals(d[a], key), vals(d[b], key))
                      for a, b in pairs if a in d and b in d for key in ("odul", "ihlal", "blur", "regret")]
        if tests:
            paired_block(tests, f"{title} - çevrimiçi öğrenme, fark = a - b", md, prow, note=notes.get(title.split()[0], ""))


def test_tables(recs, out, md, prow):
    T = [r for r in recs if r["group"] == "test"]
    if not T:
        return
    trows, mdt, tests = [], [], []
    for cond in TEST_CONDS:
        d = collect(T, tag=cond)
        for k in present(d):
            row = summary_row(d[k], ("odul", "guven", "kontrast", "laplacian", "sat", "blur", "ihlal", "karar_ms", "karar_ms_p99"),
                              test=cond, ajan=name(k))
            trows.append(row)
            mdt.append([cond, name(k), fmt(row["odul"], row["odul_lo"], row["odul_hi"]), f"{row['guven']:.3f}",
                        f"{row['kontrast']:.3f}", f"{row['sat']:.3f}", f"{row['blur']:.2f}", f"{row['ihlal']:.3f}"])
        tests += [({"Test": cond, "Karşılaştırma": f"{name(a)} - {name(b)}"}, key, vals(d[a], key), vals(d[b], key))
                  for a, b in TEST_PAIRS if a in d and b in d for key in ("odul", "ihlal")]
    save_csv(f"{out}/test_sonuclari.csv", trows)
    md.append("## TEST - dondurulmuş politikalar, eğitimde görülmemiş sahneler (Karışık'ta eğitilen ajanlar)\n\n" +
              md_table(["Test koşulu", "Ajan", "Ödül [GA]", "Güven", "Kontrast (RMS)", "Saturasyon", "Bulanıklık (px)", "Termal ihlal"], mdt))
    if tests:
        paired_block(tests, "TEST eşleştirilmiş karşılaştırmaları (ayrı Holm ailesi)", md, prow)
    d = collect(T, tag=list(TEST_CONDS)[0])
    md.append("## Karar süresi (politikanın tek kare için kol seçme süresi, CPU, Python; tohum ortalaması)\n\n"
              "Not: özellik çıkarımı ve kamera/LED sürücüsü gecikmesi dahil değildir; gerçek sistemde ayrıca ölçülmelidir.\n\n" +
              md_table(["Ajan", "Medyan (ms)", "p99 (ms)"],
                       [[name(k), f"{vals(d[k], 'karar_ms').mean():.3f}", f"{vals(d[k], 'karar_ms_p99').mean():.3f}"] for k in present(d)]))


def gamma_tables(recs, out, md, prow):
    """Ufuk analizi: gamma ayarlarının özeti + gamma=0'a göre farklar + senaryo etkileşimi."""
    g = [r for r in recs if r["group"] == "gamma"]
    if not g:
        return
    tags = sorted({r["tag"] for r in g}, key=lambda t: float(t.split("=")[1]))
    rows, mdrows, tests = [], [], []
    for sc in GAMMA_SCENARIOS:
        for k in GAMMA_AGENTS:
            d = {t: sel(g, scenario=sc, agent=k, tag=t) for t in tags}
            d = {t: v for t, v in d.items() if v}
            for t, rs in d.items():
                row = summary_row(rs, senaryo=SCEN_TR[sc], ajan=name(k), ayar=t)
                rows.append(row)
                mdrows.append([SCEN_TR[sc], name(k), t + (" (varsayılan)" if t == f"gamma={DEFAULT_GAMMA}" else ""),
                               fmt(row["odul"], row["odul_lo"], row["odul_hi"]), f"{row['blur']:.2f}", f"{row['ihlal']:.4f}",
                               f"{row['regret']:.0f}"])
            if "gamma=0.0" in d:
                tests += [({"Senaryo": SCEN_TR[sc], "Karşılaştırma": f"{name(k)}: {t} - gamma=0.0"}, key,
                           vals(d[t], key), vals(d["gamma=0.0"], key))
                          for t in tags if t in d and t != "gamma=0.0" and aligned(d[t], d["gamma=0.0"]) for key in ("odul", "ihlal")]
        ref = on_seeds(sel(recs, group="main", scenario=sc, agent="neural"), {r["seed"] for r in g})
        if ref:
            mdrows.append([SCEN_TR[sc], "*Neural Bandit (ana deney, aynı tohumlar)*", "-", fmt(*ci95(vals(ref, "odul"))), "", "", ""])
    save_csv(f"{out}/gamma_analizi.csv", rows)
    md.append("## Ek analiz a) Ufuk (gamma) - DQN ve SAC (son %25 adım; ihlal ve regret tüm koşu)\n\n"
              "gamma=0: ajan sadece anlık ödülü öğrenir (bandit ile aynı problem). gamma büyüdükçe LED ısınmasının sonraki "
              f"adımlara etkisi de hesaba katılır. Ana deneyde gamma={DEFAULT_GAMMA} kullanılır (geliştirmede seçildi ve doğrulandı).\n\n"
              + md_table(["Senaryo", "Ajan", "gamma", "Ödül [GA]", "Bulanıklık", "Termal ihlal", "Regret"], mdrows))
    if tests:
        paired_block(tests, "Ufuk analizi: gamma=0'a göre eşleştirilmiş farklar (ayrı Holm ailesi)", md, prow)
    inter = []                                           # uzun ufkun kazancı senaryoya bağlı mı?
    for k in GAMMA_AGENTS:
        gain = {}
        for sc in GAMMA_SCENARIOS:
            a, b = sel(g, scenario=sc, agent=k, tag="gamma=0.9"), sel(g, scenario=sc, agent=k, tag="gamma=0.0")
            if aligned(a, b):
                gain[sc] = (vals(a, "odul") - vals(b, "odul"), [r["seed"] for r in a])
        if len(gain) == 2 and gain["plastic"][1] == gain["mixed"][1]:
            inter.append(({"Ajan": name(k), "Karşılaştırma": "(0.9 - 0) mat plastik - (0.9 - 0) Karışık"}, "odul",
                          gain["plastic"][0], gain["mixed"][0]))
    if inter:
        paired_block(inter, "Uzun ufkun kazancı senaryoya bağlı mı? (gamma=0.9 ile gamma=0 farkı, mat plastik - Karışık)", md, prow)


def capacity_tables(recs, out, md, prow):
    """Kapasite kontrolü: Neural Bandit gizli=64 (ana) vs gizli=128 vs gamma=0 DQN/SAC (hepsi bandit problemi çözer)."""
    cap = [r for r in recs if r["group"] == "capacity"]
    if not cap:
        return
    rows, mdrows, tests = [], [], []
    for sc in GAMMA_SCENARIOS:
        n128 = sel(cap, scenario=sc)
        if not n128:
            continue
        seeds = {r["seed"] for r in n128}
        n64 = on_seeds(sel(recs, group="main", scenario=sc, agent="neural"), seeds)
        g0 = {k: sel(recs, group="gamma", scenario=sc, agent=k, tag="gamma=0.0") for k in GAMMA_AGENTS}
        for lab, rs in [("Neural Bandit (gizli=64, ana deney)", n64), ("Neural Bandit (gizli=128)", n128),
                        *[(f"{name(k)} gamma=0 (gizli=128)", v) for k, v in g0.items()]]:
            if rs:
                row = summary_row(rs, senaryo=SCEN_TR[sc], ajan=lab)
                rows.append(row)
                mdrows.append([SCEN_TR[sc], lab, fmt(row["odul"], row["odul_lo"], row["odul_hi"]), f"{row['blur']:.2f}", f"{row['ihlal']:.4f}"])
        if aligned(n128, n64):
            tests.append(({"Senaryo": SCEN_TR[sc], "Karşılaştırma": "Neural Bandit: gizli=128 - gizli=64"}, "odul",
                          vals(n128, "odul"), vals(n64, "odul")))
        for k, v in g0.items():
            if aligned(v, n128):
                tests.append(({"Senaryo": SCEN_TR[sc], "Karşılaştırma": f"{name(k)} gamma=0 - Neural Bandit gizli=128"}, "odul",
                              vals(v, "odul"), vals(n128, "odul")))
    save_csv(f"{out}/kapasite_analizi.csv", rows)
    md.append("## Ek analiz b) Kapasite kontrolü\n\nSoru: RL yöntemlerinin üstünlüğü ağ boyutundan mı geliyor? gamma=0 ile DQN/SAC "
              "bandit problemini çözer; Neural Bandit gizli=128 ile aynı kapasiteye getirilir. Fark kalırsa kaynak, kapasite değil "
              "eğitim/keşif biçimidir (hedef ağ, Huber kaybı, epsilon/entropi keşfi).\n\n"
              + md_table(["Senaryo", "Ajan", "Ödül [GA]", "Bulanıklık", "Termal ihlal"], mdrows))
    if tests:
        paired_block(tests, "Kapasite kontrolü: eşleştirilmiş farklar (ayrı Holm ailesi)", md, prow, md_metrics=("odul",))


def noise_tables(recs, out, md, prow):
    """Ödül gürültüsü dayanıklılığı (Karışık): sigma=0.03 ana deneyden (aynı tohumlar), diğerleri ek koşulardan."""
    nz = [r for r in recs if r["group"] == "noise"]
    if not nz:
        return
    seeds = {r["seed"] for r in nz}
    rows, mdrows, tests = [], [], []
    for k in NOISE_AGENTS:
        lv = {f"sigma={NOISE0}": on_seeds(sel(recs, group="main", scenario="mixed", agent=k), seeds),
              **{f"sigma={s}": sel(nz, agent=k, tag=f"sigma={s}") for s in NOISE_LEVELS[1:]}}
        for t, rs in lv.items():
            if rs:
                row = summary_row(rs, ajan=name(k), gurultu=t)
                rows.append(row)
                mdrows.append([name(k), t, fmt(row["odul"], row["odul_lo"], row["odul_hi"]), f"{row['ihlal']:.4f}", f"{row['regret']:.0f}"])
        b0 = lv[f"sigma={NOISE0}"]
        tests += [({"Ajan": name(k), "Karşılaştırma": f"{t} - sigma={NOISE0}"}, "odul", vals(rs, "odul"), vals(b0, "odul"))
                  for t, rs in lv.items() if t != f"sigma={NOISE0}" and aligned(rs, b0)]
    ref = on_seeds(sel(recs, group="main", scenario="mixed", agent="table"), seeds)
    if ref:
        mdrows.append(["*Kalibre kural tablosu (öğrenmez, gürültüden etkilenmez)*", "-", fmt(*ci95(vals(ref, "odul"))), "", ""])
    save_csv(f"{out}/gurultu_analizi.csv", rows)
    md.append("## Ek analiz c) Ödül gürültüsü dayanıklılığı (Karışık; ajanın gördüğü ödüle eklenen gürültünün std'si)\n\n"
              f"Ana deneyde sigma={NOISE0} (ödül ölçeği ≈0.6). Gerçek sistemde güven skoru daha gürültülü olabilir.\n\n"
              + md_table(["Ajan", "Gürültü", "Ödül [GA]", "Termal ihlal", "Regret"], mdrows))
    if tests:
        paired_block(tests, f"Gürültü analizi: sigma={NOISE0}'e göre eşleştirilmiş farklar (ayrı Holm ailesi)", md, prow, md_metrics=("odul",))


def ablation_weight_tables(recs, out, md, prow):
    tests = []
    a = [r for r in recs if r["group"] == "ablation"]
    for k in ABL_AGENTS:
        base_ = sel(a, agent=k, tag="tüm özellikler")
        if base_:
            tests += [({"Analiz": "ablation", "Karşılaştırma": f"{name(k)}: {t} - tüm özellikler"}, key,
                       vals(sel(a, agent=k, tag=t), key), vals(base_, key))
                      for t in ABLATIONS if t != "tüm özellikler" and aligned(sel(a, agent=k, tag=t), base_) for key in ("odul", "ihlal")]
    w = [r for r in recs if r["group"] == "weights"]
    for t in (WEIGHT_SETS if w else []):
        d = collect(w, tag=t)
        tests += [({"Analiz": "ağırlık", "Karşılaştırma": f"{t}: {name(x)} - {name(y)}"}, "odul", vals(d[x], "odul"), vals(d[y], "odul"))
                  for x, y in (("neural", "rule"), ("sac", "rule"), ("linucb", "rule"), ("neural", "linucb")) if x in d and y in d]
    if tests:
        paired_block(tests, "Ablation ve ağırlık analizlerinde eşleştirilmiş testler (ablation: tüm özelliklerle; ağırlık: ajanlar arası)", md, prow)
    rows = []
    for grp, title in [("ablation", "Ek analiz d) Özellik ablation'ı (Karışık)"),
                       ("weights", "Ek analiz e) Ödül ağırlığı duyarlılığı (Karışık; ham ödül ölçekleri ayarlar arasında farklı, fiziksel metriklere de bak)")]:
        groups = {}
        for r in sorted((r for r in recs if r["group"] == grp), key=lambda r: ORDER.index(r["agent"])):
            groups.setdefault((r["tag"], r["agent"]), []).append(r)
        if not groups:
            continue
        mdrows = []
        for (tag, k), rs in groups.items():
            row = summary_row(rs, ("odul", "guven", "sat", "blur", "ihlal"), analiz=grp, ayar=tag, ajan=name(k))
            rows.append(row)
            mdrows.append([tag, name(k), fmt(row["odul"], row["odul_lo"], row["odul_hi"]), f"{row['blur']:.2f}",
                           f"{row['sat']:.3f}", f"{row['ihlal']:.3f}"])
        md.append(f"## {title}\n\n" + md_table(["Ayar", "Ajan", "Ödül [GA]", "Bulanıklık", "Saturasyon", "Termal ihlal"], mdrows))
    save_csv(f"{out}/ablation_agirlik.csv", rows)


def make_tables(recs, scenarios, out, md):
    save_csv(f"{out}/ham_sonuclar.csv", [dict(senaryo=r["scenario"], tohum=r["seed"], grup=r["group"], ajan=r["agent"],
                                             ayar=r["tag"], **r["metrics"]) for r in recs])
    prow = []
    main_tables(recs, scenarios, out, md, prow)
    test_tables(recs, out, md, prow)
    gamma_tables(recs, out, md, prow)
    capacity_tables(recs, out, md, prow)
    noise_tables(recs, out, md, prow)
    ablation_weight_tables(recs, out, md, prow)
    save_csv(f"{out}/karsilastirma.csv", prow)                     # tüm eşleştirilmiş testler (aile sütunuyla)


# ============================================================
# 8) GRAFİKLER
# ============================================================
COLORS = {"random": "#9e9e9e", "fixed": "#8c564b", "rule": "#ff7f0e", "table": "#d62728", "linucb": "#1f77b4",
          "neural": "#2ca02c", "dqn": "#9467bd", "sac": "#e377c2", "linucb+K": "#0b3c78", "neural+K": "#145a14",
          "dqn+K": "#4b2a7a", "sac+K": "#8c2d6b"}
MA = 100                                                 # öğrenme eğrilerinde hareketli ortalama penceresi


def get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    return plt


def moving(x, w=MA): return np.convolve(x, np.ones(w) / w, mode="valid")
def ma_x(n): return np.arange(n) + MA - 1               # pencerenin SON adımı: eğri gerçek adımla hizalı (kayma yok)
def err(res): return [[r[0] - r[1] for r in res], [r[2] - r[0] for r in res]]
def save(plt, path): plt.tight_layout(); plt.savefig(path, dpi=140, bbox_inches="tight"); plt.close()


def grouped_bars(ax, groups, series, getter, hatch_shielded=False, labels=None):
    """groups: x etiketleri; series: seri anahtarları; getter(grup, seri) -> (ort, alt, üst)."""
    w = 0.8 / len(series)
    for i, k in enumerate(series):
        res = [getter(g, k) for g in groups]
        ax.bar(np.arange(len(groups)) + (i - (len(series) - 1) / 2) * w, [r[0] for r in res], w, yerr=err(res), capsize=2,
               color=COLORS.get(k), label=(labels or {}).get(k, name(k) if base(k) in AGENTS else k),
               hatch="//" if (hatch_shielded and shielded(k)) else None, edgecolor="white")
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)


def plot_curves(plt, recs, scenarios, kind, path):
    scs = [s for s in scenarios if collect(recs, group="main", scenario=s)]
    cols, n = 3, len(scs)
    rows_ = int(np.ceil((n + 1) / cols))
    fig, axs = plt.subplots(rows_, cols, figsize=(5 * cols, 3.8 * rows_))
    axs = np.atleast_1d(axs).ravel()
    for ax, sc in zip(axs, scs):
        d = collect(recs, group="main", scenario=sc)
        for k in [k for k in present(d) if not shielded(k)]:          # kalkanlı sürümler grafik 04'te
            Y = np.array([moving(r["log"]["reward"]) if kind == "reward" else np.cumsum(r["log"]["best"] - r["log"]["reward"])
                          for r in d[k]])
            m = Y.mean(0)
            se = 1.96 * Y.std(0, ddof=1) / np.sqrt(len(Y)) if len(Y) > 1 else 0 * m
            xs = ma_x(len(m)) if kind == "reward" else np.arange(len(m))
            bl = k in BASELINES                                        # baseline'lar ince/kesikli, yöntemler kalın
            ax.plot(xs, m, color=COLORS[k], lw=1.0 if bl else 1.9, ls="--" if bl else "-", label=name(k))
            ax.fill_between(xs, m - se, m + se, color=COLORS[k], alpha=.08 if bl else .15)
        if kind == "reward":
            o = np.mean([moving(r["log"]["best"]) for r in d[present(d)[0]]], axis=0)
            ax.plot(ma_x(len(o)), o, "k:", lw=1.2, label="Oracle (termal kısıtsız üst sınır)")
        ax.set(title=SCEN_TR[sc], xlabel="adım", ylabel=f"ödül ({MA} adım ort.)" if kind == "reward" else "kümülatif regret")
    for ax in axs[n:]:
        ax.axis("off")
    h, l = axs[0].get_legend_handles_labels()
    if n < len(axs):
        axs[n].legend(h, l, loc="center", fontsize=9, title="kesikli = baseline, düz = öğrenen yöntem")
    n_seeds = len(next(iter(collect(recs, group="main", scenario=scs[0]).values())))
    fig.suptitle(("Öğrenme eğrileri (gürültüsüz beklenen ödül; x = pencerenin son adımı)" if kind == "reward"
                  else "Kümülatif regret (termal kısıtsız oracle'a göre)")
                 + f" - ortalama ± %95 GA, {n_seeds} tohum; kalkanlı sürümler grafik 04'te")
    save(plt, path)


def plot_main(plt, recs, scenarios, out):
    scenarios = [s for s in scenarios if collect(recs, group="main", scenario=s)]
    if not scenarios:
        return
    plot_curves(plt, recs, scenarios, "reward", f"{out}/01_ogrenme_egrileri.png")
    plot_curves(plt, recs, scenarios, "regret", f"{out}/02_kumulatif_regret.png")
    ks = present(collect(recs, group="main", scenario=scenarios[0]))
    ks_plain = [k for k in ks if not shielded(k)]
    sc_of = {SCEN_TR[s]: s for s in scenarios}

    fig, ax = plt.subplots(figsize=(14, 4.8))                    # 03: senaryoya göre ödül
    grouped_bars(ax, list(sc_of), ks_plain, lambda g, k: ci95(vals(collect(recs, group="main", scenario=sc_of[g])[k], "odul")))
    for i, s_ in enumerate(scenarios):
        o = vals(next(iter(collect(recs, group="main", scenario=s_).values())), "oracle").mean()
        ax.hlines(o, i - 0.45, i + 0.45, colors="k", linestyles=":", label="Oracle (termal kısıtsız)" if i == 0 else None)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.25)
    ax.set(title="Senaryoya göre ödül (son %25 adım, %95 GA)", ylabel="ödül"); ax.legend(ncol=5, fontsize=8, loc="upper left")
    save(plt, f"{out}/03_senaryo_basari.png")

    pairs = [k for k in ("linucb", "neural", "dqn", "sac") if k in ks and k + "+K" in ks]
    if pairs:                                                    # 04: kalkan etkisi
        series = [x for k in pairs for x in (k, k + "+K")]
        fig, axs = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
        for ax, (key, title) in zip(axs, [("odul", "Ödül (son %25)"), ("ihlal", "Termal ihlal oranı (tüm koşu)"), ("blur", "Hareket bulanıklığı (px)")]):
            grouped_bars(ax, list(sc_of), series, lambda g, k, key=key: ci95(vals(collect(recs, group="main", scenario=sc_of[g])[k], key)), True)
            ax.set_title(title)
        axs[0].legend(ncol=4, fontsize=8); fig.suptitle("Güvenlik kalkanının etkisi (taralı = kalkanlı, %95 GA)", y=0.995)
        save(plt, f"{out}/04_kalkan_etkisi.png")

    sc = "mixed" if "mixed" in scenarios else scenarios[0]       # 05: metrik dökümü + tohum dağılımı
    d = collect(recs, group="main", scenario=sc)
    fig, axs = plt.subplots(1, 6, figsize=(26, 4.5))
    for ax, (key, title) in zip(axs, [("odul", "Ödül"), ("guven", "Güven skoru"), ("sat", "Saturasyon oranı"),
                                      ("blur", "Bulanıklık (px)"), ("ihlal", "Termal ihlal oranı")]):
        res = [ci95(vals(d[k], key)) for k in ks]
        ax.bar(range(len(ks)), [r[0] for r in res], yerr=err(res), color=[COLORS[k] for k in ks], capsize=3)
        ax.set_title(title); ax.set_xticks(range(len(ks))); ax.set_xticklabels([name(k) for k in ks], rotation=60, ha="right", fontsize=8)
    axs[5].boxplot([vals(d[k], "odul") for k in ks], showmeans=True)
    axs[5].set_title("Tohumlar arası ödül dağılımı"); axs[5].set_xticks(range(1, len(ks) + 1))
    axs[5].set_xticklabels([name(k) for k in ks], rotation=60, ha="right", fontsize=8)
    fig.suptitle(f"Metrik dökümü - {SCEN_TR[sc]} (%95 GA)")
    save(plt, f"{out}/05_metrik_dokumu.png")


def plot_behavior(plt, recs, scenarios, out):
    """06: tek koşuda ışık/parça değişince ayarlar nasıl değişiyor. 07: öğrenilen politika (tüm tohumlar)."""
    scenarios = [s for s in scenarios if collect(recs, group="main", scenario=s)]
    if not scenarios:
        return
    sc = "mixed" if "mixed" in scenarios else scenarios[0]
    d = collect(recs, group="main", scenario=sc)
    show = [k for k in ("rule", "table", "linucb", "neural", "dqn", "sac") if k in d]
    if not show:
        return
    L0 = d[show[0]][0]["log"]; n = len(L0["reward"]); a0 = max(0, min(1500, n - 400)); sl = slice(a0, a0 + 400); x = np.arange(n)[sl]
    fig, axs = plt.subplots(5, 1, figsize=(12, 12), sharex=True)
    axs[0].plot(x, L0["light"][sl], "k"); axs[0].fill_between(x, 0, L0["light"][sl].max(), where=L0["metal"][sl], color="silver", alpha=.5, label="metal parça")
    axs[0].set(ylabel="ortam ışığı"); axs[0].legend(loc="upper right")
    for i, k in enumerate(show):
        L = d[k][0]["log"]; arm = L["arm"][sl].astype(int)
        axs[1].step(x, ARM_EXP[arm], where="mid", color=COLORS[k], label=name(k), alpha=.85)
        axs[2].step(x, ARM_GAIN[arm], where="mid", color=COLORS[k], alpha=.85)
        axs[3].step(x, ARM_LED[arm] + 0.03 * i, where="mid", color=COLORS[k], alpha=.85)
        axs[4].plot(x, L["temp"][sl], color=COLORS[k])
    axs[1].set_yscale("log"); axs[1].set(ylabel="pozlama (ms)"); axs[1].legend(ncol=3, fontsize=8)
    axs[2].set(ylabel="gain (x)"); axs[3].set(ylabel="LED seviyesi\n(0=kapalı..3=yüksek)")
    axs[4].axhline(T_LIMIT, color="red", ls="--", label="termal sınır"); axs[4].set(ylabel="LED sıcaklığı (°C)", xlabel="adım"); axs[4].legend()
    fig.suptitle(f"Ajan davranışı (tohum {d[show[0]][0]['seed']}, {SCEN_TR[sc]})", y=0.995)
    save(plt, f"{out}/06_davranis_zaman_serisi.png")

    for k in [k for k in ("neural", "sac", "linucb") if k in d][:2]:
        P = {f: np.concatenate([r["log"][f][int(n * .75):] for r in d[k]]) for f in ("arm", "metal", "speed", "light")}
        arm, grp = P["arm"].astype(int), np.digitize(P["light"], np.quantile(P["light"], [1 / 3, 2 / 3]))
        fig, axs = plt.subplots(1, 4, figsize=(20, 4))
        for m_, lab, col in [(True, "metal", "silver"), (False, "mat plastik", "tab:purple")]:
            s_ = P["metal"] == m_
            axs[0].bar(np.arange(4) + (0.2 if m_ else -0.2), [(ARM_LED[arm][s_] == i).mean() if s_.any() else 0 for i in range(4)], 0.4, label=lab, color=col)
        axs[0].set(title="LED seçimi: malzemeye göre", ylabel="seçilme oranı"); axs[0].set_xticks(range(4)); axs[0].set_xticklabels(LED_NAMES); axs[0].legend()
        for i, sp in enumerate([0.3, 0.6, 1.0, 1.2]):
            s_ = np.isclose(P["speed"], sp)
            if s_.any():
                axs[1].bar(np.arange(5) + (i - 1.5) * 0.2, [(ARM_EXP[arm][s_] == e).mean() for e in EXPOSURES], 0.2, label=f"hız {sp} px/ms")
        axs[1].set(title="Pozlama: bant hızına göre"); axs[1].set_xticks(range(5)); axs[1].set_xticklabels([f"{e} ms" for e in EXPOSURES]); axs[1].legend()
        for i, lab in enumerate(["loş", "orta", "parlak"]):
            axs[2].bar(np.arange(3) + (i - 1) * 0.27, [(ARM_GAIN[arm][grp == i] == g).mean() for g in GAINS], 0.27, label=f"ortam {lab}")
            axs[3].bar(np.arange(4) + (i - 1) * 0.27, [(ARM_LED[arm][grp == i] == j).mean() for j in range(4)], 0.27, label=f"ortam {lab}")
        axs[2].set(title="Gain: ortam ışığına göre"); axs[2].set_xticks(range(3)); axs[2].set_xticklabels([f"{g:.0f}x" for g in GAINS]); axs[2].legend()
        axs[3].set(title="LED: ortam ışığına göre"); axs[3].set_xticks(range(4)); axs[3].set_xticklabels(LED_NAMES); axs[3].legend()
        fig.suptitle(f"Öğrenilen politika - {name(k)} ({SCEN_TR[sc]}, son %25 adım, tüm tohumlar)")
        save(plt, f"{out}/07_ogrenilen_politika_{k}.png")


def plot_extras(plt, recs, out):
    """08: ağırlık | 09: ablation | 10: ufuk (gamma) | 13: ödül gürültüsü | 14: kapasite."""
    w = [r for r in recs if r["group"] == "weights"]
    if w:
        ks = [k for k in WEIGHT_AGENTS if any(r["agent"] == k for r in w)]
        tags = list(WEIGHT_SETS)
        def skill(tag, k):                               # 0 = rastgele, 1 = oracle
            d = collect(w, tag=tag)
            return [(a["metrics"]["odul"] - r["metrics"]["odul"]) / (a["metrics"]["oracle"] - r["metrics"]["odul"])
                    for a, r in zip(d[k], d["random"])]
        fig, axs = plt.subplots(1, 3, figsize=(18, 4.5))
        for ax, (title, fn) in zip(axs, [("Beceri skoru (0=rastgele, 1=oracle)", skill),
                                         ("Termal ihlal oranı", lambda t, k: vals(collect(w, tag=t)[k], "ihlal")),
                                         ("Hareket bulanıklığı (px)", lambda t, k: vals(collect(w, tag=t)[k], "blur"))]):
            grouped_bars(ax, tags, ks, lambda g, k, fn=fn: ci95(fn(g, k)))
            ax.set_title(title); ax.tick_params(axis="x", rotation=25); ax.legend(fontsize=8)
        fig.suptitle("Ödül ağırlıklarına duyarlılık (Karışık, %95 GA)")
        save(plt, f"{out}/08_agirlik_duyarliligi.png")

    a = [r for r in recs if r["group"] == "ablation"]
    if a:
        ks = [k for k in ABL_AGENTS if any(r["agent"] == k for r in a)]
        fig, axs = plt.subplots(1, 2, figsize=(18, 4.8))
        for ax, (key, title) in zip(axs, [("odul", "Ödül (son %25)"), ("ihlal", "Termal ihlal oranı")]):
            grouped_bars(ax, list(ABLATIONS), ks, lambda g, k, key=key: ci95(vals(sel(a, agent=k, tag=g), key)))
            ax.set_title(title); ax.tick_params(axis="x", rotation=20); ax.legend()
        fig.suptitle("Durum özelliği ablation'ı (Karışık, %95 GA)")
        save(plt, f"{out}/09_ablation.png")

    g = [r for r in recs if r["group"] == "gamma"]
    if g:
        tags = sorted({r["tag"] for r in g}, key=lambda t: float(t.split("=")[1]))
        scs = [s for s in GAMMA_SCENARIOS if any(r["scenario"] == s for r in g)]
        fig, axs = plt.subplots(len(scs), 3, figsize=(16, 4 * len(scs)), squeeze=False)
        for i, sc in enumerate(scs):
            for j, (key, title) in enumerate([("odul", "Ödül (son %25)"), ("ihlal", "Termal ihlal oranı (tüm koşu)"), ("blur", "Bulanıklık (px)")]):
                ax = axs[i, j]
                ks = [k for k in GAMMA_AGENTS if any(r["agent"] == k and r["scenario"] == sc for r in g)]
                for n_, k in enumerate(ks):
                    ts = [t for t in tags if sel(g, scenario=sc, agent=k, tag=t)]
                    res = [ci95(vals(sel(g, scenario=sc, agent=k, tag=t), key)) for t in ts]
                    xs = np.array([tags.index(t) for t in ts]) + (n_ - (len(ks) - 1) / 2) * 0.08
                    ax.errorbar(xs, [r[0] for r in res], yerr=err(res), marker="o", capsize=3, color=COLORS[k], label=name(k))
                ref = on_seeds(sel(recs, group="main", scenario=sc, agent="neural"), {r["seed"] for r in g})
                if ref:
                    ax.axhline(vals(ref, key).mean(), color=COLORS["neural"], ls="--", lw=1, label="Neural Bandit (ana deney)")
                if f"gamma={DEFAULT_GAMMA}" in tags:
                    ax.axvspan(tags.index(f"gamma={DEFAULT_GAMMA}") - 0.25, tags.index(f"gamma={DEFAULT_GAMMA}") + 0.25, color="gold", alpha=0.15)
                ax.set_xticks(range(len(tags))); ax.set_xticklabels(tags); ax.set_title(f"{SCEN_TR[sc]} - {title}")
        axs[0, 0].legend(fontsize=8)
        fig.suptitle(f"Ufuk (gamma) analizi - DQN ve SAC (%95 GA). Sarı bant: ana deneyde kullanılan gamma={DEFAULT_GAMMA}", y=1.0)
        save(plt, f"{out}/10_gamma_analizi.png")

    nz = [r for r in recs if r["group"] == "noise"]
    if nz:
        seeds = {r["seed"] for r in nz}
        ks = [k for k in NOISE_AGENTS if any(r["agent"] == k for r in nz)]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for k in ks:
            lv = [on_seeds(sel(recs, group="main", scenario="mixed", agent=k), seeds)] + [sel(nz, agent=k, tag=f"sigma={s}") for s in NOISE_LEVELS[1:]]
            pts = [(s, ci95(vals(rs, "odul"))) for s, rs in zip(NOISE_LEVELS, lv) if rs]
            ax.errorbar([p[0] for p in pts], [p[1][0] for p in pts], yerr=err([p[1] for p in pts]), marker="o", capsize=3, color=COLORS[k], label=name(k))
        ref = on_seeds(sel(recs, group="main", scenario="mixed", agent="table"), seeds)
        if ref:
            ax.axhline(vals(ref, "odul").mean(), color=COLORS["table"], ls="--", lw=1, label="Kalibre kural tablosu")
        ax.set(xlabel="ajanın gördüğü ödüldeki gürültü (std)", ylabel="ödül (son %25, gürültüsüz)", xticks=list(NOISE_LEVELS),
               title="Ödül gürültüsüne dayanıklılık (Karışık, %95 GA)"); ax.legend(fontsize=8)
        save(plt, f"{out}/13_gurultu_dayanikliligi.png")

    cap = [r for r in recs if r["group"] == "capacity"]
    if cap:
        scs = [s for s in GAMMA_SCENARIOS if sel(cap, scenario=s)]
        series = {"n64": "Neural Bandit (gizli=64)", "n128": "Neural Bandit (gizli=128)", "dqn": "DQN gamma=0", "sac": "SAC gamma=0"}
        def get(scn, key):
            seeds = {r["seed"] for r in sel(cap, scenario=sc_of[scn])}
            src = {"n64": on_seeds(sel(recs, group="main", scenario=sc_of[scn], agent="neural"), seeds),
                   "n128": sel(cap, scenario=sc_of[scn]),
                   "dqn": sel(recs, group="gamma", scenario=sc_of[scn], agent="dqn", tag="gamma=0.0"),
                   "sac": sel(recs, group="gamma", scenario=sc_of[scn], agent="sac", tag="gamma=0.0")}[key]
            return ci95(vals(src, "odul")) if src else (np.nan, np.nan, np.nan)
        sc_of = {SCEN_TR[s]: s for s in scs}
        COLORS.update(n64="#98df8a", n128="#2ca02c")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        grouped_bars(ax, list(sc_of), list(series), get, labels=series)
        ax.set(title="Kapasite kontrolü: aynı (bandit) problem, farklı ağ/eğitim (%95 GA)", ylabel="ödül (son %25)"); ax.legend(fontsize=8)
        save(plt, f"{out}/14_kapasite_kontrolu.png")


def plot_tests(plt, recs, out):
    """11: genelleme testi (dondurulmuş politikalar) | 12: malzemeye göre görüntü kalitesi (Karışık)."""
    T = [r for r in recs if r["group"] == "test"]
    if T:
        ks = [k for k in present(collect(T)) if not shielded(k) or k in ("neural+K", "sac+K")]
        conds = list(TEST_CONDS)
        fig, axs = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
        for ax, (key, title) in zip(axs, [("odul", "Ödül (test, tüm adımlar)"), ("ihlal", "Termal ihlal oranı")]):
            grouped_bars(ax, conds, ks, lambda g, k, key=key: ci95(vals(collect(T, tag=g)[k], key)), True)
            ax.set_title(title)
        axs[0].legend(ncol=5, fontsize=8)
        fig.suptitle("TEST: Karışık'ta eğitilen politikalar donduruldu, eğitimde görülmemiş sahnelerde çalıştırıldı (%95 GA)", y=0.995)
        save(plt, f"{out}/11_genelleme_testi.png")

    d = collect(recs, group="main", scenario="mixed")
    if d and "sat_metal" in next(iter(d.values()))[0]["metrics"]:
        ks = [k for k in present(d) if not shielded(k) and k != "random"]
        fig, axs = plt.subplots(1, 4, figsize=(22, 4.5))
        for ax, (key, title) in zip(axs, [("sat", "Saturasyon oranı (parlama)"), ("kontrast", "RMS kontrast (σ/μ)"),
                                          ("laplacian", "Keskinlik (Laplacian varyansı)"), ("guven", "Güven skoru")]):
            w = 0.38
            for j, (lab, col) in enumerate((("metal", "silver"), ("plastik", "tab:purple"))):
                res = [ci95(vals(d[k], f"{key}_{lab}")) for k in ks]
                ax.bar(np.arange(len(ks)) + (j - 0.5) * w, [r[0] for r in res], w, yerr=err(res), capsize=2, color=col, label=lab)
            ax.set_title(title); ax.set_xticks(range(len(ks))); ax.set_xticklabels([name(k) for k in ks], rotation=40, ha="right", fontsize=8)
        axs[0].legend()
        fig.suptitle("Malzemeye göre görüntü kalitesi - Karışık senaryo (son %25 adım, %95 GA)")
        save(plt, f"{out}/12_malzeme_kirilimi.png")


def setup_md(P, K, agents):
    """Rapor için deney düzeni: eylem uzayı, durum, ödül, protokol, tohumlar ve hiperparametreler."""
    led = "; ".join(f"{n_}: akım %{c * 100:.0f}, darbe {pw} ms" for n_, (c, pw) in zip(LED_NAMES, LEDS))
    hp = []
    for k in [k for k in AGENTS if k in {base(a) for a in agents}]:
        ps = [f"{p.name}={p.default}" for p in inspect.signature(AGENTS[k].__init__).parameters.values()
              if p.default is not inspect.Parameter.empty]
        hp.append([AGENTS[k].name, ", ".join(ps) if ps else "-"])
    return ("## Deney düzeni\n\n"
            "**Uyarı:** Tüm sonuçlar simülasyondur; algoritmaların aynı koşullarda karşılaştırılmasıdır, gerçek kamera "
            "performansı değildir.\n\n"
            + md_table(["Parametre", "Simülasyondaki eylem değerleri"],
                       [["Pozlama süresi", ", ".join(f"{e} ms" for e in EXPOSURES)],
                        ["Kazanç (gain)", ", ".join(f"{g:.0f}x" for g in GAINS)],
                        ["Strobe LED (akım, darbe genişliği)", led],
                        ["Toplam kol", f"{len(EXPOSURES)} x {len(GAINS)} x {len(LEDS)} = {N_ARMS}"]])
            + "\nGerçek donanımda bu aralıklar kameranın ve LED sürücüsünün veri sayfasına göre yeniden seçilmelidir.\n\n"
            "Durum (8): prob karesinin ortalaması, std, %95 yüzdeliği, saturasyon ve karanlık oranı, gradyan keskinliği, "
            "LED sürücü sıcaklığı, bant hızı. Ödül: "
            + " + ".join(f"{v}·{k}" for k, v in DEFAULT_W.items() if k in ("conf", "contrast"))
            + f" - {DEFAULT_W['blur']}·bulanıklık - {DEFAULT_W['thermal']}·termal ceza; ajanın gördüğü ödüle N(0, {NOISE0}²) gürültü eklenir. "
            f"Termal sınır {T_LIMIT:.0f} °C (yumuşak ceza {T_SOFT:.0f} °C'den itibaren).\n\n"
            f"**Protokol:** eğitim {P['steps']} adım x {P['seeds']} tohum x {len(P['scenarios'])} senaryo; test {P['eval_steps']} adım "
            f"(koşullar: {', '.join(TEST_CONDS)}); ek analizler {P['aux']} tohum.\n\n"
            f"**Tohumlar:** i = {K}..{K + P['seeds'] - 1} (ek analizler {K}..{K + P['aux'] - 1}); sahne 1000+i, test sahnesi 5000+i, "
            "kalibrasyon 900-901, ajan i. Geliştirme sırasında i = 0-29 kullanıldı (ana deney 0-19, gamma keşfi 0-9, gamma "
            "doğrulaması 20-29); nihai sonuçlar bu tohumlarla ÇAKIŞMAZ. Aynı tohum aynı sonucu üretir.\n\n"
            f"**Ayar seçimi:** DQN ve SAC için gamma = {DEFAULT_GAMMA} geliştirme tohumlarında seçildi ve önceden yazılmış karar "
            "kuralıyla (Karışık'ta gamma=0.9'dan iyi, iki senaryoda gamma=0'dan kötü değil) ayrı tohumlarda doğrulandı. "
            "Diğer hiperparametreler ayarlanmadı.\n\n"
            "## Hiperparametreler (varsayılanlar; ek analizlerde değiştirilen parametre tablolarda belirtilir)\n\n"
            + md_table(["Ajan", "Parametreler"], hp))


# ============================================================
# 9) MAIN
# ============================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="duman testi: az tohum, kısa koşu, 2 senaryo")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None, help="çıktı klasörü (varsayılan: sonuclar_final, --quick ile sonuclar_quick)")
    ap.add_argument("--seed-offset", type=int, default=DEFAULT_OFFSET,
                    help=f"tohum indeksleri K, K+1, ... (varsayılan {DEFAULT_OFFSET}: geliştirmede kullanılmamış blok)")
    ap.add_argument("--seeds", type=int, default=None); ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--agents", default=",".join(ORDER), help="virgülle ayrılmış ajan listesi (varsayılan: hepsi)")
    ap.add_argument("--no-cache", action="store_true", help="önbelleği kullanma (her şeyi baştan hesapla)")
    args = ap.parse_args()

    P = dict(PRESETS["quick" if args.quick else "full"])
    P["seeds"], P["steps"] = args.seeds or P["seeds"], args.steps or P["steps"]
    K = args.seed_offset
    if not 0 <= K <= 3999 - P["seeds"]:
        raise SystemExit("--seed-offset çok büyük: sahne tohumları (1000+i) test tohumlarıyla (5000+i) çakışır")
    agents = args.agents.split(",")
    unknown = [a for a in agents if base(a) not in AGENTS]
    if unknown:
        raise SystemExit(f"bilinmeyen ajan(lar): {unknown}. Seçenekler: {ORDER}")
    out = args.out or ("sonuclar_quick" if args.quick else "sonuclar_final")
    cache = None if args.no_cache else os.path.join(out, "_onbellek")
    os.makedirs(cache or out, exist_ok=True)

    calib = None
    if any(base(k) in NEEDS_CALIB for k in agents):
        print("Baseline kalibrasyonu (ayrı sahneler, tohum 900-901)...", flush=True)
        calib = calibrate(P["steps"])
        print(f"  en iyi sabit ayar: exp={ARMS[calib['best_fixed']][0]} ms, gain={ARMS[calib['best_fixed']][1]:.0f}x, "
              f"LED={LED_NAMES[ARM_LED[calib['best_fixed']]]}", flush=True)

    job = lambda sc, s, runs: dict(scenario=sc, seed=s, steps=P["steps"], eval_steps=P["eval_steps"], runs=runs, cache=cache)
    main_runs = [dict(group="main", agent=k, kwargs=dict(calib=calib) if base(k) in NEEDS_CALIB else {}) for k in agents]
    jobs = [job(sc, s, [dict(r, test=(sc == "mixed")) for r in main_runs]) for sc in P["scenarios"] for s in range(K, K + P["seeds"])]
    for (grp, sc), runs in analysis_runs(agents).items():
        jobs += [job(sc, s, runs) for s in range(K, K + P["aux"])]
    t0 = time.time()
    recs = run_all(jobs, args.workers)

    md = [f"# Deney sonuçları - NİHAİ (adım={P['steps']}, ana tohum={P['seeds']}, ek analiz tohumu={P['aux']}, "
          f"kod={CODE_HASH})\n", setup_md(P, K, agents),
          "Oracle: termal kısıt olmasaydı her adımdaki en iyi kolun ödülü (tüm ajanlar için aynı, ulaşılamaz üst sınır). "
          "Metrikler gürültüsüz beklenen ödülden. p (Holm): çoklu karşılaştırma düzeltilmiş.\n"]
    make_tables(recs, P["scenarios"], out, md)
    plt = get_plt()
    plot_main(plt, recs, P["scenarios"], out)
    plot_behavior(plt, recs, P["scenarios"], out)
    plot_extras(plt, recs, out)
    plot_tests(plt, recs, out)
    with open(f"{out}/ozet.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nTamamlandı ({(time.time() - t0) / 60:.1f} dk) -> {out}/ (ozet.md, *.csv, *.png)")


if __name__ == "__main__":
    main()
