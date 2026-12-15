# Dibuat otomatis dari Tuning_SVR_GA_SA.ipynb. Ubah kodenya di notebook, bukan di sini.


# APLIKASI: paket
import base64
import csv
import io
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import combinations
from pathlib import Path
from threading import Event

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from joblib import cpu_count
from plotly.subplots import make_subplots
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, TimeSeriesSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR


# APLIKASI: ruang pencarian dan pencatat evaluasi
class Ruang:
    """Batas bawah dan atas setiap parameter yang dicari."""

    def __init__(self, nama, bawah, atas, log=True):
        if any(b >= a for b, a in zip(bawah, atas)) or (log and min(bawah) <= 0):
            raise ValueError("Batas bawah harus lebih dari 0 dan lebih kecil dari batas atas.")
        self.nama, self.bawah, self.atas, self.log = nama, np.array(bawah, float), np.array(atas, float), log

    def nilai(self, u):
        """Ubah posisi 0 sampai 1 menjadi nilai parameter."""
        if self.log:
            b, a = np.log10(self.bawah), np.log10(self.atas)
            return 10 ** (b + u * (a - b))
        return self.bawah + u * (self.atas - self.bawah)


class EvaluasiHabis(Exception):
    """Stopping criteria terpenuhi."""


MAKS, SABAR = 1000, 100                        # batas pengaman, dan banyak evaluasi tanpa perbaikan sebelum berhenti
TOLERANSI = 0.001                              # perbaikan dihitung berarti jika f turun lebih dari 0,1%


class Pencatat:
    """Menghitung f, menyimpan riwayat, dan menghentikan pencarian.

    Pencarian berhenti (konvergen) jika f tidak turun lebih dari 0,1% selama `sabar` evaluasi berturut-turut.
    `maks` hanya batas pengaman. Jika `sabar` kosong, pencarian berhenti tepat pada `maks` evaluasi.
    """

    def __init__(self, f, ruang, maks, sabar=None, lapor=None):
        self.f, self.ruang, self.maks, self.sabar, self.lapor = f, ruang, maks, sabar, lapor
        self.memori, self.riwayat = {}, []
        self.f_terbaik, self.u_terbaik = np.inf, None
        self.f_acuan, self.konvergen, self.awal_tahap = np.inf, 0, 0

    def hitung(self, u):
        kunci = np.round(u, 10).tobytes()
        if kunci in self.memori:                       # solusi yang sama tidak dihitung dua kali
            return self.memori[kunci]
        n = len(self.riwayat)
        if n >= self.maks or (self.sabar and n - max(self.konvergen, self.awal_tahap) >= self.sabar):
            raise EvaluasiHabis
        x = self.ruang.nilai(u)
        f = self.memori[kunci] = float(self.f(*x))
        if f < self.f_terbaik:
            self.f_terbaik, self.u_terbaik = f, u.copy()
        if f < self.f_acuan * (1 - TOLERANSI):
            self.f_acuan, self.konvergen = f, n + 1    # evaluasi terakhir yang memberi perbaikan berarti
        self.riwayat.append([n + 1, *x, f, self.f_terbaik])
        if self.lapor:
            self.lapor(n + 1, self.f_terbaik)
        return f


def pantulkan(u):
    """Posisi yang keluar batas dipantulkan kembali ke dalam 0 sampai 1."""
    u = np.mod(np.abs(u), 2.0)
    return np.where(u > 1, 2 - u, u)


# APLIKASI: Genetic Algorithm
GA_DEFAULT = {"populasi": 20, "pc": 0.75, "pm": 0.10}


def genetic_algorithm(p, rng, populasi, pc, pm, langkah=0.10):
    N, d = populasi, len(p.ruang.nama)
    kromosom = rng.random((N, d))                                   # 1. populasi awal
    fitness = np.array([p.hitung(u) for u in kromosom])             # 2. fitness
    peluang = np.arange(N, 0, -1) / (N * (N + 1) / 2)               #    peringkat 1 paling besar
    for _ in range(2000):
        urut = np.argsort(fitness)
        kromosom = kromosom[urut]
        anak = [kromosom[0].copy()]                                 # 3. elitism
        while len(anak) < N:
            i, j = rng.choice(N, size=2, replace=False, p=peluang)  # 4. seleksi induk
            a, b = kromosom[i].copy(), kromosom[j].copy()
            if rng.random() < pc:                                   # 5. crossover satu titik
                titik = rng.integers(1, d)
                a[titik:], b[titik:] = b[titik:].copy(), a[titik:].copy()
            for u in (a, b):                                        # 6. mutasi
                kena = rng.random(d) < pm
                u[kena] += rng.normal(0, langkah, kena.sum())
                if len(anak) < N:
                    anak.append(pantulkan(u))
        kromosom = np.array(anak)                                   # 7. generasi baru
        fitness = np.array([p.hitung(u) for u in kromosom])


# APLIKASI: Simulated Annealing
SA_DEFAULT = {"t0": 0.10, "alpha": 0.90, "iterasi": 5}


def simulated_annealing(p, rng, u, t0, alpha, iterasi, langkah=0.10, skala=1.0):
    f, T = p.hitung(u), t0                                          # 1. solusi dan suhu awal
    while T > 1e-12:
        for _ in range(iterasi):
            kandidat = pantulkan(u + rng.normal(0, langkah, u.size))  # 2. solusi tetangga
            f_baru = p.hitung(kandidat)
            delta = (f_baru - f) / skala
            if delta <= 0 or rng.random() < np.exp(-delta / T):     # 3. kriteria Metropolis
                u, f = kandidat, f_baru
        T *= alpha                                                  # 4. pendinginan


# APLIKASI: menjalankan GA, SA, atau GA-SA
def cari(metode, f, ruang, maks=MAKS, sabar=SABAR, seed=1, skala=1.0, ga=GA_DEFAULT, sa=SA_DEFAULT, lapor=None):
    """Mengembalikan (parameter terbaik, f terbaik, riwayat pencarian, evaluasi saat konvergen)."""
    rng, p = np.random.default_rng(seed), Pencatat(f, ruang, maks, sabar, lapor)
    try:
        if metode == "GA":
            genetic_algorithm(p, rng, **ga)
        elif metode == "SA":
            simulated_annealing(p, rng, rng.random(len(ruang.nama)), **sa, skala=skala)
        else:
            p.maks = maks if sabar else round(maks / 2)
            try:
                genetic_algorithm(p, rng, **ga)
            except EvaluasiHabis:                      # GA konvergen, lalu SA mulai dari solusi terbaiknya
                p.maks, p.awal_tahap = maks, len(p.riwayat)
            simulated_annealing(p, rng, p.u_terbaik.copy(), **{**sa, "t0": sa["t0"] / 10}, langkah=0.05, skala=skala)
    except EvaluasiHabis:
        pass
    riwayat = pd.DataFrame(p.riwayat, columns=["evaluasi", *ruang.nama, "f", "f_terbaik"])
    return ruang.nilai(p.u_terbaik), p.f_terbaik, riwayat, p.konvergen


# APLIKASI: fungsi Rastrigin untuk memeriksa algoritma
def rastrigin(x, y):
    return 20 + x**2 - 10 * np.cos(2 * np.pi * x) + y**2 - 10 * np.cos(2 * np.pi * y)


RUANG_UJI = Ruang(["x", "y"], [-5.12, -5.12], [5.12, 5.12], log=False)
SA_UJI = {**SA_DEFAULT, "t0": 5.0}             # nilai fungsi ini lebih besar, jadi suhunya lebih tinggi


# APLIKASI: SVR
MODEL = ["SVR", "GA-SVR", "SA-SVR", "GA-SA-SVR"]
ALGORITMA = {"GA-SVR": "GA", "SA-SVR": "SA", "GA-SA-SVR": "GA-SA"}
RUANG_SVR = Ruang(["C", "gamma", "epsilon"], [0.1, 0.01, 0.001], [1000, 10, 0.1])
SVR_DEFAULT = (1.0, "scale", 0.1)               # nilai default scikit-learn
MAKS_ITERASI = 200_000                         # batas iterasi SVR selama pencarian, supaya tidak terlalu lama
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def latih_svr(X, y, C, gamma, epsilon, maks_iterasi=-1):
    """Latih SVR pada data berskala 0 sampai 1. Mengembalikan fungsi prediksi dalam satuan asli."""
    sx, sy = MinMaxScaler().fit(X), MinMaxScaler().fit(y.reshape(-1, 1))
    svr = SVR(C=C, gamma=gamma, epsilon=epsilon, max_iter=maks_iterasi).fit(sx.transform(X), sy.transform(y.reshape(-1, 1)).ravel())
    return lambda X_baru: sy.inverse_transform(svr.predict(sx.transform(X_baru)).reshape(-1, 1)).ravel()


class MasalahSVR:
    """Membagi data, menghitung fungsi objektif, dan menilai model pada data uji."""

    def __init__(self, X, y, cara="Acak", kelompok=None, seed=1):
        X, y = np.asarray(X, float), np.asarray(y, float)
        if cara == "Per kelompok":             # objek yang sama tidak boleh terpisah
            latih, uji = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y, kelompok))
            fold = GroupKFold(5, shuffle=True, random_state=seed).split(X[latih], y[latih], kelompok[latih])
        elif cara == "Urutan waktu":           # data terakhir menjadi data uji
            batas = round(0.8 * len(y))
            latih, uji = np.arange(batas), np.arange(batas, len(y))
            fold = TimeSeriesSplit(5).split(X[latih])
        else:
            latih, uji = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed)
            fold = KFold(5, shuffle=True, random_state=seed).split(X[latih])
        self.X_latih, self.y_latih, self.X_uji, self.y_uji = X[latih], y[latih], X[uji], y[uji]
        self.fold = list(fold)
        self.skala = self.y_latih.std(ddof=1)
        self.model_akhir = {}

    def objektif(self, C, gamma, epsilon):
        """Rata-rata RMSE dari 5 fold (CV-RMSE)."""
        X, y = self.X_latih, self.y_latih
        return np.mean([np.sqrt(mean_squared_error(y[b], latih_svr(X[a], y[a], C, gamma, epsilon, MAKS_ITERASI)(X[b]))) for a, b in self.fold])

    def nilai_uji(self, C, gamma, epsilon):
        """Latih ulang pada seluruh data latih tanpa batas iterasi, lalu hitung RMSE, MAE, dan R2 pada data uji."""
        model = self.model_akhir[C, gamma, epsilon] = latih_svr(self.X_latih, self.y_latih, C, gamma, epsilon)
        yhat = model(self.X_uji)
        return {"RMSE": np.sqrt(mean_squared_error(self.y_uji, yhat)), "MAE": mean_absolute_error(self.y_uji, yhat),
                "R2": r2_score(self.y_uji, yhat)}, yhat


class Dibatalkan(Exception):
    """Pengguna meninggalkan halaman sebelum perhitungan selesai."""


def bersamaan(fungsi, tugas, lapor=None):
    """Kerjakan beberapa tugas sekaligus. lapor(n) menerima banyak evaluasi yang sudah selesai."""
    batal, selesai = Event(), []

    def catat(*_):
        if batal.is_set():
            raise Dibatalkan
        selesai.append(1)

    pekerja = ThreadPoolExecutor(max(1, cpu_count() - 1))
    try:
        hasil = [pekerja.submit(fungsi, *x, catat) for x in tugas]
        while wait(hasil, timeout=0.5).not_done:
            if lapor:
                lapor(len(selesai))
        return [h.result() for h in hasil]
    finally:
        batal.set()
        pekerja.shutdown(wait=False, cancel_futures=True)


def optimasi(m, model, ruang=RUANG_SVR, maks=MAKS, sabar=SABAR, seed=1, ga=GA_DEFAULT, sa=SA_DEFAULT, lapor=None):
    """Jalankan satu model. Mengembalikan (baris hasil, riwayat pencarian, prediksi data uji)."""
    mulai = time.thread_time()                 # waktu prosesor, supaya perhitungan lain yang bersamaan tidak ikut dihitung
    x, riwayat, konvergen = SVR_DEFAULT, None, None
    if model != "SVR":
        x, _, riwayat, konvergen = cari(ALGORITMA[model], m.objektif, ruang, maks, sabar, seed, m.skala, ga, sa, lapor)
    ukuran, yhat = m.nilai_uji(*x)
    return {"model": model, **ukuran, "C": x[0], "gamma": x[1], "epsilon": x[2], "konvergen": konvergen,
            "evaluasi": None if riwayat is None else len(riwayat), "detik": time.thread_time() - mulai}, riwayat, yhat


# APLIKASI: data beton
FOLDER = Path(globals().get("__file__", "app.py")).resolve().parent      # folder notebook atau app.py


def data_beton():
    d = pd.read_csv(FOLDER / "data/concrete.csv").drop_duplicates(ignore_index=True)
    X, y = d.drop(columns="Kuat tekan (MPa)"), d["Kuat tekan (MPa)"]
    campuran = X.groupby(list(X.columns[:7])).ngroup().to_numpy()
    return {"X": X, "y": y, "cara": "Per kelompok", "kelompok": campuran}


# APLIKASI: grafik dan format angka
WARNA = {"SVR": "#8c8078", "GA": "#8a4413", "SA": "#d17d1f", "GA-SA": "#008a7c"}


def warna(model, a=1.0):
    h = WARNA[ALGORITMA.get(model, model)]
    return f"rgba({int(h[1:3], 16)},{int(h[3:5], 16)},{int(h[5:], 16)},{a})"


def rapikan_grafik(fig, x=None, y=None, tinggi=360, legenda=True):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=36, b=10), separators=",.", showlegend=legenda,
                      font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=13, color="#2e1d13"),
                      paper_bgcolor="white", plot_bgcolor="white", legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
    sumbu = dict(automargin=True, gridcolor="#efe7de", linecolor="#cbbcae", zeroline=False)
    fig.update_xaxes(**sumbu, title=x)
    fig.update_yaxes(**sumbu, title=y)
    return fig


def grafik_konvergensi(riwayat, t):
    """Garis = median, pita = kuartil 1 sampai kuartil 3, belah ketupat = median evaluasi saat konvergen.

    Ulangan yang sudah berhenti dianggap tetap pada nilai terakhirnya.
    """
    fig, titik = go.Figure(), t.groupby("model")["konvergen"].median()
    for model, g in riwayat.groupby("model", sort=False):
        w = g.assign(ulangan=g.get("ulangan", 1)).pivot(index="evaluasi", columns="ulangan", values="f_terbaik").ffill()
        q = w.quantile([0.25, 0.5, 0.75], axis=1).T
        fig.add_scatter(x=[*q.index, *q.index[::-1]], y=[*q[0.75], *q[0.25][::-1]], fill="toself", fillcolor=warna(model, 0.13),
                        mode="lines", line_width=0, hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=q.index, y=q[0.5], name=model, mode="lines", line=dict(color=warna(model), width=2), hovertemplate="%{y:.3f}")
        x = round(titik[model])
        fig.add_scatter(x=[x], y=[q.loc[x, 0.5]], mode="markers", showlegend=False, marker=dict(symbol="diamond", size=12, color=warna(model), line=dict(width=1.5, color="white")),
                        hovertemplate=f"{model} konvergen<extra></extra>")
    fig.update_layout(hovermode="x unified")
    return rapikan_grafik(fig, "Evaluasi ke-", "RMSE validasi silang (CV-RMSE)")


def grafik_sebaran(t):
    """Satu titik = satu ulangan."""
    fig = go.Figure()
    for model in t["model"].unique():
        g = t[t["model"] == model]
        fig.add_box(y=g["RMSE"], x=g["model"], boxpoints="all", jitter=0.45, pointpos=0, width=0.5, customdata=g["ulangan"],
                    marker=dict(color=warna(model, 0.65), size=6), line=dict(color=warna(model), width=1.5),
                    fillcolor=warna(model, 0.08), hoveron="points", hovertemplate="Ulangan %{customdata}<br>RMSE %{y:.3f}<extra></extra>")
    return rapikan_grafik(fig, None, "RMSE data uji", legenda=False)


def grafik_prediksi(y, yhat, model):
    a, b = min(y.min(), yhat.min()), max(y.max(), yhat.max())
    fig = go.Figure(go.Scatter(x=[a, b], y=[a, b], mode="lines", line=dict(color="#cbbcae"), hoverinfo="skip"))
    fig.add_scatter(x=yhat, y=y, mode="markers", marker=dict(color=warna(model, 0.6), size=7),
                    hovertemplate="Prediksi %{x:.2f}<br>Aktual %{y:.2f}<extra></extra>")
    return rapikan_grafik(fig, "Prediksi", "Aktual", legenda=False)


def angka(v, d=2):
    """Format Indonesia: 1.234,56"""
    return f"{v:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def ringkas(v):
    """Angka dengan 3 digit penting. Gamma default scikit-learn ("scale") dihitung otomatis dari data."""
    return "otomatis" if v == "scale" else f"{v:.3g}".replace(".", ",")


def teks_detik(v):
    return "< 0,1" if v < 0.1 else angka(v, 1)


def teks_p(p):
    return "< 0,001" if p < 0.001 else angka(p, 3)


def nilai_p(p):
    return f"p {teks_p(p)}" if p < 0.001 else f"p = {teks_p(p)}"


# APLIKASI: ulangan dan uji Friedman
def satu_ulangan(data, seed, sabar, lapor=None):
    m, baris, riwayat = MasalahSVR(**data, seed=seed), [], []
    for model in MODEL:
        b, r, _ = optimasi(m, model, sabar=sabar, seed=seed, lapor=lapor)
        baris.append({"ulangan": seed, **b})
        if r is not None:
            riwayat.append(r[["evaluasi", "f_terbaik"]].assign(ulangan=seed, model=model))
    return pd.DataFrame(baris), pd.concat(riwayat)


def banyak_ulangan(data, n, sabar=SABAR, lapor=None):
    hasil = bersamaan(satu_ulangan, [(data, s, sabar) for s in range(1, n + 1)], lapor)
    return tuple(pd.concat(x, ignore_index=True) for x in zip(*hasil))


def median_ukuran(t):
    return t.groupby("model")[["RMSE", "MAE", "R2"]].median().loc[MODEL]


def peringkat_ukuran(t):
    """Peringkat 1 sampai 4 di setiap ulangan, lalu dirata-ratakan. Peringkat 1 = terbaik (RMSE dan MAE terkecil, R2 terbesar)."""
    return pd.DataFrame({u: t.pivot(index="ulangan", columns="model", values=u)[MODEL].rank(axis=1, ascending=u != "R2").mean()
                         for u in ("RMSE", "MAE", "R2")})


def friedman(t, model, ukuran="RMSE"):
    """H0: semua model memiliki sebaran RMSE yang sama. Blok = ulangan."""
    w = t.pivot(index="ulangan", columns="model", values=ukuran)[model]
    stat, p = friedmanchisquare(*[w[m] for m in model])
    return {"Yang dibandingkan": ", ".join(model), "Chi-square": stat, "Derajat bebas": len(model) - 1, "Nilai p": p,
            "Kesimpulan (taraf 5%)": "Berbeda signifikan" if p < 0.05 else "Tidak berbeda signifikan"}


def tabel_friedman(t):
    return pd.DataFrame([friedman(t, MODEL), friedman(t, MODEL[1:])])


def holm(p):
    """Koreksi Holm: nilai p terkecil dikali banyak pasangan (m), berikutnya dikali m - 1, dan seterusnya.

    Hasilnya dijaga tidak lebih kecil dari nilai sebelumnya dan tidak lebih dari 1 (Holm, 1979).
    """
    p = np.asarray(p, dtype=float)
    hasil, terbesar = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        terbesar = max(terbesar, (len(p) - k) * p[i])
        hasil[i] = min(1.0, terbesar)
    return hasil


def uji_wilcoxon(t, pasangan, ukuran="RMSE"):
    """Uji lanjut setelah Friedman: uji Wilcoxon signed-rank untuk setiap pasangan model (Wilcoxon, 1945).

    Uji ini memakai selisih RMSE dua model pada ulangan yang sama. Ulangan dengan RMSE yang sama persis
    (selisih nol) tidak diikutkan. Karena beberapa pasangan diuji sekaligus, nilai p dikoreksi dengan metode Holm,
    dan kesimpulan diambil dari nilai p Holm.
    """
    w = t.pivot(index="ulangan", columns="model", values=ukuran)
    baris = []
    for a, b in pasangan:
        d = w[a] - w[b]
        beda = d[d.abs() > 1e-12]
        p = float(wilcoxon(beda).pvalue) if len(beda) else 1.0
        baris.append({"Pasangan": f"{a} dan {b}",
                      f"{ukuran} lebih kecil (banyak ulangan)": f"{a} {(d < -1e-12).sum()}, sama {len(d) - len(beda)}, {b} {(d > 1e-12).sum()}",
                      "Nilai p": p})
    u = pd.DataFrame(baris)
    u["Nilai p Holm"] = holm(u["Nilai p"])
    u["Kesimpulan (taraf 5%)"] = np.where(u["Nilai p Holm"] < 0.05, "Berbeda signifikan", "Tidak berbeda signifikan")
    return u


def tabel_uji_lanjut(t):
    """Optimasi terhadap SVR default (3 pasangan), lalu antaralgoritma (3 pasangan). Koreksi Holm dilakukan di dalam setiap kelompok.

    Uji lanjut hanya dilakukan jika uji Friedman-nya signifikan.
    """
    bagian = []
    if friedman(t, MODEL)["Nilai p"] < 0.05:
        bagian.append(uji_wilcoxon(t, [(MODEL[0], m) for m in MODEL[1:]]))
    if friedman(t, MODEL[1:])["Nilai p"] < 0.05:
        bagian.append(uji_wilcoxon(t, list(combinations(MODEL[1:], 2))))
    return pd.concat(bagian, ignore_index=True) if bagian else pd.DataFrame()


def kesimpulan(t):
    """Kalimat kesimpulan yang disusun dari angka hasil."""
    med, r, n = median_ukuran(t)["RMSE"], peringkat_ukuran(t), t["ulangan"].nunique()
    w = t.pivot(index="ulangan", columns="model", values="RMSE")
    juara = {u: " dan ".join(m for m in MODEL if np.isclose(r.loc[m, u], r[u].min())) for u in r}
    if len(set(juara.values())) == 1:
        s = [f"{juara['RMSE']} memiliki peringkat rata-rata terbaik pada ketiga ukuran, yaitu RMSE ({angka(r['RMSE'].min())}), MAE ({angka(r['MAE'].min())}), dan R² ({angka(r['R2'].min())})."]
    else:
        s = ["Peringkat rata-rata terbaik diperoleh " + "; ".join(f"{juara[u]} pada {u.replace('R2', 'R²')} ({angka(r[u].min())})" for u in r) + "."]
    b = r["RMSE"][MODEL[1:]].idxmin()
    selisih = 100 * (1 - med[b] / med["SVR"])
    p4, p3 = friedman(t, MODEL)["Nilai p"], friedman(t, MODEL[1:])["Nilai p"]
    s.append(f"Median RMSE {b} adalah {angka(med[b])}, atau {angka(abs(selisih), 1)}% lebih {'rendah' if selisih > 0 else 'tinggi'} daripada SVR dengan parameter default "
             f"({angka(med['SVR'])}), dan {b} lebih baik pada {(w[b] < w['SVR']).sum()} dari {n} ulangan.")
    s.append(f"Uji Friedman pada keempat model {'menunjukkan' if p4 < 0.05 else 'tidak menunjukkan'} perbedaan RMSE yang signifikan ({nilai_p(p4)}).")
    s.append(f"Jika hanya GA-SVR, SA-SVR, dan GA-SA-SVR yang dibandingkan, perbedaannya {'signifikan' if p3 < 0.05 else 'tidak signifikan'} ({nilai_p(p3)}).")
    if p3 >= 0.05:
        s.append("Jadi, data ini belum cukup untuk menyebut salah satu algoritma lebih baik daripada yang lain.")
    else:
        u = uji_wilcoxon(t, list(combinations(MODEL[1:], 2)))
        beda = [f"{a} (p Holm = {teks_p(p)})" for a, p in zip(u["Pasangan"], u["Nilai p Holm"]) if p < 0.05]
        s.append(f"Menurut uji Wilcoxon dengan koreksi Holm, pasangan yang berbeda signifikan adalah {'; '.join(beda)}." + (" Pasangan algoritma lainnya tidak berbeda signifikan." if len(beda) < 3 else "") if beda else
                 "Namun, uji Wilcoxon dengan koreksi Holm tidak menemukan pasangan algoritma yang berbeda signifikan. "
                 "Uji Friedman menilai ketiga algoritma sekaligus, sedangkan uji berpasangan setelah koreksi lebih ketat, sehingga hasil seperti ini dapat terjadi.")
    return " ".join(s)


def tabel_konvergensi(t):
    """Evaluasi saat konvergen, banyak evaluasi sampai berhenti, dan waktu komputasi satu model pada satu ulangan."""
    g = t.groupby("model")
    k = g["konvergen"].agg(["median", "min", "max"]).assign(henti=g["evaluasi"].median()).loc[MODEL]
    k = k.map(lambda v: "-" if pd.isna(v) else angka(v, 0))
    k["detik"] = g["detik"].median().map(teks_detik)
    return k.set_axis(["Konvergen pada evaluasi ke- (median)", "Paling cepat", "Paling lambat", "Evaluasi sampai berhenti (median)", "Waktu dalam detik (median)"], axis=1)


def kalimat_konvergensi(t):
    a = t[t["model"] != "SVR"]
    med, waktu, batas = a.groupby("model")["konvergen"].median(), a.groupby("model")["detik"].median(), (a["evaluasi"] >= MAKS).sum()
    p = friedman(t, MODEL[1:], "detik")["Nilai p"]
    return (f"Median evaluasi saat konvergen adalah {', '.join(f'{angka(med[m], 0)} ({m})' for m in MODEL[1:])}. "
            + ("Semua pencarian berhenti karena sudah konvergen. " if batas == 0 else f"Ada {batas} dari {len(a)} pencarian yang mencapai batas {angka(MAKS, 0)} evaluasi sebelum konvergen. ")
            + f"Waktu tersingkat diperoleh {waktu.idxmin()} dan terlama {waktu.idxmax()}, dan perbedaan waktu ketiganya "
            f"{'signifikan' if p < 0.05 else 'tidak signifikan'} menurut uji Friedman ({nilai_p(p)}).")


# APLIKASI: pengaruh parameter
VARIASI = {
    ("GA", "Ukuran populasi"): ("populasi", [10, 20, 50]),
    ("GA", "Peluang crossover (Pc)"): ("pc", [0.60, 0.75, 0.90]),
    ("GA", "Peluang mutasi (Pm)"): ("pm", [0.01, 0.10, 0.30]),
    ("SA", "Suhu awal (T0)"): ("t0", [0.01, 0.10, 1.00]),
    ("SA", "Laju pendinginan (alpha)"): ("alpha", [0.80, 0.90, 0.97]),
    ("SA", "Iterasi per suhu"): ("iterasi", [2, 5, 10]),
}


def grafik_parameter(t, metode):
    t = t[t["metode"] == metode]
    nama = list(t["parameter"].unique())
    fig = make_subplots(1, 3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=nama)
    for i, p in enumerate(nama, 1):
        for v, g in t[t["parameter"] == p].groupby("nilai"):
            fig.add_box(y=g["RMSE"], x=[ringkas(v)] * len(g), boxpoints="all", jitter=0.4, pointpos=0, width=0.5,
                        marker=dict(color=warna(metode, 0.6), size=5), line=dict(color=warna(metode), width=1.5),
                        fillcolor=warna(metode, 0.08), hoveron="points", hovertemplate="RMSE %{y:.3f}<extra></extra>", row=1, col=i)
    rapikan_grafik(fig, tinggi=340, legenda=False)
    fig.update_xaxes(type="category")
    fig.update_yaxes(title="RMSE data uji", row=1, col=1)
    fig.update_annotations(font_size=13)
    return fig


def tabel_parameter(t):
    """Median RMSE pada setiap nilai parameter dan hasil uji Friedman-nya."""
    baris = []
    for (metode, p), g in t.groupby(["metode", "parameter"], sort=False):
        w = g.pivot(index="ulangan", columns="nilai", values="RMSE")
        stat, nilai = friedmanchisquare(*[w[k] for k in w])
        baris.append({"Metode": metode, "Parameter": p, "Nilai yang dicoba": "; ".join(ringkas(k) for k in w),
                      "Median RMSE": "; ".join(angka(v) for v in w.median()),
                      "Konvergen (median)": "; ".join(angka(v, 0) for v in g.groupby("nilai")["konvergen"].median()), "Chi-square": stat, "Nilai p": nilai,
                      "Kesimpulan (taraf 5%)": "Berbeda signifikan" if nilai < 0.05 else "Tidak berbeda signifikan"})
    return pd.DataFrame(baris)


# APLIKASI: membaca data dari file atau teks tempelan
def baca_teks(teks):
    """Pemisah kolom dan tanda desimal dikenali otomatis, termasuk CSV Indonesia (titik koma dan koma desimal)."""
    baris = [b for b in teks.splitlines() if b.strip()]
    if len(baris) < 2:
        raise ValueError("Datanya masih kosong.")
    for pemisah in ("\t", ";", "|", ","):
        banyak = {len(r) for r in csv.reader(baris[:20], delimiter=pemisah)}
        if len(banyak) == 1 and banyak.pop() > 1:
            break
    koma = pemisah != "," and re.search(r"\d,\d", teks) and not re.search(r"\d\.\d", teks)
    return rapikan_data(pd.read_csv(io.StringIO(teks), sep=pemisah, decimal="," if koma else ".", skipinitialspace=True))


def baca_file(nama, isi, sheet=0):
    if nama.lower().endswith((".xlsx", ".xls")):
        return rapikan_data(pd.read_excel(io.BytesIO(isi), sheet_name=sheet))
    try:
        return baca_teks(isi.decode("utf-8-sig"))
    except UnicodeDecodeError:
        return baca_teks(isi.decode("cp1252"))


def rapikan_data(d):
    d = d.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    d.columns = [" ".join(str(k).split()) for k in d.columns]
    if d.shape[1] < 2 or d.columns.duplicated().any():
        raise ValueError("Data harus memiliki sedikitnya dua kolom dengan nama yang berbeda.")
    if not any(d[k].nunique() > 2 for k in d.select_dtypes("number")):
        raise ValueError("Tidak ada kolom angka yang bisa dijadikan variabel respons. Periksa tanda desimalnya.")
    return d


# APLIKASI: data aktif dan komponen tampilan
S = st.session_state                           # menyimpan pilihan pengguna
CONTOH = {
    "Kuat tekan beton (Concrete, UCI)": ("concrete.csv", 7, "1.030 pengujian, 7 bahan campuran dan umur beton. Sumber: Yeh (1998)."),
    "Kuat tekan beton dengan bahan pengganti semen (SCM)": ("scm_concrete.csv", 0, "1.456 campuran beton dari berbagai publikasi, 8 bahan."),
    "Mutu anggur merah (Wine Quality, UCI)": ("wine_merah.csv", 0, "1.599 sampel, 11 sifat kimia. Sumber: Cortez dkk. (2009)."),
}


def pasang_data(d, nama, n_kelompok=0):
    """Jadikan d sebagai data aktif dengan pilihan variabel awal yang wajar."""
    S.mentah, S.nama_data = d, nama
    S.w_respons = [k for k in d.select_dtypes("number") if d[k].nunique() > 2][-1]
    S.w_prediktor = [k for k in d if k != S.w_respons and (pd.api.types.is_numeric_dtype(d[k]) or d[k].nunique() <= 20)]
    S.w_cara, S.w_kelompok = ("Per kelompok" if n_kelompok else "Acak"), list(d.columns[:n_kelompok])
    for k in ("hasil_optimasi", "hasil_ulangan"):
        S.pop(k, None)


def pasang_contoh(nama):
    file, n_kelompok, _ = CONTOH[nama]
    pasang_data(pd.read_csv(FOLDER / "data" / file), nama, n_kelompok)


def siapkan_data():
    """Terapkan pilihan pengguna: buang baris kosong dan duplikat, ubah kategori menjadi variabel dummy."""
    y, X = S.w_respons, [k for k in S.w_prediktor if k != S.w_respons]
    kelompok = [k for k in S.get("w_kelompok", []) if k != y] if S.w_cara == "Per kelompok" else []
    if not X or (S.w_cara == "Per kelompok" and not kelompok):
        raise ValueError("Pilih sedikitnya satu prediktor, dan kolom kelompok bila data dibagi per kelompok.")
    d = S.mentah[list(dict.fromkeys([*X, y, *kelompok]))].dropna()
    if S.w_cara != "Urutan waktu":
        d = d.drop_duplicates()
    n_bersih = len(d)
    d = (d.tail(2000) if S.w_cara == "Urutan waktu" else d.sample(min(2000, n_bersih), random_state=1).sort_index()).reset_index(drop=True)
    grup = d.groupby(kelompok).ngroup().to_numpy() if kelompok else None
    if len(d) < 30 or (kelompok and len(set(grup)) < 10):
        raise ValueError(f"Data terlalu sedikit ({len(d)} baris). Dibutuhkan sedikitnya 30 baris, dan 10 kelompok bila dibagi per kelompok.")
    data = {"X": pd.get_dummies(d[X]).astype(float), "y": d[y], "cara": S.w_cara, "kelompok": grup}
    return data, {"asli": d[X], "dibuang": len(S.mentah) - n_bersih, "terpotong": n_bersih - len(d),
                  "tanda": (S.nama_data, y, tuple(X), S.w_cara, tuple(kelompok), len(d))}


def data_aktif():
    try:
        return siapkan_data()
    except ValueError as e:
        st.warning(f"{e} Perbaiki di halaman Data.")
        st.stop()


def tampil_tabel(d, desimal=3, kecil=(), besar=()):
    """Tabel berformat angka Indonesia. Nilai terbaik pada setiap kolom ditebalkan."""
    s = d.style.format({k: (lambda v: angka(v, desimal)) for k in d.select_dtypes("number")})
    gaya = "background-color: #f3e3d0; font-weight: 600"
    for kolom, terbaik in ((list(kecil), min), (list(besar), max)):
        if kolom:
            s = s.apply(lambda k, terbaik=terbaik: [gaya if v == terbaik(k) else "" for v in k], subset=kolom)
    st.dataframe(s, width="stretch", hide_index=isinstance(d.index, pd.RangeIndex))


def tampil_grafik(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def kepala(judul, teks):
    st.html(f'<div class="kepala"><h1>{judul}</h1><p>{teks}</p></div>')


def cover(judul, teks):
    """Cover berfoto di halaman pertama."""
    foto = FOLDER / "gambar/cover.jpg"
    img = f'<img src="data:image/jpeg;base64,{base64.b64encode(foto.read_bytes()).decode()}" alt="">' if foto.exists() else ""
    st.html(f'<div class="cover">{img}<div class="isi"><h1>{judul}</h1><p>{teks}</p></div></div>')


def penunjuk_kemajuan():
    """Banyak evaluasi yang sudah selesai. Totalnya belum diketahui karena pencarian berhenti sendiri saat konvergen."""
    bar, mulai = st.empty(), time.time()

    def lapor(n):
        bar.info(f"{angka(n, 0)} evaluasi selesai dalam {angka(time.time() - mulai, 0)} detik. Pencarian berhenti sendiri saat konvergen.")
    return bar, lapor


BANTUAN_SABAR = (f"Pencarian dianggap konvergen jika CV-RMSE tidak turun lebih dari 0,1% selama evaluasi sebanyak ini. Batas pengamannya {angka(MAKS, 0)} evaluasi. "
                 "Nilai yang lebih kecil mempercepat proses, tetapi pencarian bisa berhenti terlalu awal.")


def awal(kunci, nilai):
    S.setdefault(kunci, nilai)
    return kunci


BANTUAN_SEED = "Angka bebas. Nomor yang sama selalu memberi hasil yang sama."


def isian_parameter(a, t0=0.10, t_maks=2.0):
    """Isian parameter GA dan SA."""
    st.caption("Nilai default bisa langsung dipakai. Ubah hanya jika ingin melihat pengaruhnya.")
    k1, k2 = st.columns(2, gap="large")
    with k1:
        st.markdown("**Genetic Algorithm**")
        ga = {"populasi": st.number_input("Ukuran populasi", 4, 100, key=awal(f"w_{a}_pop", 20), help="Banyak solusi dalam satu generasi."),
              "pc": st.slider("Peluang crossover (Pc)", 0.0, 1.0, step=0.05, key=awal(f"w_{a}_pc", 0.75), help="Peluang dua induk saling bertukar nilai."),
              "pm": st.slider("Peluang mutasi (Pm)", 0.0, 1.0, step=0.01, key=awal(f"w_{a}_pm", 0.10), help="Peluang suatu nilai diubah sedikit secara acak.")}
    with k2:
        st.markdown("**Simulated Annealing**")
        sa = {"t0": st.number_input("Suhu awal (T0)", 0.001, t_maks, format="%.3f", key=awal(f"w_{a}_t0", t0),
                                    help="Makin tinggi, makin sering solusi yang lebih buruk diterima di awal pencarian."),
              "alpha": st.slider("Laju pendinginan (alpha)", 0.50, 0.99, step=0.01, key=awal(f"w_{a}_alpha", 0.90),
                                 help="Suhu dikalikan angka ini. Makin dekat ke 1, makin lambat suhunya turun."),
              "iterasi": st.number_input("Iterasi per suhu", 1, 50, key=awal(f"w_{a}_iter", 5), help="Banyak solusi yang dicoba sebelum suhu diturunkan.")}
    return ga, sa


# APLIKASI: halaman Data
def halaman_data():
    cover("Optimasi Parameter SVR dengan Genetic Algorithm dan Simulated Annealing",
          "Cari nilai C, γ, dan ε terbaik untuk data Anda, lalu bandingkan hasil GA, SA, dan gabungan keduanya.")
    sumber = st.segmented_control("Sumber data", ["Contoh data", "Unggah file", "Tempel dari Excel"], key=awal("w_sumber", "Contoh data"), required=True)
    try:
        if sumber == "Contoh data":
            st.selectbox("Pilih contoh", CONTOH, key=awal("w_contoh", next(iter(CONTOH))), on_change=lambda: pasang_contoh(S.w_contoh))
            st.caption(CONTOH[S.w_contoh][2])
            if S.nama_data != S.w_contoh and st.button("Pakai contoh ini"):
                pasang_contoh(S.w_contoh)
        elif sumber == "Unggah file":
            f = st.file_uploader("CSV, TSV, TXT, atau Excel (XLSX, XLS). Baris pertama berisi nama kolom.", ["csv", "tsv", "txt", "xlsx", "xls"])
            if f:
                sheet = 0
                if f.name.lower().endswith((".xlsx", ".xls")):
                    sheet = st.selectbox("Sheet", pd.ExcelFile(io.BytesIO(f.getvalue())).sheet_names)
                if S.get("file_dibaca") != (f.file_id, sheet):
                    pasang_data(baca_file(f.name, f.getvalue(), sheet), f.name)
                    S.file_dibaca = (f.file_id, sheet)
        else:
            teks = st.text_area("Salin sel dari Excel atau Google Sheets beserta nama kolomnya, lalu tempel di sini.", height=180, key="w_teks")
            if st.button("Pakai data ini", type="primary"):
                pasang_data(baca_teks(teks), "Data tempelan")
    except Exception as e:
        st.error(f"Data belum bisa dibaca. {e}")

    d = S.mentah
    st.header(f"Data yang dipakai: {S.nama_data}")
    st.dataframe(d.head(100), height=230, width="stretch")

    k1, k2 = st.columns(2, gap="large")
    with k1:
        st.selectbox("Variabel respons (Y)", [k for k in d.select_dtypes("number") if d[k].nunique() > 2], key="w_respons", help="Variabel yang ingin diprediksi.")
        S.w_prediktor = [k for k in S.w_prediktor if k != S.w_respons]
        st.multiselect("Variabel prediktor (X)", [k for k in d if k != S.w_respons], key="w_prediktor", help="Variabel yang dipakai untuk memprediksi.")
    with k2:
        st.radio("Pembagian data latih (80%) dan uji (20%)", ["Acak", "Per kelompok", "Urutan waktu"], key="w_cara", horizontal=True,
                 help="Acak: cocok untuk kebanyakan data. Per kelompok: untuk objek yang diukur beberapa kali, supaya tidak terpisah. "
                      "Urutan waktu: untuk data berurutan menurut waktu, baris terakhir menjadi data uji.")
        if S.w_cara == "Per kelompok":
            S.w_kelompok = [k for k in S.get("w_kelompok", []) if k != S.w_respons]
            st.multiselect("Kolom penanda kelompok", [k for k in d if k != S.w_respons], key="w_kelompok",
                           help="Baris dengan isi yang sama pada semua kolom ini dianggap satu kelompok.")
    try:
        data, info = siapkan_data()
    except ValueError as e:
        st.warning(str(e))
        st.stop()

    X, y = data["X"], data["y"]
    st.subheader("Statistik deskriptif")
    st.write(f"{angka(len(y), 0)} baris dipakai."
             + (f" {info['dibuang']} baris kosong atau duplikat dibuang." if info["dibuang"] else "")
             + (" Untuk membatasi waktu hitung, hanya 2.000 baris yang dipakai." if info["terpotong"] else "")
             + (f" Ada {len(set(data['kelompok']))} kelompok." if data["kelompok"] is not None else ""))
    num = pd.concat([info["asli"].select_dtypes("number"), y], axis=1)
    r = num.agg(["mean", "std", "min", "max"]).T.set_axis(["Rata-rata", "Simpangan baku", "Minimum", "Maksimum"], axis=1)
    r["Korelasi dengan Y"] = num.corr()[y.name]
    tampil_tabel(r.rename_axis("Variabel"), 2)
    kor = r["Korelasi dengan Y"].drop(y.name).dropna()
    if len(kor):
        k = kor.abs().idxmax()
        st.write(f"Prediktor dengan korelasi linear terkuat adalah **{k}** (r = {angka(kor[k])}). Korelasi ini hanya menggambarkan "
                 "hubungan linear, sedangkan SVR juga bisa menangkap hubungan nonlinear.")


# APLIKASI: halaman Cara kerja
def grafik_peta(riwayat, metode):
    """Titik yang sudah dicoba pada permukaan fungsi Rastrigin."""
    b = RUANG_UJI.atas[0]
    s = np.linspace(-b, b, 121)
    fig = go.Figure(go.Contour(x=s, y=s, z=np.sqrt(rastrigin(*np.meshgrid(s, s))), colorscale=[[0, "white"], [1, "#b59a82"]],
                               showscale=False, ncontours=9, line=dict(width=0.3, color="#c4af9c"), hoverinfo="skip"))
    for g, a in ((riwayat[:-20], 0.35), (riwayat[-20:], 1.0)):
        fig.add_scatter(x=g["x"], y=g["y"], mode="markers", marker=dict(size=7, color=warna(metode, a)), customdata=g["evaluasi"],
                        hovertemplate="Evaluasi ke-%{customdata}<br>x = %{x:.3f}, y = %{y:.3f}<extra></extra>")
    t = riwayat.loc[riwayat["f"].idxmin()]
    fig.add_scatter(x=[t["x"]], y=[t["y"]], mode="markers", hoverinfo="skip", marker=dict(symbol="diamond", size=13, color="#2e1d13", line=dict(width=2, color="white")))
    fig.add_scatter(x=[0], y=[0], mode="markers", hoverinfo="skip", marker=dict(symbol="cross-thin", size=14, line=dict(width=2.5, color="#c62f30")))
    rapikan_grafik(fig, tinggi=360, legenda=False)
    fig.update_xaxes(range=[-b, b], constrain="domain")
    fig.update_yaxes(range=[-b, b], scaleanchor="x", constrain="domain")
    return fig


def halaman_cara_kerja():
    kepala("Cara kerja GA dan SA", "Setiap metode mencari titik terendah pada permukaan yang sama. Letak titik terendahnya sudah diketahui, "
           "sehingga terlihat apakah pencariannya sampai ke sana.")
    k1, k2 = st.columns(2, gap="large")
    n = k1.number_input("Maksimum evaluasi", 40, 1000, step=20, key=awal("w_uji_n", 200), help="Banyak titik yang dicoba setiap metode sebelum berhenti.")
    seed = k2.number_input("Nomor acak (seed)", 0, 9999, key=awal("w_uji_seed", 1), help=BANTUAN_SEED)
    with st.expander("Parameter GA dan SA"):
        ga, sa = isian_parameter("uji", t0=5.0, t_maks=100.0)
    hasil = {m: cari(m, rastrigin, RUANG_UJI, n, None, seed, ga=ga, sa=sa)[2] for m in ("GA", "SA", "GA-SA")}
    langkah = st.slider("Tampilkan sampai evaluasi ke-", 20, n, min(60, n), key=f"langkah_{n}", help="Geser untuk melihat pencarian dari awal sampai akhir.")
    for kol, (m, r) in zip(st.columns(3), hasil.items()):
        with kol:
            st.markdown(f"**{m}**, nilai terbaik {angka(r['f_terbaik'].iloc[min(langkah, len(r)) - 1], 4)}")
            tampil_grafik(grafik_peta(r[r["evaluasi"] <= langkah], m), f"peta_{m}")
    st.caption("Latar terang: nilai rendah. Titik pekat: 20 evaluasi terakhir. Belah ketupat: titik terbaik yang ditemukan. "
               "Silang merah: titik terendah sebenarnya, nilainya 0.")
    st.write("GA menyebar banyak titik, lalu titik-titiknya berkumpul di daerah yang baik. SA bergerak dari satu titik ke titik di dekatnya. "
             "Pada GA-SA, SA memulai dari titik terbaik GA. Hasilnya bisa berbeda jika nomor acak diganti.")
    st.caption("Permukaan ini adalah fungsi Rastrigin, yang lazim dipakai untuk menguji algoritma optimasi (Talbi, 2009). Fungsi ini tidak terkait dengan data Anda.")

    k1, k2 = st.columns(2, gap="large")
    with k1:
        st.subheader("Crossover (pindah silang) pada GA")
        potong = st.radio("Titik potong", ["setelah C", "setelah γ"], horizontal=True)
        i = 1 if potong == "setelah C" else 2
        A, B = [500, 0.05, 0.02], [100, 0.10, 0.01]
        t = pd.DataFrame([A, B, A[:i] + B[i:], B[:i] + A[i:]], columns=["C", "γ", "ε"])
        t.insert(0, "Kromosom", ["Induk A", "Induk B", "Anak 1", "Anak 2"])
        tampil_tabel(t, 2)
        st.write("Satu kromosom adalah satu kombinasi C, γ, dan ε. Nilai setelah titik potong ditukar, dan titiknya dipilih acak. "
                 "Nilai yang benar-benar baru muncul dari mutasi, misalnya γ berubah dari 0,10 menjadi 0,08.")
    with k2:
        st.subheader("Penerimaan solusi pada SA")
        dE = st.slider("Selisih nilai solusi baru dan lama (ΔE)", 0.0, 0.5, 0.05, 0.01)
        T = st.slider("Suhu (T)", 0.01, 1.0, 0.10, 0.01)
        st.write(f"Peluang diterima = exp(-{angka(dE)} / {angka(T)}) = **{angka(np.exp(-dE / T), 3)}**")
        st.write("Solusi yang lebih baik selalu diterima. Solusi yang lebih buruk kadang diterima, terutama saat suhu masih tinggi, "
                 "supaya pencarian tidak terjebak di minimum lokal. Aturan ini disebut kriteria Metropolis.")


# APLIKASI: halaman Optimasi
NAMA_KOLOM = {"model": "Model", "R2": "R²", "gamma": "γ", "epsilon": "ε", "konvergen": "Konvergen pada evaluasi ke-", "evaluasi": "Total evaluasi", "detik": "Waktu (detik)"}


def halaman_optimasi():
    data, info = data_aktif()
    kepala("Optimasi parameter SVR", "Cari nilai C, γ, dan ε terbaik untuk data Anda, lalu pakai modelnya untuk memprediksi data baru.")
    st.write(f"Data: **{S.nama_data}**, {angka(len(data['y']), 0)} baris, respons **{data['y'].name}**.")
    k1, k2, k3 = st.columns([2, 1, 1])
    pilihan = k1.pills("Metode", MODEL[1:], selection_mode="multi", key=awal("w_metode", MODEL[1:]))
    sabar = k2.number_input("Evaluasi tanpa perbaikan", 20, 300, step=10, key=awal("w_sabar", SABAR), help=BANTUAN_SABAR)
    seed = k3.number_input("Nomor acak (seed)", 0, 9999, key=awal("w_seed", 1), help=BANTUAN_SEED)
    with st.expander("Parameter GA dan SA, serta batas nilai C, γ, dan ε"):
        ga, sa = isian_parameter("svr")
        st.markdown("**Batas nilai yang dicari**")
        batas = [(kol.number_input(f"{s} minimum", 0.00001, 100000.0, format="%g", key=awal(f"w_{s}_b", float(b))),
                  kol.number_input(f"{s} maksimum", 0.00001, 100000.0, format="%g", key=awal(f"w_{s}_a", float(a))))
                 for kol, s, b, a in zip(st.columns(3), "Cγε", RUANG_SVR.bawah, RUANG_SVR.atas)]

    if st.button("Jalankan optimasi", type="primary", disabled=not pilihan):
        try:
            ruang = Ruang(RUANG_SVR.nama, *zip(*batas))
        except ValueError as e:
            st.error(str(e))
            st.stop()
        m, dipakai = MasalahSVR(**data, seed=seed), [x for x in MODEL if x in pilihan]
        bar, lapor = penunjuk_kemajuan()
        mulai = time.time()
        hasil = bersamaan(optimasi, [(m, x, ruang, MAKS, sabar, seed, ga, sa) for x in dipakai], lapor)
        bar.empty()
        baris = [h[0] for h in hasil]
        riwayat = [h[1].assign(model=x) for x, h in zip(dipakai, hasil)]
        prediksi = {x: h[2] for x, h in zip(dipakai, hasil)}
        baris.insert(0, optimasi(m, "SVR")[0])
        S.hasil_optimasi = {"t": pd.DataFrame(baris), "riwayat": pd.concat(riwayat), "prediksi": prediksi, "m": m, "tanda": info["tanda"],
                            "lama": time.time() - mulai}

    if "hasil_optimasi" not in S:
        st.info("Tekan Jalankan optimasi untuk memulai. Pada data beton, prosesnya sekitar 1 sampai 2 menit di laptop dan bisa lebih lama jika aplikasi dibuka lewat internet.")
        return
    H = S.hasil_optimasi
    if H["tanda"] != info["tanda"]:
        st.warning("Data sudah berubah. Jalankan ulang untuk memperbarui hasil.")
        return

    t, m = H["t"], H["m"]
    st.header("Hasil pada data uji")
    bulat = {k: t[k].map(lambda v: "-" if pd.isna(v) else angka(v, 0)) for k in ("konvergen", "evaluasi")}
    tampil = t.assign(**{k: t[k].map(ringkas) for k in ("C", "gamma", "epsilon")}, **bulat, detik=t["detik"].map(teks_detik)).rename(columns=NAMA_KOLOM).set_index("Model")
    tampil_tabel(tampil, 3, ["RMSE", "MAE"], ["R²"])
    st.caption("Baris SVR memakai parameter default, tanpa optimasi; γ-nya dihitung otomatis dari data. Latar berwarna menandai nilai terbaik.")
    st.caption("Konvergen pada evaluasi ke-: evaluasi terakhir yang masih menurunkan CV-RMSE lebih dari 0,1%. Waktu: lama prosesor mencari parameter, melatih model akhir, "
               f"dan memprediksi data uji. Semua metode dihitung bersamaan, dan seluruh proses selesai dalam {teks_detik(H['lama'])} detik.")
    r = t.set_index("model")
    b, dasar = r["RMSE"].idxmin(), r.loc["SVR", "RMSE"]
    if b == "SVR":
        st.write("SVR dengan parameter default memiliki RMSE terkecil. Optimasi tidak menurunkan RMSE pada pembagian data ini.")
    else:
        buruk = [x for x in r.index[1:] if r.loc[x, "RMSE"] >= dasar]
        st.write(f"**{b}** memiliki RMSE terkecil, yaitu {angka(r.loc[b, 'RMSE'])}, atau {angka(100 * (1 - r.loc[b, 'RMSE'] / dasar), 1)}% lebih rendah "
                 f"daripada SVR dengan parameter default ({angka(dasar)})."
                 + (f" Sebaliknya, {' dan '.join(buruk)} tidak lebih baik daripada parameter default." if buruk else ""))
    st.write("Ini hasil satu pembagian data. Kesimpulan tentang metode yang lebih baik ada di halaman Perbandingan.")

    k1, k2 = st.columns(2, gap="large")
    with k1:
        st.subheader("Konvergensi")
        tampil_grafik(grafik_konvergensi(H["riwayat"], t), "konv")
        st.caption("Garis turun saat ditemukan kombinasi yang lebih baik. Belah ketupat: evaluasi saat konvergen. CV-RMSE dihitung dari data latih, jadi nilainya berbeda dari RMSE data uji.")
    with k2:
        st.subheader("Aktual dan prediksi")
        daftar = list(H["prediksi"])
        model = st.selectbox("Model", daftar, index=daftar.index(b) if b in daftar else 0, label_visibility="collapsed")
        tampil_grafik(grafik_prediksi(m.y_uji, H["prediksi"][model], model), "pred")
        st.caption("Makin dekat titik ke garis diagonal, makin tepat prediksinya.")

    st.subheader(f"Prediksi data baru dengan {model}")
    X = info["asli"]
    isi = pd.DataFrame([{k: X[k].median() if pd.api.types.is_numeric_dtype(X[k]) else X[k].mode()[0] for k in X}])
    baru = st.data_editor(isi, num_rows="dynamic", width="stretch", hide_index=True, key="editor_baru").dropna()
    if len(baru):
        x = r.loc[model]
        Xb = pd.get_dummies(baru).astype(float).reindex(columns=data["X"].columns, fill_value=0.0)
        yb = m.model_akhir[x["C"], x["gamma"], x["epsilon"]](Xb.to_numpy())
        st.write(f"Prediksi {data['y'].name}: **{'; '.join(angka(v) for v in yb)}** (RMSE data uji {angka(x['RMSE'])})")
        if ((Xb < data["X"].min()) | (Xb > data["X"].max())).any().any():
            st.warning("Ada nilai di luar rentang data. Prediksinya tidak bisa diandalkan.")

    f = io.BytesIO()
    with pd.ExcelWriter(f) as w:
        t.replace({"gamma": {"scale": "otomatis"}}).rename(columns=NAMA_KOLOM).to_excel(w, sheet_name="Hasil", index=False)
        H["riwayat"].rename(columns={**NAMA_KOLOM, "evaluasi": "Evaluasi ke-", "f": "CV-RMSE", "f_terbaik": "CV-RMSE terbaik"}
                            ).to_excel(w, sheet_name="Riwayat pencarian", index=False)
        pd.DataFrame({"Aktual": m.y_uji, **H["prediksi"]}).to_excel(w, sheet_name="Prediksi data uji", index=False)
    st.download_button("Unduh hasil (Excel)", f.getvalue(), "hasil_optimasi.xlsx")


# APLIKASI: halaman Perbandingan
def tampil_perbandingan(t, riwayat, key, catatan):
    st.markdown("**Median**")
    tampil_tabel(median_ukuran(t).rename(columns=NAMA_KOLOM).rename_axis("Model"), 3)
    st.caption(f"Median dari {t['ulangan'].nunique()} ulangan, dihitung pada data uji. Baris SVR memakai parameter default, tanpa optimasi.")
    st.markdown("**Peringkat rata-rata**")
    tampil_tabel(peringkat_ukuran(t).rename(columns=NAMA_KOLOM).rename_axis("Model"), 2, ["RMSE", "MAE", "R²"])
    st.caption("Di setiap ulangan, keempat model diberi peringkat 1 (terbaik) sampai 4, lalu dirata-ratakan. Terbaik berarti RMSE dan MAE terkecil serta R² terbesar. "
               "Latar berwarna menandai peringkat terbaik.")
    k1, k2 = st.columns(2, gap="large")
    with k1:
        st.subheader("Sebaran RMSE")
        tampil_grafik(grafik_sebaran(t), f"{key}_rmse")
        st.caption("Satu titik adalah satu ulangan. Makin rendah letaknya, makin kecil kesalahan prediksinya.")
    with k2:
        st.subheader("Konvergensi")
        tampil_grafik(grafik_konvergensi(riwayat, t), f"{key}_konv")
        st.caption("Garis: median semua ulangan. Area berwarna: separuh ulangan yang berada di tengah (kuartil 1 sampai kuartil 3). Belah ketupat: median evaluasi saat konvergen.")
    st.subheader("Uji Friedman")
    u = tabel_friedman(t)
    tampil_tabel(u.assign(**{"Nilai p": u["Nilai p"].map(teks_p), "Derajat bebas": u["Derajat bebas"].astype(str)}), 2)
    u = tabel_uji_lanjut(t)
    if len(u):
        st.markdown("**Uji lanjut Wilcoxon signed-rank**")
        tampil_tabel(u.assign(**{"Nilai p": u["Nilai p"].map(teks_p), "Nilai p Holm": u["Nilai p Holm"].map(teks_p)}))
        st.caption("Setiap pasangan diuji dengan selisih RMSE pada ulangan yang sama. Ulangan dengan RMSE sama persis tidak diikutkan. "
                   "Nilai p Holm sudah dikoreksi karena beberapa pasangan diuji sekaligus, dan kesimpulan memakai nilai ini.")
    st.write(kesimpulan(t))
    st.caption("Semua ulangan berasal dari data yang sama, jadi nilai p bisa tampak lebih meyakinkan dari yang sebenarnya.")
    st.subheader("Evaluasi saat konvergen dan waktu komputasi")
    tampil_tabel(tabel_konvergensi(t).rename_axis("Model"))
    st.write(kalimat_konvergensi(t))
    st.caption("Evaluasi saat konvergen: evaluasi terakhir yang masih menurunkan CV-RMSE lebih dari 0,1%. Waktu: lama prosesor mencari parameter, melatih model akhir, "
               f"dan memprediksi data uji pada satu ulangan. {catatan}")


def halaman_perbandingan():
    kepala("Perbandingan metode", "GA, SA, dan GA-SA dibandingkan pada banyak ulangan, karena satu kali percobaan bisa kebetulan.")
    mode = st.segmented_control("Sumber hasil", ["Data beton, 30 ulangan", "Data yang saya pilih"], key=awal("w_mode", "Data beton, 30 ulangan"), required=True)
    if mode == "Data beton, 30 ulangan":
        st.write("Setiap ulangan memakai pembagian data dan solusi awal yang sama untuk keempat model. Setiap algoritma berjalan sampai konvergen, yaitu saat CV-RMSE tidak turun lebih dari 0,1% selama 100 evaluasi.")
        tampil_perbandingan(pd.read_csv(FOLDER / "hasil/banding.csv"), pd.read_csv(FOLDER / "hasil/konvergensi.csv"), "beton",
                            "Diukur di laptop dengan prosesor Intel Core Ultra 5 225H, jadi waktunya bisa berbeda di komputer lain.")
        st.header("Pengaruh parameter GA dan SA")
        st.write("Satu parameter diubah, yang lain tetap. Setiap pengaturan diulang 15 kali.")
        p = pd.read_csv(FOLDER / "hasil/parameter.csv")
        for metode in ("GA", "SA"):
            tampil_grafik(grafik_parameter(p, metode), f"par_{metode}")
        t = tabel_parameter(p)
        tampil_tabel(t.drop(columns="Chi-square").assign(**{"Nilai p": t["Nilai p"].map(teks_p)}))
        beda = t[t["Nilai p"] < 0.05]
        st.write((f"Parameter yang berpengaruh signifikan terhadap RMSE: {', '.join(beda['Parameter'])}. " if len(beda) else
                  "Tidak ada parameter yang berpengaruh signifikan terhadap RMSE pada nilai yang dicoba. ")
                 + "Dengan 15 ulangan, pengaruh yang kecil bisa saja tidak terdeteksi, dan dari enam uji, satu bisa tampak signifikan secara kebetulan.")
        return
    data, info = data_aktif()
    st.write(f"Data: **{S.nama_data}**, {angka(len(data['y']), 0)} baris, respons **{data['y'].name}**. Parameter GA dan SA memakai nilai default.")
    k1, k2 = st.columns(2)
    ul = k1.slider("Banyak ulangan", 5, 30, key=awal("w_ul", 10), help="Setiap ulangan memakai pembagian data yang berbeda.")
    sabar = k2.number_input("Evaluasi tanpa perbaikan", 20, 300, step=10, key=awal("w_ul_sabar", 50), help=BANTUAN_SABAR)
    if st.button("Jalankan perbandingan", type="primary"):
        bar, lapor = penunjuk_kemajuan()
        mulai = time.time()
        S.hasil_ulangan = (*banyak_ulangan(data, ul, sabar, lapor), info["tanda"], time.time() - mulai)
        bar.empty()
    if "hasil_ulangan" in S and S.hasil_ulangan[2] == info["tanda"]:
        tampil_perbandingan(*S.hasil_ulangan[:2], "saya", f"Beberapa ulangan dihitung bersamaan, dan seluruh proses selesai dalam {teks_detik(S.hasil_ulangan[3])} detik.")


# APLIKASI: halaman Panduan dan navigasi
def halaman_panduan():
    kepala("Panduan", "Langkah pemakaian, arti istilah, dan batasan aplikasi.")
    st.markdown("""
1. **Data.** Pilih contoh, unggah file, atau tempel dari Excel. Tentukan respons, prediktor, dan cara membagi data.
2. **Cara kerja.** Geser penunjuk evaluasi untuk melihat cara GA dan SA mencari solusi.
3. **Optimasi.** Tekan Jalankan optimasi. Pencarian berhenti sendiri saat konvergen. Hasilnya bisa diunduh.
4. **Perbandingan.** Baca hasil 30 ulangan pada data beton, atau jalankan perbandingan pada data sendiri.

### Istilah

| Istilah | Arti |
|---|---|
| SVR | Support Vector Regression, model regresi yang dioptimasi di aplikasi ini |
| GA | Genetic Algorithm, mencari solusi dengan meniru seleksi alam: seleksi, crossover, dan mutasi |
| SA | Simulated Annealing, mencari solusi dengan meniru pendinginan logam |
| GA-SA | GA mencari lebih dulu, lalu SA melanjutkan dari solusi terbaik GA |
| C | Penalti untuk kesalahan prediksi yang melewati batas toleransi |
| γ (gamma) | Seberapa jauh pengaruh satu data terhadap data di sekitarnya |
| ε (epsilon) | Batas toleransi kesalahan prediksi, pada skala Y yang sudah diubah ke 0 sampai 1 |
| Parameter default | Nilai standar dari scikit-learn, tanpa optimasi |
| Evaluasi | Satu kali mencoba satu kombinasi C, γ, dan ε |
| Konvergen | Keadaan saat CV-RMSE tidak turun lagi lebih dari 0,1% selama 100 evaluasi berturut-turut |
| Waktu komputasi | Lama prosesor mencari parameter, melatih model akhir, dan memprediksi data uji; bergantung pada komputer yang dipakai |
| Ulangan | Satu percobaan lengkap dengan pembagian data yang berbeda |
| Nomor acak (seed) | Nomor untuk mengulang perhitungan acak dengan hasil yang sama |
| RMSE | Akar rata-rata kuadrat kesalahan prediksi; makin kecil makin baik |
| MAE | Rata-rata besar kesalahan prediksi; makin kecil makin baik |
| R² | Bagian keragaman Y yang dijelaskan model; makin dekat 1 makin baik |
| CV-RMSE | RMSE rata-rata dari validasi silang 5 bagian pada data latih; nilai yang diperkecil oleh GA dan SA |
| Peringkat rata-rata | Peringkat 1 (terbaik) sampai 4 di setiap ulangan, lalu dirata-ratakan; makin dekat 1 makin baik |
| Uji Friedman | Uji nonparametrik untuk membandingkan beberapa metode pada ulangan yang sama |
| Uji Wilcoxon | Uji lanjut setelah uji Friedman, untuk membandingkan dua metode dari selisih RMSE-nya pada ulangan yang sama |
| Koreksi Holm | Penyesuaian nilai p karena beberapa pasangan diuji sekaligus, agar peluang salah menyimpulkan adanya perbedaan tetap kecil |

RMSE, MAE, dan R² selalu dihitung pada data uji, yaitu data yang tidak dipakai saat mencari parameter.

### Batasan

- GA dan SA mencari solusi yang baik, tetapi tidak menjamin solusi terbaik.
- Konvergen berarti pencarian tidak lagi membaik menurut aturan di atas, bukan berarti solusi terbaik dari semua kemungkinan sudah ditemukan.
- Kesimpulan hanya berlaku untuk data, batas nilai parameter, dan aturan berhenti yang dipakai.
- Jangan mengganti pengaturan berulang kali sampai RMSE data uji terlihat kecil, karena data uji jadi ikut dipakai memilih model.

### Rujukan

- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1-30.
- Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. *Journal of the American Statistical Association*, 32(200), 675-701.
- Holland, J. H. (1975). *Adaptation in Natural and Artificial Systems*. University of Michigan Press.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
- Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing. *Science*, 220(4598), 671-680.
- Smola, A. J., & Schölkopf, B. (2004). A tutorial on support vector regression. *Statistics and Computing*, 14, 199-222.
- Talbi, E.-G. (2009). *Metaheuristics: From Design to Implementation*. John Wiley & Sons.
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80-83.
- Yeh, I.-C. (1998). Modeling of strength of high performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797-1808.
""")


GAYA = """<style>
.stAppHeader {background: #3b2417}
.stAppHeader * {color: #f7ebdd}
.stMainBlockContainer {padding-top: 3.75rem}
.kepala {padding: 1.6rem 0 1.5rem; margin-bottom: .6rem;
         border-image: linear-gradient(#3b2417, #6f4327 55%, #9c6740) fill 0 // 1.5rem 100vw 0}
.kepala h1 {color: #fff; font-size: 2rem; line-height: 1.25; padding: 0; margin: 0 0 .4rem}
.kepala p {color: #f7ebdd; margin: 0; max-width: 52rem}
.stMainBlockContainer {overflow-x: clip}
.cover {position: relative; display: flex; align-items: center; min-height: min(62vh, 34rem); padding: 2.5rem 0; margin-bottom: 1rem}
.cover::before, .cover::after {content: ""; position: absolute; inset: -1.5rem -5rem 0}
.cover::before {background: #2b1a11}
.cover::after {background: linear-gradient(90deg, #2b1a11 41%, #2b1a1166 54%, #2b1a1133)}
.cover img {position: absolute; right: -5rem; top: -1.5rem; width: 59vw; height: calc(100% + 1.5rem); max-width: none; object-fit: cover; object-position: 0 18%}
.cover .isi {position: relative; z-index: 1; max-width: 33rem}
.cover h1 {color: #fff; font-size: clamp(1.8rem, 3vw, 2.7rem); line-height: 1.18; padding: 0; margin: 0 0 1rem}
.cover p {color: #f7ebdd; font-size: 1.1rem; line-height: 1.55; margin: 0; max-width: 31rem}
@media (max-width: 640px) {
  .cover::before, .cover::after {inset: -1.5rem -1rem 0}
  .cover::after {background: #2b1a11c7}
  .cover img {width: 100vw; right: -1rem}
}
</style>"""


def utama():
    st.set_page_config(page_title="Optimasi Parameter SVR dengan GA dan SA", layout="wide")
    st.html(GAYA)
    for k in list(S.keys()):                   # pertahankan isian saat pindah halaman
        if str(k).startswith("w_"):
            S[k] = S[k]
    if "mentah" not in S:
        pasang_contoh(next(iter(CONTOH)))
    st.navigation([st.Page(halaman_data, title="Data", default=True),
                   st.Page(halaman_cara_kerja, title="Cara kerja", url_path="cara-kerja"),
                   st.Page(halaman_optimasi, title="Optimasi", url_path="optimasi"),
                   st.Page(halaman_perbandingan, title="Perbandingan", url_path="perbandingan"),
                   st.Page(halaman_panduan, title="Panduan", url_path="panduan")], position="top").run()


utama()
