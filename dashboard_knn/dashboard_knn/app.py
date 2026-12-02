# -*- coding: utf-8 -*-
"""
Dashboard Hasil Penelitian
Implementasi K-Nearest Neighbor (KNN) dalam Mengidentifikasi Pola Dukungan
terhadap Kandidat Presiden 2024 berdasarkan Data X.

Dashboard ini hanya menampilkan HASIL. Seluruh angka dihitung ulang dari
data/dataset_berlabel.xlsx dengan langkah yang sama seperti notebook penelitian:
TF-IDF -> split 80:20 (random_state=3, stratify) -> KNN (weights=distance, metric=cosine).

Jalankan:  streamlit run app.py
"""

import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(
    page_title="Dashboard KNN - Pola Dukungan Capres 2024",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
FILE_DATA = BASE_DIR / "data" / "dataset_berlabel.xlsx"

JUDUL = (
    "Implementasi K-Nearest Neighbor (KNN) dalam Mengidentifikasi Pola Dukungan "
    "terhadap Kandidat Presiden 2024 berdasarkan Data X"
)
LABELS = ["Mendukung", "Tidak Mendukung", "Netral"]
DAFTAR_K = [3, 5, 7, 9]
TEST_SIZE = 0.20
RANDOM_STATE = 3

# Palet: hijau hutan yang teduh, terakota sebagai penyeimbang, abu kebiruan netral
HIJAU = "#2F5D4E"
HIJAU_MUDA = "#9DB8AA"
TERAKOTA = "#B8643F"
ABU = "#8A9BA8"
TINTA = "#1E2B25"
GARIS = "#C9D3CC"
LATAR = "#F4F6F3"
PALET = {"Mendukung": HIJAU, "Tidak Mendukung": TERAKOTA, "Netral": ABU}


# ---------------------------------------------------------------------------
# Format angka gaya Indonesia
# ---------------------------------------------------------------------------
def id_num(n):
    return f"{int(round(n)):,}".replace(",", ".")


def id_pct(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


# =============================================================================
# 1. PERHITUNGAN HASIL (identik dengan notebook)
# =============================================================================
@st.cache_data(show_spinner=False)
def muat_data():
    df = pd.read_excel(FILE_DATA)
    df["stemming"] = df["stemming"].fillna("").astype(str)
    df["label"] = df["label"].astype(str).str.strip()
    return df


@st.cache_data(show_spinner="Menghitung hasil penelitian...")
def hitung_hasil():
    df = muat_data()
    y = df["label"]

    # TF-IDF + pembagian data
    vec = TfidfVectorizer()
    X = vec.fit_transform(df["stemming"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Perbandingan nilai K
    baris_k, prediksi = [], {}
    for k in DAFTAR_K:
        knn = KNeighborsClassifier(
            n_neighbors=k, weights="distance", metric="cosine", algorithm="brute"
        )
        knn.fit(X_train, y_train)
        pred = knn.predict(X_test)
        prediksi[k] = pred
        baris_k.append(
            {
                "K": k,
                "Accuracy": accuracy_score(y_test, pred) * 100,
                "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0) * 100,
                "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0) * 100,
                "F1 (macro)": f1_score(y_test, pred, average="macro", zero_division=0) * 100,
                "F1 (weighted)": f1_score(y_test, pred, average="weighted", zero_division=0) * 100,
            }
        )
    tabel_k = pd.DataFrame(baris_k)
    k_terbaik = int(tabel_k.loc[tabel_k["Accuracy"].idxmax(), "K"])

    # Evaluasi pada K terbaik
    pred = prediksi[k_terbaik]
    cm = confusion_matrix(y_test, pred, labels=LABELS)
    total = cm.sum()
    komponen, metrik = [], []
    for i, kelas in enumerate(LABELS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        komponen.append({"Kelas": kelas, "TP": tp, "FP": fp, "FN": fn, "TN": tn})
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        metrik.append(
            {"Kelas": kelas, "Precision": prec * 100, "Recall": rec * 100,
             "F1-Score": f1 * 100, "Support": tp + fn}
        )
    tabel_metrik = pd.DataFrame(metrik)

    return {
        "n_total": len(df),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_fitur": int(len(vec.vocabulary_)),
        "distribusi": y.value_counts().reindex(LABELS).fillna(0).astype(int).to_dict(),
        "dist_uji": pd.Series(y_test).value_counts().reindex(LABELS).fillna(0).astype(int).to_dict(),
        "tabel_k": tabel_k,
        "k_terbaik": k_terbaik,
        "akurasi": float(tabel_k.loc[tabel_k["K"] == k_terbaik, "Accuracy"].iloc[0]),
        "cm": cm,
        "komponen": pd.DataFrame(komponen),
        "metrik": tabel_metrik,
        "macro": (tabel_metrik["Precision"].mean(), tabel_metrik["Recall"].mean(), tabel_metrik["F1-Score"].mean()),
    }


@st.cache_data(show_spinner=False)
def tabel_tfidf():
    """TF, DF, IDF = log10(N/DF), TF-IDF = TF x IDF, sama seperti notebook."""
    dokumen = muat_data()["stemming"].tolist()
    n = len(dokumen)
    tf, dfc = Counter(), Counter()
    for doc in dokumen:
        kata = doc.split()
        tf.update(kata)
        dfc.update(set(kata))
    baris = []
    for kata, f in tf.items():
        idf = math.log10(n / dfc[kata])
        baris.append({"Kata": kata, "TF": f, "DF": dfc[kata], "IDF": round(idf, 6), "TF-IDF": round(f * idf, 6)})
    hasil = pd.DataFrame(baris).sort_values("TF-IDF", ascending=False).reset_index(drop=True)
    hasil.insert(0, "No", range(1, len(hasil) + 1))
    return hasil


@st.cache_data(show_spinner=False)
def bobot_kata_khas():
    """Kata khas per kelas (log-odds dengan prior informatif), sama seperti notebook."""
    df = muat_data()
    MIN_FREQ, A0 = 5, 500
    buang = {"twitter", "trendinghot", "debatcapres", "trump", "donald", "harris", "kamala"}
    hitung = {
        k: Counter(w for t in df.loc[df["label"] == k, "stemming"] for w in t.split()) for k in LABELS
    }
    total = Counter()
    for c in hitung.values():
        total.update(c)
    n_total = sum(total.values())

    hasil = {}
    for kelas in LABELS:
        c = hitung[kelas]
        lain = total.copy()
        lain.subtract(c)
        n1, n2 = sum(c.values()), sum(lain.values())
        bobot = {}
        for w, y1 in c.items():
            if total[w] < MIN_FREQ or w in buang:
                continue
            y2 = lain[w]
            a = A0 * total[w] / n_total
            d1 = np.log((y1 + a) / (n1 + A0 - y1 - a))
            d2 = np.log((y2 + a) / (n2 + A0 - y2 - a))
            z = (d1 - d2) / np.sqrt(1 / (y1 + a) + 1 / (y2 + a))
            if z > 0:
                bobot[w] = float(z)
        hasil[kelas] = bobot
    return hasil


@st.cache_resource(show_spinner="Membuat WordCloud...")
def gambar_wordcloud():
    from wordcloud import WordCloud

    warna = {"Mendukung": (153, 28), "Tidak Mendukung": (18, 52), "Netral": (206, 12)}
    bobot = bobot_kata_khas()
    hasil = {}
    for kelas, w in bobot.items():
        if not w:
            continue
        hue, sat = warna[kelas]

        def fungsi(word=None, font_size=None, position=None, orientation=None, random_state=None, **kw):
            return f"hsl({hue}, {sat + 14}%, {random_state.randint(20, 42)}%)"

        wc = WordCloud(width=800, height=380, background_color=LATAR, max_words=60,
                       color_func=fungsi, random_state=42, prefer_horizontal=0.92)
        hasil[kelas] = wc.generate_from_frequencies(w).to_image()
    return hasil


# =============================================================================
# 2. GRAFIK
# =============================================================================
def _gaya(ax):
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    for sisi in ("left", "bottom"):
        ax.spines[sisi].set_color(GARIS)
    ax.tick_params(colors="#3F4E46", labelsize=9)
    ax.yaxis.grid(True, color="#DEE5E0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(LATAR)


def _fig(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(LATAR)
    return fig, ax


def tampil(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def fig_distribusi(hitung, judul=None):
    nilai = [int(hitung.get(k, 0)) for k in LABELS]
    total = max(sum(nilai), 1)
    fig, ax = _fig(6.4, 3.6)
    bars = ax.bar(LABELS, nilai, color=[PALET[k] for k in LABELS], width=0.5)
    for b, v in zip(bars, nilai):
        ax.text(b.get_x() + b.get_width() / 2, v + max(nilai) * 0.015,
                f"{id_num(v)}\n({id_pct(v / total * 100, 1)}%)",
                ha="center", va="bottom", fontsize=9, color=TINTA)
    ax.set_ylim(0, max(nilai) * 1.25)
    ax.set_ylabel("Jumlah data", fontsize=9, color="#3F4E46")
    if judul:
        ax.set_title(judul, fontsize=11, color=HIJAU, loc="left", fontweight="bold")
    _gaya(ax)
    fig.tight_layout()
    return fig


def fig_split(n_train, n_test):
    total = n_train + n_test
    fig, ax = _fig(5.2, 3.2)
    bars = ax.bar(["Data Training", "Data Testing"], [n_train, n_test],
                  color=[HIJAU, HIJAU_MUDA], width=0.45)
    for b, v in zip(bars, [n_train, n_test]):
        ax.text(b.get_x() + b.get_width() / 2, v + total * 0.015,
                f"{id_num(v)}\n({id_pct(v / total * 100, 1)}%)", ha="center", fontsize=9, color=TINTA)
    ax.set_ylim(0, n_train * 1.25)
    _gaya(ax)
    fig.tight_layout()
    return fig


def fig_nilai_k(tabel, terbaik):
    fig, ax = _fig(6.2, 3.4)
    ks = [f"K = {int(k)}" for k in tabel["K"]]
    akurasi = list(tabel["Accuracy"])
    warna = [HIJAU if int(k) == terbaik else HIJAU_MUDA for k in tabel["K"]]
    bars = ax.bar(ks, akurasi, color=warna, width=0.5)
    for b, a in zip(bars, akurasi):
        ax.text(b.get_x() + b.get_width() / 2, a + 1.0, f"{id_pct(a)}%", ha="center", fontsize=9, color=TINTA)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Akurasi (%)", fontsize=9, color="#3F4E46")
    _gaya(ax)
    fig.tight_layout()
    return fig


def fig_confusion(cm, judul, persen=False):
    cm = np.array(cm, dtype=float)
    if persen:
        cm = cm / cm.sum(axis=1, keepdims=True) * 100
    peta = LinearSegmentedColormap.from_list("hijau", ["#FFFFFF", HIJAU])
    fig, ax = _fig(5.4, 4.4)
    # PowerNorm agar sel bernilai kecil tetap terlihat di samping sel yang sangat besar
    ax.imshow(cm, cmap=peta, norm=PowerNorm(gamma=0.45, vmin=0, vmax=cm.max()))
    ambang = cm.max() * 0.35
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            teks = f"{cm[i, j]:.1f}%".replace(".", ",") if persen else str(int(cm[i, j]))
            ax.text(j, i, teks, ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if cm[i, j] > ambang else TINTA)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(LABELS, fontsize=9)
    ax.set_yticklabels(LABELS, fontsize=9)
    ax.set_xlabel("Hasil Prediksi", fontsize=10)
    ax.set_ylabel("Kelas Aktual", fontsize=10)
    ax.set_title(judul, fontsize=11, color=HIJAU, fontweight="bold", loc="left")
    for sisi in ax.spines.values():
        sisi.set_visible(False)
    fig.tight_layout()
    return fig


def fig_kata_khas(bobot, kelas):
    """Cadangan bila library wordcloud tidak tersedia."""
    top = sorted(bobot.items(), key=lambda x: x[1], reverse=True)[:15][::-1]
    fig, ax = _fig(6.2, 4.2)
    ax.barh([w for w, _ in top], [v for _, v in top], color=PALET[kelas])
    ax.xaxis.grid(True, color="#DEE5E0")
    ax.yaxis.grid(False)
    _gaya(ax)
    ax.yaxis.grid(False)
    fig.tight_layout()
    return fig


# =============================================================================
# 3. TAMPILAN
# =============================================================================
CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }}
h1, h2, h3 {{ color: {HIJAU}; letter-spacing: -0.01em; }}
h3 {{ font-size: 1.12rem; margin-top: 1.5rem; font-weight: 650; }}
.hdr {{ background: {HIJAU}; color: #FFFFFF; padding: 20px 26px 18px 26px; border-radius: 4px;
        margin-bottom: 20px; border-bottom: 4px solid {TERAKOTA}; }}
.hdr .ttl {{ font-size: 1.5rem; font-weight: 700; line-height: 1.25; margin: 0; color: #FFFFFF; }}
.hdr .sub {{ font-size: 0.92rem; color: #D6E4DB; margin-top: 6px; }}
.note {{ border-left: 4px solid {HIJAU}; background: #E8EEE9; padding: 10px 14px; border-radius: 3px;
        font-size: 0.9rem; color: {TINTA}; margin: 8px 0 14px 0; }}
[data-testid="stSidebar"] {{ background: #E3EAE5; border-right: 1px solid {GARIS}; }}
.brand {{ font-weight: 700; color: {HIJAU}; font-size: 1.05rem; line-height: 1.3; }}
.brand small {{ display: block; font-weight: 400; color: #4F6158; font-size: 0.78rem; margin-top: 4px; }}
[data-testid="stMetric"] {{ background: #FFFFFF; border: 1px solid {GARIS}; border-radius: 4px;
        padding: 12px 16px; }}
[data-testid="stMetricValue"] {{ color: {HIJAU}; }}
[data-testid="stMetricLabel"] {{ color: #4F6158; }}
</style>
"""


def header(judul, deskripsi):
    st.markdown(
        f'<div class="hdr"><p class="ttl">{judul}</p><div class="sub">{deskripsi}</div></div>',
        unsafe_allow_html=True,
    )


def catatan(teks):
    st.markdown(f'<div class="note">{teks}</div>', unsafe_allow_html=True)


def tabel(df):
    st.dataframe(df, hide_index=True, use_container_width=True)


# =============================================================================
# 4. HALAMAN
# =============================================================================
def halaman_ringkasan():
    h = hitung_hasil()
    header("Ringkasan Penelitian", JUDUL)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Data", id_num(h["n_total"]))
    k2.metric("Akurasi Model", id_pct(h["akurasi"]) + "%")
    k3.metric("Nilai K Terbaik", h["k_terbaik"])
    k4.metric("Jumlah Fitur TF-IDF", id_num(h["n_fitur"]))

    kiri, kanan = st.columns([1.15, 1])
    with kiri:
        st.markdown("### Distribusi Pola Dukungan")
        tampil(fig_distribusi(h["distribusi"]))
    with kanan:
        st.markdown("### Konfigurasi Model")
        tabel(pd.DataFrame({
            "Parameter": ["Algoritma", "Pembobotan fitur", "Pembagian data", "Nilai K diuji",
                          "Nilai K terbaik", "weights", "metric"],
            "Nilai": ["K-Nearest Neighbor", "TF-IDF", "80% training : 20% testing",
                      ", ".join(map(str, DAFTAR_K)), str(h["k_terbaik"]), "distance", "cosine"],
        }))

    st.markdown("### Tahapan Penelitian")
    tabel(pd.DataFrame({
        "Tahap": ["1. Preprocessing", "2. Pelabelan", "3. Pembobotan", "4. Pembagian data",
                  "5. Klasifikasi", "6. Evaluasi"],
        "Keterangan": [
            "Cleaning, case folding, tokenizing, stopword removal, dan stemming (Sastrawi)",
            "Pelabelan otomatis berbasis aturan (lexicon dukungan kandidat): Mendukung, Tidak Mendukung, Netral",
            "TF-IDF pada teks hasil stemming",
            f"80% training ({id_num(h['n_train'])} data) dan 20% testing ({id_num(h['n_test'])} data), stratified",
            f"KNN dengan K = {', '.join(map(str, DAFTAR_K))}; K terbaik = {h['k_terbaik']} (weights = distance, metric = cosine)",
            "Confusion matrix, accuracy, precision, recall, dan F1-score",
        ],
    }))


def halaman_dataset():
    h = hitung_hasil()
    df = muat_data()
    header("Dataset Penelitian", "Komposisi data X yang digunakan pada penelitian.")

    kiri, kanan = st.columns([1, 1.2])
    total = h["n_total"]
    with kiri:
        st.markdown("### Distribusi Kelas")
        tabel(pd.DataFrame({
            "Kelas": LABELS,
            "Jumlah": [id_num(h["distribusi"][k]) for k in LABELS],
            "Persentase": [id_pct(h["distribusi"][k] / total * 100) + "%" for k in LABELS],
        }))
        st.markdown("### Pembagian Data")
        tabel(pd.DataFrame({
            "Subset": ["Training (80%)", "Testing (20%)", "Total"],
            "Jumlah": [id_num(h["n_train"]), id_num(h["n_test"]), id_num(total)],
        }))
        st.caption("train_test_split(test_size=0.20, random_state=3, stratify=label)")
    with kanan:
        tampil(fig_distribusi(h["distribusi"], "Jumlah data per kelas"))

    st.markdown("### Data Penelitian")
    kolom = [c for c in ["created_at", "username", "full_text", "label"] if c in df.columns]
    st.dataframe(df[kolom].reset_index(drop=True), height=420, use_container_width=True)
    st.caption(f"{id_num(total)} baris data.")


def halaman_preprocessing():
    df = muat_data()
    header("Hasil Preprocessing", "Tahapan pembersihan teks yang diterapkan pada data penelitian.")
    tabel(pd.DataFrame({
        "Tahap": ["Cleaning", "Case Folding", "Tokenizing", "Stopword Removal", "Stemming"],
        "Proses": [
            "Menghapus RT, URL, mention, angka, tanda baca, dan emoji; hashtag dipecah menjadi kata",
            "Mengubah seluruh huruf menjadi huruf kecil",
            "Memecah teks menjadi token berdasarkan spasi",
            "Menghapus stopword (Sastrawi); kata negasi tidak, belum, tanpa dipertahankan",
            "Mengubah kata ke bentuk dasar (Sastrawi); pengecualian: pemilu, pernyataan, putaran",
        ],
    }))

    st.markdown("### Contoh Hasil per Tahap")
    kolom = [c for c in ["full_text", "cleaning", "case_folding", "tokenizing", "stopword", "stemming"]
             if c in df.columns]
    st.dataframe(df[kolom].head(10), height=380, use_container_width=True)

    st.markdown("### Rata-rata Jumlah Kata per Dokumen")
    tahap = [c for c in ["tokenizing", "stopword", "stemming"] if c in df.columns]
    tabel(pd.DataFrame({
        "Tahap": tahap,
        "Rata-rata kata": [id_pct(df[c].fillna("").astype(str).str.split().str.len().mean()) for c in tahap],
    }))


def halaman_tfidf():
    h = hitung_hasil()
    header("TF-IDF dan WordCloud", "Pembobotan kata dan kata khas pada tiap kelas pola dukungan.")

    c1, c2 = st.columns(2)
    c1.metric("Jumlah Dokumen", id_num(h["n_total"]))
    c2.metric("Jumlah Kata Unik", id_num(h["n_fitur"]))

    st.markdown("### 20 Kata dengan Bobot TF-IDF Tertinggi")
    tabel(tabel_tfidf().head(20))
    st.caption("TF = frekuensi total kata, DF = jumlah dokumen yang memuat kata, "
               "IDF = log10(N / DF), TF-IDF = TF x IDF.")

    st.markdown("### Kata Khas per Kelas")
    try:
        gambar = gambar_wordcloud()
    except ImportError:
        gambar = None
    bobot = bobot_kata_khas()
    tab = st.tabs(LABELS)
    for t, kelas in zip(tab, LABELS):
        with t:
            if gambar is not None and kelas in gambar:
                st.image(gambar[kelas], use_container_width=True)
            elif bobot.get(kelas):
                tampil(fig_kata_khas(bobot[kelas], kelas))
            else:
                st.info("Tidak ada kata yang memenuhi kriteria.")
    st.caption("Kata khas: kata yang lebih menonjol pada suatu kelas dibanding kelas lain "
               "(frekuensi minimal 5 kali di seluruh data).")


def halaman_knn():
    h = hitung_hasil()
    header("Klasifikasi dan Pengujian KNN", "Penentuan nilai K dan konfigurasi model KNN final.")

    kiri, kanan = st.columns([1.25, 1])
    t = h["tabel_k"]
    with kiri:
        st.markdown("### Hasil Pengujian Nilai K")
        tampil_k = pd.DataFrame({
            "Nilai K": t["K"].astype(int),
            "Accuracy": t["Accuracy"].map(lambda v: id_pct(v) + "%"),
            "Precision (macro)": t["Precision (macro)"].map(lambda v: id_pct(v) + "%"),
            "Recall (macro)": t["Recall (macro)"].map(lambda v: id_pct(v) + "%"),
            "F1 (macro)": t["F1 (macro)"].map(lambda v: id_pct(v) + "%"),
            "Keterangan": ["Terbaik" if int(k) == h["k_terbaik"] else "" for k in t["K"]],
        })
        tabel(tampil_k)
        st.markdown("### Model KNN Final")
        tabel(pd.DataFrame({
            "Parameter": ["n_neighbors", "weights", "metric", "Data latih", "Data uji", "Akurasi"],
            "Nilai": [h["k_terbaik"], "distance", "cosine", id_num(h["n_train"]),
                      id_num(h["n_test"]), id_pct(h["akurasi"]) + "%"],
        }))
    with kanan:
        tampil(fig_nilai_k(t, h["k_terbaik"]))

    st.markdown("### Komposisi Data Latih dan Data Uji per Kelas")
    latih = {k: h["distribusi"][k] - h["dist_uji"][k] for k in LABELS}
    kiri2, kanan2 = st.columns([1.2, 1])
    with kiri2:
        tabel(pd.DataFrame({
            "Kelas": LABELS,
            "Data Latih": [id_num(latih[k]) for k in LABELS],
            "Data Uji": [id_num(h["dist_uji"][k]) for k in LABELS],
            "Total": [id_num(h["distribusi"][k]) for k in LABELS],
        }))
    with kanan2:
        tampil(fig_split(h["n_train"], h["n_test"]))


def halaman_evaluasi():
    h = hitung_hasil()
    header("Evaluasi Model", f"Hasil evaluasi KNN (K = {h['k_terbaik']}) pada {id_num(h['n_test'])} data uji.")
    st.metric("Accuracy", id_pct(h["akurasi"]) + "%")

    kiri, kanan = st.columns(2)
    with kiri:
        tampil(fig_confusion(h["cm"], f"Confusion Matrix KNN (K = {h['k_terbaik']})"))
    with kanan:
        tampil(fig_confusion(h["cm"], "Ternormalisasi (% per kelas aktual)", persen=True))

    st.markdown("### Precision, Recall, dan F1-Score")
    m = h["metrik"].copy()
    for k in ("Precision", "Recall", "F1-Score"):
        m[k] = m[k].map(lambda v: id_pct(v) + "%")
    tabel(m)
    mp, mr, mf = h["macro"]
    st.caption(f"Rata-rata makro: Precision {id_pct(mp)}%, Recall {id_pct(mr)}%, F1-Score {id_pct(mf)}%.")

    st.markdown("### Komponen TP, FP, FN, dan TN per Kelas")
    tabel(h["komponen"])

    st.markdown("### Catatan Hasil")
    terbaik = h["metrik"].sort_values("F1-Score", ascending=False)
    terendah = h["metrik"].sort_values("F1-Score").iloc[0]
    st.markdown(
        f"- Kelas **{terbaik.iloc[0]['Kelas']}** memiliki kinerja tertinggi "
        f"(F1-score {id_pct(terbaik.iloc[0]['F1-Score'])}%).\n"
        f"- Kelas **{terendah['Kelas']}** memiliki F1-score terendah ({id_pct(terendah['F1-Score'])}%); "
        f"jumlah datanya {id_num(h['distribusi'][terendah['Kelas']])} dari {id_num(h['n_total'])} data, "
        "sehingga model cenderung memprediksi kelas Netral."
    )


# =============================================================================
# 5. NAVIGASI
# =============================================================================
MENU = {
    "Ringkasan": halaman_ringkasan,
    "Dataset Penelitian": halaman_dataset,
    "Hasil Preprocessing": halaman_preprocessing,
    "TF-IDF dan WordCloud": halaman_tfidf,
    "Klasifikasi dan Pengujian KNN": halaman_knn,
    "Evaluasi Model": halaman_evaluasi,
}


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            '<div class="brand">Dashboard KNN<small>Pola Dukungan Kandidat Presiden 2024 - Data X</small></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        halaman = st.radio("Menu", list(MENU.keys()), label_visibility="collapsed")
    if not FILE_DATA.exists():
        st.error("File data/dataset_berlabel.xlsx tidak ditemukan. Pastikan folder data ikut diunggah ke GitHub.")
        return
    MENU[halaman]()


main()
