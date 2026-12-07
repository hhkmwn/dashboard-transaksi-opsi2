# Modul data mining untuk Dashboard Monitoring Transaksi Opsi 2 dan 3.
# K-Means mengelompokkan 15 provinsi berdasarkan tiga fitur per provinsi:
# jumlah transaksi, tingkat gagal (%), dan rata-rata transaksi (Rp).
# Modul ini tidak memakai Streamlit, supaya bisa dites langsung dengan Python.
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

LABEL_RISIKO = ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"]


def agregat_provinsi(df):
    """Agregasi per provinsi: jumlah, gagal, tingkat gagal (%), rata-rata (Rp)."""
    ag = df.groupby("Provinsi").agg(
        Jumlah=("No", "count"),
        Gagal=("Status Transaksi", lambda s: (s == "Gagal").sum()),
        Rata_Rata=("Total Transaksi", "mean"),
    ).reset_index()
    ag["Tingkat Gagal"] = ag["Gagal"] / ag["Jumlah"] * 100
    ag["Rata_Rata"] = ag["Rata_Rata"].round(0)
    return ag


def cluster_provinsi(df):
    """K-Means (k=3) pada provinsi.

    Mengembalikan (ag, profil). ag adalah DataFrame provinsi dengan kolom
    Provinsi, Jumlah, Gagal, Tingkat Gagal, Rata_Rata, Cluster, dan Label.
    Label diurutkan berdasarkan rata-rata tingkat gagal cluster, naik:
    Risiko Rendah, Risiko Sedang, Risiko Tinggi. profil adalah DataFrame
    rata-rata ketiga fitur per label. Kalau provinsi kurang dari 3,
    clustering dilewati: ag tanpa kolom Cluster dan Label, profil kosong.
    """
    ag = agregat_provinsi(df)
    if len(ag) < 3:
        return ag, pd.DataFrame()
    # Urutkan provinsi menurut kemunculan pertama di data, supaya pemilihan
    # pusat awal sama persis dengan versi web (JavaScript): pusat awal adalah
    # provinsi dengan tingkat gagal terendah, tertinggi, dan median.
    urutan = {p: i for i, p in enumerate(dict.fromkeys(df["Provinsi"]))}
    ag["urutan"] = ag["Provinsi"].map(urutan)
    ag = ag.sort_values("urutan").drop(columns="urutan").reset_index(drop=True)
    fitur = ag[["Jumlah", "Tingkat Gagal", "Rata_Rata"]].to_numpy(dtype=float)
    x = StandardScaler().fit_transform(fitur)
    tg = ag["Tingkat Gagal"].to_numpy(dtype=float)
    idx = np.argsort(tg, kind="stable")
    n = len(ag)
    init = x[[idx[0], idx[n - 1], idx[n // 2]]]
    km = KMeans(n_clusters=3, init=init, n_init=1)
    ag["Cluster"] = km.fit_predict(x)
    urut = (
        ag.groupby("Cluster")["Tingkat Gagal"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    pemetaan = {c: LABEL_RISIKO[i] for i, c in enumerate(urut)}
    ag["Label"] = ag["Cluster"].map(pemetaan)
    profil = (
        ag.groupby("Label")
        .agg(
            Jumlah_Provinsi=("Provinsi", "count"),
            Rata_Jumlah=("Jumlah", "mean"),
            Rata_Tingkat_Gagal=("Tingkat Gagal", "mean"),
            Rata_Rata_Transaksi=("Rata_Rata", "mean"),
        )
        .reset_index()
    )
    urutan_label = {label: i for i, label in enumerate(LABEL_RISIKO)}
    profil["urutan"] = profil["Label"].map(urutan_label)
    profil = profil.sort_values("urutan").drop(columns="urutan")
    profil = profil.reset_index(drop=True)
    return ag, profil


def tafsiran_cluster(ag, profil):
    """Tafsiran 2-3 kalimat dari hasil clustering, dihitung dari data."""
    if len(ag) < 3 or profil.empty:
        return "Provinsi yang terfilter kurang dari 3, clustering dilewati."
    teratas = ag.sort_values("Tingkat Gagal", ascending=False).iloc[0]
    tinggi = profil[profil["Label"] == "Risiko Tinggi"].iloc[0]
    rendah = profil[profil["Label"] == "Risiko Rendah"].iloc[0]
    persen = lambda n: f"{n:.1f}".replace(".", ",")
    return (
        f"Provinsi dengan tingkat gagal tertinggi adalah {teratas['Provinsi']} "
        f"sebesar {persen(teratas['Tingkat Gagal'])} persen, "
        f"masuk cluster {teratas['Label']}. "
        f"Cluster Risiko Tinggi berisi {int(tinggi['Jumlah_Provinsi'])} provinsi "
        f"dengan rata-rata tingkat gagal {persen(tinggi['Rata_Tingkat_Gagal'])} persen, "
        f"sedangkan cluster Risiko Rendah hanya {persen(rendah['Rata_Tingkat_Gagal'])} persen. "
        f"Perbaikan layanan sebaiknya diprioritaskan ke provinsi di cluster Risiko Tinggi."
    )
