# Dashboard Monitoring Transaksi: Opsi 2

Tugas Besar Grafik dan Visualisasi Data (H555K). Dashboard v2 lengkap
ditambah Data Mining: K-Means mengelompokkan 15 provinsi berdasarkan jumlah
transaksi, tingkat gagal, dan rata-rata transaksi menjadi cluster Risiko
Rendah, Risiko Sedang, dan Risiko Tinggi.

## Cara menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Lalu buka http://localhost:8501. Upload file CSV atau Excel baru lewat sidebar.

## File

- app.py: aplikasi Streamlit
- mining.py: K-Means (scikit-learn)
- peta.py: peta Folium di atas ubin Google Maps
- dummy_transaksi.csv: data (1.000 baris, 1-31 Januari 2026)
- indonesia.geojson: peta 34 provinsi
- index.html: versi web interaktif (filter dan K-Means berjalan di browser)
- logo-undira.jpg

## Tautan (dibuat terpisah)

- Repo: https://github.com/hhkmwn/dashboard-transaksi-opsi2
- Situs: https://hhkmwn.github.io/dashboard-transaksi-opsi2/
