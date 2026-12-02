# Dashboard KNN - Pola Dukungan Kandidat Presiden 2024

Dashboard hasil penelitian: *Implementasi K-Nearest Neighbor (KNN) dalam Mengidentifikasi
Pola Dukungan terhadap Kandidat Presiden 2024 berdasarkan Data X*.

Dashboard hanya menampilkan hasil. Semua angka dihitung dari `data/dataset_berlabel.xlsx`
dengan langkah yang sama seperti notebook (TF-IDF, split 80:20, `random_state=3`, KNN
`weights=distance`, `metric=cosine`).

## Isi folder

```
dashboard_knn/
├── app.py                    # seluruh kode dashboard
├── requirements.txt          # daftar library
├── data/
│   └── dataset_berlabel.xlsx # dataset berlabel (1.997 data)
└── .streamlit/
    └── config.toml           # tema warna hijau
```

## Menjalankan di komputer

```
pip install -r requirements.txt
streamlit run app.py
```

## Menyambungkan ke Streamlit Community Cloud

1. Unggah seluruh isi folder ini ke repository GitHub (folder `data` dan `.streamlit` ikut).
2. Buka https://share.streamlit.io, pilih **Create app**, lalu pilih repository tersebut.
3. Isi **Main file path** dengan `app.py`, lalu **Deploy**.

Streamlit Cloud membaca `requirements.txt` dan memasang library secara otomatis.
