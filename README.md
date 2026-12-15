# Optimasi Parameter SVR dengan Genetic Algorithm dan Simulated Annealing

Aplikasi web untuk mencari nilai C, γ, dan ε pada Support Vector Regression (SVR) dengan Genetic Algorithm (GA), Simulated Annealing (SA), dan gabungan keduanya, lalu membandingkan hasilnya.

Seluruh kode dan penjelasannya ada di **[Tuning_SVR_GA_SA.ipynb](Tuning_SVR_GA_SA.ipynb)**.

## Isi folder

| Nama | Isi |
|---|---|
| `Tuning_SVR_GA_SA.ipynb` | Algoritma, eksperimen, hasil, dan kode aplikasi |
| `app.py` | Kode aplikasi untuk Streamlit, dibuat otomatis oleh sel terakhir notebook |
| `data/` | Data contoh |
| `gambar/` | Foto cover aplikasi |
| `hasil/` | Hasil eksperimen yang dibaca notebook dan aplikasi |
| `requirements.txt` | Paket Python untuk aplikasi |
| `requirements-notebook.txt` | Paket Python untuk aplikasi dan notebook |
| `buka_notebook.bat` | Pembuka notebook di Windows |
| `.streamlit/` | Pengaturan tampilan aplikasi |

## Menjalankan di komputer sendiri

Pasang Python 3.12 atau lebih baru.

**Windows, lewat notebook:** klik dua kali `buka_notebook.bat`. Pemakaian pertama butuh internet dan beberapa menit. Setelah notebook terbuka, jalankan sel terakhir untuk membuka aplikasi. Jangan tutup jendela hitam selama dipakai.

**Semua sistem operasi, hanya aplikasinya:**

```
pip install -r requirements.txt
streamlit run app.py
```

Grafik di notebook disimpan sebagai gambar, sehingga menjalankan ulang notebook membutuhkan Google Chrome atau Microsoft Edge.

## Metode singkat

- Model: SVR kernel RBF dengan parameter default, GA-SVR, SA-SVR, dan GA-SA-SVR.
- Fungsi objektif: rata-rata RMSE dari 5-fold cross-validation pada data latih (80%).
- Ukuran kebaikan model: RMSE, MAE, dan R² pada data uji (20%).
- Uji komparasi: Friedman pada 30 ulangan, dengan uji lanjut Wilcoxon signed-rank dan koreksi Holm.
- Rentang: C 0,1 sampai 1000; γ 0,01 sampai 10; ε 0,001 sampai 0,1 (skala log).
- Stopping criteria: berhenti saat konvergen, yaitu jika CV-RMSE tidak turun lebih dari 0,1% selama 100 evaluasi berturut-turut (batas pengaman 1.000 evaluasi).

## Rujukan utama

- Talbi, E.-G. (2009). *Metaheuristics: From Design to Implementation*. John Wiley & Sons.

## Sumber data contoh dan foto

- Concrete Compressive Strength: Yeh, I.-C. (1998). *Cement and Concrete Research*, 28(12), 1797-1808. UCI Machine Learning Repository.
- Wine Quality: Cortez, P., dkk. (2009). *Decision Support Systems*, 47(4), 547-553. UCI Machine Learning Repository.
- SCM-based concrete: kumpulan data dari berbagai publikasi.
- Foto cover: Carlos Muza, "Statistics on a laptop", Unsplash melalui Wikimedia Commons (CC0).
