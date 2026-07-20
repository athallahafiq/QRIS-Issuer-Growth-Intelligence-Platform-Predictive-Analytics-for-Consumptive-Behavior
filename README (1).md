# Customer Consumptiveness Predictor — Streamlit Dashboard

Dashboard prediksi tingkat konsumtivitas customer (Low / Medium) menggunakan model **Logistic Regression**.

## 📁 Struktur Folder
```
dashboard/
├── app.py                 # Kode utama Streamlit
├── logistic_model.pkl     # Model Logistic Regression (hasil training)
├── scaler.pkl             # StandardScaler untuk normalisasi input
├── label_encoder.pkl      # LabelEncoder untuk decode kelas
└── requirements.txt       # Daftar dependency
```

## ⚙️ Cara Menjalankan (Lokal)
1. Buat virtual environment (opsional tapi disarankan):
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```
2. Install dependency:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
4. Buka browser di `http://localhost:8501`

## ☁️ Deployment ke Streamlit Community Cloud
1. Push folder ini (termasuk file `.pkl`) ke repository GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), hubungkan repo.
3. Set **Main file path** ke `app.py`.
4. Deploy.

> **Catatan versi scikit-learn**: model dibuat dengan scikit-learn 1.6.1. Pastikan
> versi scikit-learn di environment deployment sama atau kompatibel agar tidak
> muncul `InconsistentVersionWarning` / hasil prediksi tidak konsisten. Sesuaikan
> `requirements.txt` jika perlu (`scikit-learn==1.6.1`).

## 🧾 Parameter Input
| Parameter | Deskripsi | Rentang |
|---|---|---|
| frekuensi_trx_per_week | Frekuensi transaksi per minggu | 0 – 500 |
| merchant_diversity | Rasio variasi merchant | 0 – 1 |
| mcc_diversity | Rasio variasi kategori (MCC) | 0 – 1 |
| primer_ratio | Rasio belanja primer | 0 – 1 |
| tersier_ratio | Rasio belanja tersier | 0 – 1 |
| premium_ratio | Rasio transaksi premium | 0 – 1 |

## 📊 Performa Model
- Akurasi (test set): **94.4%**
- Kelas target: `Low`, `Medium`
