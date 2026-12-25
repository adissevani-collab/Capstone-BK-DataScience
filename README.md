# Capstone-BK-DataScience

## Prediksi Pengajuan Retur Pesanan E-Commerce

Proyek ini merupakan Capstone Project Bimbingan Karir Data Science yang bertujuan membangun model *machine learning* untuk memprediksi kemungkinan pengajuan retur pada pesanan e-commerce.

### Tujuan
Membangun model klasifikasi yang dapat memperkirakan apakah suatu pesanan berpotensi diajukan retur berdasarkan karakteristik pelanggan, produk, pembayaran, dan pengiriman.

### Dataset
- Nama dataset: `BK_DS_Ecommerce_Return.csv`
- Jumlah data: 25.000 baris
- Target: `return_requested`

### Metode
Tahapan pengerjaan meliputi:
1. Exploratory Data Analysis (EDA).
2. Direct Modeling.
3. Preprocessing Data.
4. Hyperparameter Tuning.
5. Evaluasi dan perbandingan sembilan model.
6. Pemilihan model terbaik.
7. Deployment menggunakan Streamlit.

### Model Terbaik
- Algoritma: Random Forest
- Skenario: Tuning
- Accuracy: 90,26%
- Precision: 90,37%
- Recall: 68,32%
- F1-Score: 77,81%

### Aplikasi Deployment
Aplikasi prediksi dapat diakses melalui tautan berikut:

[Prediksi Pengajuan Retur Pesanan E-Commerce](https://capstone-bk-datascience-fp25eogfv5qocw6ekkwbqe.streamlit.app/)

### Struktur Repository
- `CAPSTONE_PROJECT...ipynb`: Notebook pengerjaan proyek.
- `app.py`: Source code aplikasi Streamlit.
- `best_return_pipeline.joblib`: Model machine learning untuk deployment.
- `requirements.txt`: Daftar library yang dibutuhkan.

### Teknologi
Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn, Joblib, dan Streamlit.
