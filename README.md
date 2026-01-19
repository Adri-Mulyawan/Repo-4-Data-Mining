# Supervised Learning – Regression Analysis
## Game of Thrones Episode Dataset

### 📌 Deskripsi Proyek
Repository ini berisi implementasi **Supervised Learning (Regression)** untuk menganalisis dan memprediksi **IMDb Rating** episode serial *Game of Thrones* menggunakan berbagai metrik episode dan penilaian kritikus.

---

### 📂 Dataset
**Nama dataset:** Game_of_Thrones.csv  
**Jumlah data:** 73 episode  
**Unit analisis:** 1 baris = 1 episode

**Variabel utama:**
- Season
- Running Time (Minutes)
- IMDb Rating (Target)
- Rotten Tomatoes Rating (%)
- Metacritic Ratings
- U.S. Viewers (Millions)

---

### 🎯 Tujuan Analisis
- Memprediksi IMDb Rating episode
- Membandingkan beberapa model regresi
- Menginterpretasikan pengaruh setiap fitur
- Mengevaluasi keterbatasan model

---

### 🔧 Preprocessing
- Seleksi fitur numerik
- Konversi tipe data
- Penghapusan missing values
- Train/Test split (80/20)

---

### 🤖 Modeling
Model yang digunakan:
- Simple Linear Regression
- Multiple Linear Regression
- Ridge Regression
- Lasso Regression

---

### 📊 Evaluasi
Metrik evaluasi:
- R²
- MAE
- RMSE

---

### ▶️ Cara Menjalankan Program
```bash
pip install -r requirements.txt
python SupervisedLearning.py --path Game_of_Thrones.csv
