---
title: Multilingual Customer Feedback Intelligence
emoji: 💬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---

# Multilingual Customer Feedback Intelligence

**FSB Advanced AI Engineering — Kelompok 1**

Aplikasi analisis sentimen multibahasa yang mengevaluasi pendekatan machine learning konvensional dan Transformer pada tiga bahasa: Indonesian, English, dan Javanese.

**Scope implementasi saat ini menggunakan NusaX-Senti.** Pengembangan dataset feedback pelanggan telekomunikasi, termasuk MyXL, belum dilakukan dalam eksperimen ini karena keterbatasan waktu dan ditempatkan sebagai future project.

> **Status:** Metrik Track A dan Track B yang dilaporkan di README ini berasal dari eksperimen NusaX-Senti. Project ini belum melakukan training atau evaluasi menggunakan MyXL dan belum membuktikan performa pada feedback pelanggan telekomunikasi. Konfigurasi Docker bukan bukti bahwa aplikasi sudah tersedia pada URL publik.

## 1. Project Overview

Project ini mengklasifikasikan teks ke dalam tiga kelas sentimen:

- **Positive**
- **Negative**
- **Neutral**

Bahasa yang didukung:

| Kode | Bahasa |
|---|---|
| `ind` | Indonesian |
| `eng` | English |
| `jav` | Javanese |

Aplikasi menerima teks dan pilihan bahasa, kemudian menghasilkan label sentimen serta confidence score.

### Objectives

1. Menyiapkan dataset multibahasa yang konsisten.
2. Membandingkan baseline machine learning konvensional dengan Transformer.
3. Mengukur performa menggunakan metrik klasifikasi, terutama Macro-F1.
4. Memilih model berdasarkan validation dan melaporkan performa pada test set.
5. Mengintegrasikan model terpilih ke aplikasi MVP.

## 2. Project Scope

Versi project saat ini berfokus pada tiga bahasa dan tiga kelas sentimen menggunakan NusaX-Senti. Dengan demikian, hasil yang dilaporkan merupakan hasil benchmark multibahasa umum, bukan hasil evaluasi khusus domain telekomunikasi.

Project ini belum menggunakan MyXL atau dataset feedback pelanggan operator telekomunikasi lainnya. Karena itu, hasil NusaX-Senti tidak boleh ditafsirkan sebagai bukti bahwa model telah divalidasi pada konteks produk, layanan, jaringan, paket data, billing, atau aplikasi mobile operator.

Label `jav` pada NusaX-Senti adalah bahasa Jawa sebagaimana direpresentasikan dalam dataset tersebut. Label itu **tidak berarti dialek Jawa Timuran** dan tidak boleh dipakai untuk mengklaim dukungan khusus Jawa Timuran.

## 3. Dataset

Project menggunakan dua dataset yang saling melengkapi, tetapi memiliki fungsi berbeda.

### 3.1 NusaX-Senti — Multilingual General-Domain Benchmark

NusaX-Senti digunakan sebagai benchmark sentimen multibahasa umum untuk eksperimen awal Track A dan Track B. Dataset ini bukan kumpulan feedback khusus pelanggan operator telekomunikasi.

Sumber dataset:

- Repository: https://github.com/IndoNLP/nusax
- Hugging Face: https://huggingface.co/datasets/indonlp/NusaX-senti

Struktur data per bahasa:

```text
data/
├── ind/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── eng/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── jav/
    ├── train.csv
    ├── validation.csv
    └── test.csv
```

Setiap split memuat teks dan label yang digunakan pipeline eksperimen.

### 3.2 NusaX-Senti data split

| Split | Sampel per bahasa |
|---|---:|
| Train | 500 |
| Validation | 100 |
| Test | 400 |
| **Total** | **1.000** |

Total dataset untuk tiga bahasa adalah 3.000 sampel.

Validation digunakan untuk pemilihan model dan konfigurasi. Test digunakan untuk evaluasi akhir, bukan untuk tuning. Jangan menggabungkan data lintas bahasa atau membuat ulang split secara acak tanpa mendokumentasikan perubahan metodologi.

### 3.3 NusaX-Senti labels

```text
negative
neutral
positive
```

### 3.4 MyXL and Telecommunications Domain — Future Project

MyXL belum digunakan pada eksperimen yang dilaporkan dalam README ini. Dataset MyXL dan pengembangan sentiment analysis yang berfokus pada feedback pelanggan telekomunikasi merupakan rencana pengembangan berikutnya, bukan bagian dari hasil Track A atau Track B saat ini.

Rencana future project dapat mencakup:
- audit sekitar 1.000 feedback MyXL berbahasa Indonesia yang telah dikumpulkan;
- pemeriksaan asal-usul dan kualitas label sentimen;
- penerjemahan feedback ke bahasa Inggris dan Jawa dengan mempertahankan maksud pelanggan;
- validasi terjemahan oleh pemeriksa manusia yang memahami bahasa sasaran dan konteks telekomunikasi;
- eksperimen domain adaptation atau fine-tuning dan evaluasi terpisah pada data MyXL.

Rencana tersebut belum boleh dianggap telah selesai. Setelah dikerjakan, dokumentasikan jumlah data yang benar-benar digunakan, status label, proses validasi terjemahan, split, konfigurasi eksperimen, dan hasil evaluasinya.

Terjemahan dari satu feedback sumber ke beberapa bahasa bukan sampel independen. Saat kelak membagi data, semua versi bahasa dari satu feedback sumber harus berada pada split yang sama untuk mencegah data leakage.

### 3.5 Dialect note — Javanese versus East Javanese

Bahasa Jawa pada NusaX-Senti tidak boleh dilaporkan sebagai dialek Jawa Timuran. Project saat ini tidak mengklaim telah mendukung atau mengevaluasi dialek Jawa Timuran.

Jika future project menetapkan Jawa Timuran sebagai target, variasi dialek harus dinyatakan secara eksplisit dan data perlu diperiksa oleh penutur yang memahami variasi tersebut. Pedoman penerjemahan/anotasi dan proses penyelesaian perbedaan juga perlu didokumentasikan. Sebelum validasi itu dilakukan, gunakan istilah umum **Javanese** sesuai dataset, bukan **East Javanese** atau **Jawa Timuran**.

## 4. Experimental Methodology

Dua jalur eksperimen model digunakan. Seluruh hasil Track A dan Track B yang dilaporkan dalam README ini berasal dari NusaX-Senti.

Project ini belum memiliki tahap eksperimen domain telekomunikasi berbasis MyXL. Penggunaan MyXL, validasi terjemahan, dan evaluasi domain merupakan future project dan hasilnya harus dilaporkan terpisah apabila kelak dilaksanakan.

### 4.1 Track A — Conventional Machine Learning

Track A menggunakan TF-IDF dan Logistic Regression dengan tiga konfigurasi fitur:

1. **Word TF-IDF** — word n-grams untuk menangkap kata dan kombinasi kata.
2. **Character TF-IDF** — character n-grams untuk menangkap pola karakter dan variasi ejaan.
3. **Combined TF-IDF** — menggabungkan fitur Word dan Character TF-IDF.

Track A berfungsi sebagai conventional ML baseline pada benchmark NusaX-Senti dan tetap dipertahankan sebagai pembanding serta jalur eksplorasi lanjutan. Eksperimen optimasi Track A tidak otomatis mengubah artefak model MVP.

### 4.2 Track B — Transformer

**Base model:** `FacebookAI/xlm-roberta-base`

Model XLM-RoBERTa di-fine-tune untuk klasifikasi tiga kelas sentimen pada masing-masing bahasa.

Konfigurasi eksperimen utama:

| Parameter | Nilai |
|---|---|
| Base model | `FacebookAI/xlm-roberta-base` |
| Maximum sequence length | 160 |
| Batch size | 2 |
| Gradient accumulation steps | 4 |
| Effective batch size | 8 |
| Epochs | 5 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Scheduler | Constant |
| Warmup ratio | 10% |
| Maximum gradient norm | 1.0 |
| Random seeds | 42, 100, 2026 |

Eksperimen multiseed pada hasil yang dilaporkan di README ini dilakukan menggunakan NusaX-Senti untuk ketiga bahasa. Checkpoint dipilih berdasarkan validation Macro-F1. Artefak model yang digunakan aplikasi disimpan terpisah sebagai model MVP.

MyXL tidak termasuk dalam training maupun evaluasi Track B yang dilaporkan di sini.

### 4.3 Rationale

Track A menyediakan baseline konvensional yang relatif ringan. Track B menguji kemampuan representasi multibahasa Transformer yang telah dipretraining. Perbandingan keduanya membantu mengukur manfaat pendekatan Transformer pada dataset dan konfigurasi eksperimen ini.

## 5. Evaluation Metrics and Protocol

Metrik evaluasi:

- **Accuracy:** proporsi prediksi benar dari seluruh sampel.
- **Macro Precision:** rata-rata precision setiap kelas dengan bobot sama.
- **Macro Recall:** rata-rata recall setiap kelas dengan bobot sama.
- **Macro-F1:** rata-rata F1-score setiap kelas dengan bobot sama.
- **Confusion Matrix:** jumlah prediksi benar dan salah untuk setiap kelas.

Macro-F1 menjadi metrik utama karena setiap kelas memperoleh bobot yang sama.

Protokol evaluasi:

1. Model dilatih menggunakan train split.
2. Validation split digunakan untuk memilih konfigurasi atau checkpoint.
3. Konfigurasi terpilih dievaluasi pada test split.
4. Test set tidak digunakan untuk pemilihan hyperparameter atau checkpoint.

Untuk Track B, hasil tiga seed diringkas dengan mean dan standard deviation. Nilai mean ± standard deviation menunjukkan variasi antar-run, bukan confidence interval.

## 6. Experimental Results

### 6.1 Track A — Baseline

Test Macro-F1 untuk baseline Combined TF-IDF:

| Bahasa | Combined TF-IDF Macro-F1 |
|---|---:|
| Indonesian | 0.7326 |
| English | 0.7213 |
| Javanese | 0.6819 |
| **Mean** | **0.7119** |

Baseline validation:

| Bahasa | Word TF-IDF | Character TF-IDF | Combined TF-IDF |
|---|---:|---:|---:|
| Indonesian | 0.7083 | 0.7320 | **0.7726** |
| English | 0.7069 | 0.7152 | **0.7476** |
| Javanese | 0.6467 | 0.6336 | **0.6819** |

Combined TF-IDF memperoleh validation Macro-F1 tertinggi pada ketiga bahasa dalam baseline awal.

### 6.2 Track B — Multiseed

Hasil test Track B:

| Bahasa | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) |
|---|---:|---:|
| Indonesian | 90.17% ± 1.94% | 0.8875 ± 0.0268 |
| English | 89.17% ± 1.01% | 0.8865 ± 0.0070 |
| Javanese | 84.42% ± 0.63% | 0.8295 ± 0.0086 |
| **Mean Macro-F1** | — | **0.8678** |

### 6.3 Track comparison

| Bahasa | Track A Combined TF-IDF | Track B XLM-RoBERTa |
|---|---:|---:|
| Indonesian | 0.7326 | 0.8875 |
| English | 0.7213 | 0.8865 |
| Javanese | 0.6819 | 0.8295 |
| **Mean Macro-F1** | **0.7119** | **0.8678** |

Pada benchmark NusaX-Senti, split, dan konfigurasi yang diuji, Track B memperoleh mean test Macro-F1 lebih tinggi daripada baseline Track A pada ketiga bahasa. Kesimpulan ini terbatas pada benchmark tersebut. Project belum mengevaluasi model pada MyXL atau membuktikan performa pada feedback pelanggan telekomunikasi.

> Angka Track A di atas adalah hasil baseline Combined TF-IDF, bukan hasil final dari seluruh eksperimen optimasi Track A. Hasil Quick Mode dan eksperimen optimasi lainnya perlu dilaporkan terpisah beserta konfigurasi dan split yang digunakan.

## 7. MVP Model Selection

Track B dipilih sebagai model utama MVP berdasarkan hasil evaluasi multiseed NusaX-Senti dan test Macro-F1 yang lebih tinggi dibandingkan baseline Track A.

Pemilihan ini berlaku untuk scope benchmark NusaX-Senti yang dikerjakan dalam project saat ini. Hal tersebut tidak menyatakan bahwa model telah divalidasi untuk feedback pelanggan telekomunikasi.

Track A tetap dipertahankan sebagai baseline pembanding dan untuk eksplorasi berikutnya.

Lokasi artefak Track B MVP:

```text
models/
└── track_b_mvp/
    ├── ind/
    ├── eng/
    └── jav/
```

Setiap direktori bahasa berisi checkpoint model dan metadata yang dibutuhkan predictor. Nama file dan isi metadata aktual pada repository menjadi acuan.

Lokasi artefak baseline Track A:

```text
results/
└── baseline/
    ├── model_ind_combined_tfidf.joblib
    ├── model_eng_combined_tfidf.joblib
    └── model_jav_combined_tfidf.joblib
```

## 8. Application Architecture

Alur konseptual aplikasi:

```text
User Input
    |
    v
Select Language (ind / eng / jav)
    |
    v
Input Validation
    |
    v
Sentiment Predictor
    |
    +---------------------------+
    |                           |
    v                           v
Track A Model              Track B Model
TF-IDF + Logistic          Fine-tuned XLM-R
    |                           |
    +-------------+-------------+
                  |
                  v
         Sentiment Prediction
                  |
                  v
       Label + Confidence Score
                  |
                  v
          Streamlit Dashboard
```

Predictor bertanggung jawab memilih model sesuai bahasa dan track, memuat artefak model, melakukan inference, dan mengembalikan hasil prediksi. Implementasi aktual berada pada `src/predictor.py`.

## 9. Repository Structure

Ringkasan direktori dan file penting:

```text
multilingual-feedback-intelligence/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
│
├── src/
│   ├── predictor.py
│   └── api.py
│
├── data/
│   ├── ind/
│   ├── eng/
│   └── jav/
│
├── models/
│   └── track_b_mvp/
│       ├── ind/
│       ├── eng/
│       └── jav/
│
├── results/
│   └── baseline/
│
├── reports/
│
├── notebooks/
│
└── scripts/
```

| Path | Fungsi |
|---|---|
| `app.py` | Streamlit dashboard |
| `src/predictor.py` | Model loading dan inference |
| `src/api.py` | REST API |
| `data/` | Dataset per bahasa dan split |
| `models/track_b_mvp/` | Artefak model Track B untuk MVP |
| `results/baseline/` | Artefak dan hasil baseline Track A |
| `reports/` | Metrik dan hasil eksperimen |
| `notebooks/` | Notebook eksplorasi dan analisis |
| `scripts/` | Script pendukung |

Struktur ini adalah ringkasan, bukan daftar lengkap seluruh file repository.

## 10. Installation

### 10.1 Requirements

- Python 3.11
- Conda atau environment manager Python lain
- Dependencies pada `requirements.txt`
- Artefak model yang diperlukan aplikasi

### 10.2 Create environment

```bash
conda create -n a6_local python=3.11 -y
conda activate a6_local
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Sesuaikan nama environment jika menggunakan environment lokal yang berbeda.

### 10.3 Verify model artifacts

Pastikan artefak model tersedia sebelum menjalankan aplikasi:

```text
models/track_b_mvp/
results/baseline/
```

Predictor membutuhkan checkpoint dan metadata yang sesuai. Jika artefak belum tersedia, inference untuk track atau bahasa terkait dapat gagal.

## 11. Run the Application

### 11.1 Streamlit dashboard

Jalankan dari root project:

```bash
streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit, biasanya:

```text
http://localhost:8501
```

### 11.2 REST API

Jalankan pada terminal terpisah:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Dokumentasi FastAPI:

```text
http://127.0.0.1:8000/docs
```

Health endpoint, jika tersedia pada implementasi API:

```text
http://127.0.0.1:8000/health
```

### 11.3 Example API request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Jaringan internet sangat cepat dan stabil.","language":"ind"}'
```

Nama field request dan response harus mengikuti schema aktual pada `src/api.py`.

## 12. Deployment

Repository memiliki konfigurasi Docker untuk kemungkinan deployment pada Hugging Face Spaces atau platform container lain.

Sebelum deployment:

1. Pastikan `Dockerfile` dan `requirements.txt` sesuai dengan environment aplikasi.
2. Pastikan artefak model MVP tersedia dan dapat dimuat di dalam container.
3. Pastikan port aplikasi sesuai konfigurasi platform.
4. Jangan mengunggah data pelanggan yang mengandung informasi pribadi, token, credential, atau secret.
5. Uji prediksi untuk ketiga bahasa setelah deployment.
6. Periksa build log dan runtime log.

**Status deployment:** konfigurasi Docker tidak berarti aplikasi telah berhasil di-deploy. URL publik hanya boleh dicantumkan setelah deployment selesai dan URL tersebut diuji.

## 13. Limitations

- Metrik Track A dan Track B yang ditampilkan pada README ini berasal dari NusaX-Senti.
- NusaX-Senti merupakan benchmark umum dan belum tentu merepresentasikan karakteristik feedback pelanggan telekomunikasi.
- MyXL belum digunakan dalam eksperimen project saat ini.
- Project belum mengevaluasi atau mengklaim dukungan khusus dialek Jawa Timuran.
- Dialek, slang, singkatan, typo, code-mixing, dan konteks percakapan dapat memengaruhi prediksi.
- Confidence score bukan jaminan bahwa prediksi benar atau telah terkalibrasi.
- Evaluasi eksternal pada data pelanggan yang dianotasi secara terkontrol masih diperlukan sebelum penggunaan operasional.
- Aplikasi demonstrasi belum boleh dianggap sebagai layanan produksi tanpa penguatan keamanan, privasi, skalabilitas, monitoring, dan pengujian beban.

## 14. Future Work

1. **Track A optimization:** eksplorasi n-gram, `min_df`, `max_features`, regularisasi, feature weighting, dan classifier alternatif. Jangan gunakan test set untuk pemilihan model.
2. **MyXL data audit:** sebagai future project, verifikasi kualitas data, asal label, distribusi kelas, duplikasi, dan kelengkapan feedback.
3. **MyXL translation validation:** sebagai future project, siapkan dan audit terjemahan Inggris dan Jawa dengan pemeriksaan manusia, sambil menjaga keterlacakan setiap feedback sumber.
4. **Telecommunications-domain experiments:** gunakan MyXL yang telah diaudit untuk menguji baseline Track A dan model Track B. Laporkan hasil per bahasa dan split, terpisah dari hasil NusaX.
5. **East Javanese language scope:** jika Jawa Timuran menjadi target, tetapkan variasi dialek, lalu siapkan pedoman, anotasi, dan validasi penutur. Laporkan terpisah dari NusaX `jav`.
6. **Error analysis:** analisis kesalahan berdasarkan kelas, bahasa, dan karakteristik teks.
7. **Confidence calibration:** evaluasi kesesuaian confidence score dengan probabilitas prediksi yang teramati.
8. **Production readiness:** tambahkan autentikasi, rate limiting, monitoring, audit, dan kebijakan retensi data.

## 15. Security and Responsible Use

- Hindari memasukkan informasi pribadi pelanggan ke lingkungan demonstrasi.
- Jangan mengunggah raw customer feedback ke repository publik.
- Jangan menyimpan API key, password, token, atau credential di source code.
- Batasi ukuran file dan jumlah baris input pada aplikasi publik.
- Gunakan hanya artefak model dari sumber tepercaya, terutama ketika menggunakan `joblib`.
- Periksa privasi dan ketentuan penggunaan dataset sebelum distribusi atau deployment publik.

Aplikasi ini merupakan alat bantu analisis, bukan pengganti penilaian manusia untuk keputusan yang berdampak penting terhadap pelanggan.

## 16. Team Roles

1. Koordinator, paper, dan literatur.
2. Dataset, EDA, dan evaluasi sentimen tiga bahasa (Bahasa Indonesia, Bahasa Jawa, dan Bahasa Inggris).
3. Model, eksperimen, validasi, dan metrik.
4. API, unit testing, dan hosting.
5. Dashboard, UX, QA, dan presentasi.

## 17. Acknowledgements and References

- NusaX project: https://github.com/IndoNLP/nusax
- NusaX-Senti dataset: https://huggingface.co/datasets/indonlp/NusaX-senti
- XLM-RoBERTa base model: https://huggingface.co/FacebookAI/xlm-roberta-base
- Scikit-learn: https://scikit-learn.org/stable/
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Streamlit: https://docs.streamlit.io/
- FastAPI: https://fastapi.tiangolo.com/

---

**Project:** Multilingual Customer Feedback Intelligence
**Program:** FSB Advanced AI Engineering — Kelompok 1
