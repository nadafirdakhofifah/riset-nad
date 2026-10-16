# Optimasi Hyperparameter EfficientViT-B3 Menggunakan Optuna dan Weighted Cross-Entropy untuk Klasifikasi Penyakit Daun Kentang

---

## 1. Riset Kecil dan Formulasi Masalah

### A. Latar Belakang & Riset Kecil
Tanaman Kentang (*Solanum tuberosum L.*) merupakan salah satu komoditas hortikultura utama pendukung ketahanan dan diversifikasi pangan di Indonesia. Namun, produktivitasnya sering kali terganggu oleh serangan penyakit pada bagian daun yang disebabkan oleh virus, bakteri, jamur, hama, nematoda, maupun *phytophthora*. Setiap penyakit memiliki gejala visual yang berbeda, sehingga identifikasi berbasis citra komputer (*computer vision*) secara otomatis menjadi pendekatan yang sangat potensial.

Kendati demikian, penerapannya di lapangan nyata dihadapkan pada dataset berkarakteristik kompleks dari lingkungan tidak terkontrol (*uncontrolled environment*). Dataset dari Shabrina et al. memiliki tantangan berupa variasi latar belakang tanah, bayangan, intensitas pencahayaan alami (*visual noise*), sudut pengambilan gambar yang beragam, serta **ketimpangan jumlah sampel data (*class imbalance*)** pada 7 kelas yang diuji.

Untuk mengatasinya, penelitian ini menggabungkan tiga pendekatan utama:
1. **Arsitektur EfficientViT-B3:** *Lightweight Vision Transformer* yang mampu menangkap ketergantungan spasial global secara efisien (memiliki sekitar 49 juta parameter dan beban komputasi sebesar 4,0 GFLOPs pada input berukuran 224 × 224 piksel, serta mencapai Top-1 accuracy sebesar 83,5% pada ImageNet-1K ).
2. **Weighted Cross-Entropy Loss:** Fungsi rugi dengan pembobotan kelas (*class weights*) untuk menangani *class imbalance* secara matematis tanpa manipulasi data buatan.
3. **Optuna Framework:** *Framework* optimasi otomatis untuk mengeksplorasi dan menemukan kombinasi *hyperparameter* paling presisi (*learning rate*, *weight decay*, *batch size*, dan *optimizer*).

### B. Formulasi Masalah (Rumusan Masalah)
1. **Implementasi Model & Loss Function:** Bagaimana implementasi arsitektur **EfficientViT-B3** dengan fungsi rugi **Weighted Cross-Entropy** untuk klasifikasi penyakit daun kentang pada lingkungan tidak terkontrol?
2. **Efektivitas Optimasi Optuna:** Bagaimana efektivitas pencarian *hyperparameter* secara otomatis menggunakan *framework* **Optuna** dalam menemukan kombinasi *hyperparameter* yang optimal (*learning rate*, *weight decay*, *batch size*, dan *optimizer*) pada model EfficientViT-B3?
3. **Analisis Performa:** Bagaimana perubahan performa model EfficientViT-B3 setelah diterapkan Weighted Cross-Entropy dan optimasi *hyperparameter* menggunakan Optuna berdasarkan metrik *accuracy*, *precision*, *recall*, dan *F1-score* dibandingkan dengan model *baseline*?

---

## 2. Riset Gap (Research Gap) Penelitian Terdahulu

Riset ini diangkat untuk mengisi keterbatasan (*gap*) dari beberapa penelitian terdahulu pada dataset penyakit daun kentang lingkungan tidak terkontrol:

1. **Keterbatasan CNN Konvensional & Class Imbalance (Shabrina et al., 2024):**
   * Shabrina et al. menguji dataset ini menggunakan model CNN (seperti MobileNet dan EfficientNet). Namun, CNN konvensional terbatas dalam menangkap hubungan spasial global pada citra dengan *background clutter*, serta fungsi rugi standar kurang optimal menangani ketimpangan distribusi data antar kelas.
2. **Penggunaan Standard Loss & Hyperparameter Default (Chen et al.):**
   * Pengujian varian EfficientViT pada dataset ini sebelumnya (seperti EfficientViT-L2 oleh Chen et al.) memperoleh akurasi **80.71%**. Namun, pengujian masih menggunakan fungsi rugi standar dan belum mengeksplorasi penyesuaian *hyperparameter* secara sistematis pada varian *lightweight* **EfficientViT-B3**.
3. **Optimasi Hyperparameter Tanpa Loss Weighting pada ViT (Rofiqi et al., 2026):**
   * Rofiqi et al. menunjukkan bahwa penggunaan Optuna berhasil meningkatkan akurasi dari **86.30%** menjadi **89.50%** pada model berbasis CNN. Namun, kombinasi penerapan **Weighted Cross-Entropy** dan optimasi **Optuna** pada arsitektur *Lightweight Vision Transformer* (**EfficientViT-B3**) untuk mengatasi *class imbalance* belum diteliti secara mendalam.

---

## 3. Peluang Pengembangan

Berdasarkan *research gap* di atas, penelitian ini mengambil peluang pengembangan sebagai berikut:
1. **Adopsi Arsitektur EfficientViT-B3:** Memanfaatkan mekanisme *Cascaded Group Attention* (CGA) dan *sandwich layout* untuk memperoleh representasi fitur spasial yang luas namun tetap hemat komputasi, sangat potensial untuk klasifikasi citra pada perangkat *edge*.
2. **Penerapan Weighted Cross-Entropy:** Memberikan bobot penalti yang lebih besar pada kelas minoritas sehingga model tidak terbiasa hanya memprediksi kelas mayoritas, mengatasi masalah ketimpangan sampel secara efektif pada tingkat *cost-function*.
3. **Pencarian Hyperparameter Otomatis Berbasis Optuna:** Mengganti metode *trial-and-error* manual dengan algoritma pencarian otomatis Optuna untuk menentukan parameter kritis (*learning rate*, *weight decay*, *batch size*, dan *optimizer*) secara efisien.

---

## 4. Rencana Topik yang Dipilih

* **Judul Proyek / Penelitian:**  
  *OPTIMASI HYPERPARAMETER EFFICIENTVIT-B3 MENGGUNAKAN OPTUNA DAN WEIGHTED CROSS-ENTROPY UNTUK KLASIFIKASI PENYAKIT DAUN KENTANG*

* **Alur dan Rencana Tahapan Penelitian:**
  1. **Pengumpulan Data Sekunder:** Mengunduh dataset penyakit daun kentang dari Mendeley Data (3.076 citra, 7 kelas).
  2. **Data Preprocessing & Class Weight Calculation:**
     * *Resizing* citra ke ukuran $224 \times 224$ piksel dan normalisasi nilai piksel.
     * Menghitung frekuensi sampel tiap kelas untuk membentuk bobot kelas (*class weights*).
     * Pembagian dataset (*Train, Validation, Test*).
  3. **Pengembangan Model Baseline:** Pelatihan awal EfficientViT-B3 menggunakan Cross-Entropy standar dan *hyperparameter default*.
  4. **Penerapan Weighted Cross-Entropy & Optimasi Optuna:** Menjalankan pencarian otomatis Optuna untuk menentukan *learning rate*, *weight decay*, *batch size*, *dropout*, *scheduler*, dan *optimizer* terbaik saat menggunakan *Weighted Cross-Entropy Loss*.
  5. **Evaluasi & Pengujian Model:** Menguji model hasil optimasi pada data *test* dan membandingkan performanya terhadap model *baseline* berdasarkan metrik *Accuracy*, *Precision*, *Recall*, dan *F1-Score*.

---

## 5. Sumber Data & Referensi

### a. Nama Repository Dataset Riset
* **Mendeley Data:** *Potato Leaf Disease Dataset in Uncontrolled Environment*

### b. Alamat Dataset & Code (Github / Mendeley / Kaggle)
* **URL Dataset (Mendeley Data):** [https://data.mendeley.com/datasets/ptz377bwb8/1](https://data.mendeley.com/datasets/ptz377bwb8/1)
* **DOI Dataset:** `10.17632/ptz377bwb8.1`

### c. Referensi Jurnal Utama
1. **Shabrina, N. H., Indarti, S., Maharani, R., Kristiyanti, D. A., Irmawati, Prastomo, N., & Me, T. A.** (2024). *A novel dataset of potato leaf disease in uncontrolled environment*. **Data in Brief**, 52, 109955. DOI: `10.1016/j.dib.2023.109955`
2. **Rofiqi, H. K., Noersasongko, E., Winarno, S., & Soeleman, M. A.** (2026). *Augmentation Strategy and Hyperparameter Optimization Using Optuna for Potato Leaf Disease Classification in Uncontrolled Environment*. **Jurnal Teknik Informatika (JUTIF)**, 7(2), 743–759. DOI: `10.52436/1.jutif.2026.7.2.4898`
3. **Liu, X. et al.** *EfficientViT: Lightweight Multi-Scale Attention for High-Resolution Vision*. (Referensi Utama Arsitektur EfficientViT).

## 6. Rencana Evaluation Metric

### 6.1 Tujuan Evaluasi

Evaluasi dilakukan untuk mengukur performa model klasifikasi penyakit daun kentang menggunakan **EfficientViT-B3** sebelum dan sesudah optimasi hiperparameter dengan **Optuna** serta penerapan **Weighted Cross-Entropy**. Evaluasi bertujuan mengetahui apakah optimasi yang dilakukan dapat meningkatkan kemampuan model dalam mengklasifikasikan tujuh kelas secara tepat, terutama pada kelas dengan jumlah data yang lebih sedikit.

### 6.2 Skenario Eksperimen

Penelitian membandingkan dua skenario eksperimen berikut.

| Eksperimen | Model | Konfigurasi |
|---|---|---|
| Eksperimen 1 — Baseline | EfficientViT-B3 | Menggunakan konfigurasi hiperparameter awal dan Weighted Cross-Entropy. |
| Eksperimen 2 — Optimasi | EfficientViT-B3 | Menggunakan Weighted Cross-Entropy dan konfigurasi hiperparameter terbaik hasil pencarian Optuna. |

Kedua eksperimen dievaluasi menggunakan **test set yang sama** agar perbandingan performa dilakukan secara adil.

### 6.3 Metrik Evaluasi

Metrik yang digunakan dalam penelitian ini meliputi:

#### 1. Accuracy

Accuracy mengukur proporsi seluruh prediksi yang benar terhadap jumlah keseluruhan data yang dievaluasi.

$$
Accuracy = \frac{TP + TN}{TP + TN + FP + FN}
$$

Accuracy digunakan untuk mengetahui ketepatan prediksi model secara keseluruhan. Namun, metrik ini tidak cukup untuk menggambarkan performa pada setiap kelas ketika distribusi data tidak seimbang.

#### 2. Precision

Precision mengukur proporsi prediksi suatu kelas yang benar dibandingkan dengan seluruh prediksi yang diberikan untuk kelas tersebut.

$$
Precision = \frac{TP}{TP + FP}
$$

Precision membantu mengetahui seberapa tepat model ketika memprediksi suatu kelas penyakit daun kentang.

#### 3. Recall

Recall mengukur proporsi data aktual suatu kelas yang berhasil dikenali dengan benar oleh model.

$$
Recall = \frac{TP}{TP + FN}
$$

Recall penting untuk mengetahui kemampuan model dalam mengenali citra dari setiap kelas, termasuk kelas yang memiliki jumlah data relatif sedikit.

#### 4. F1-score

F1-score merupakan rata-rata harmonik antara precision dan recall.

$$
F1\text{-}score = 2 \times \frac{Precision \times Recall}{Precision + Recall}
$$

F1-score digunakan untuk menilai keseimbangan antara precision dan recall. Penelitian ini akan menggunakan **Macro F1-score sebagai metrik utama** karena setiap kelas mendapatkan bobot yang sama dalam perhitungan, terlepas dari jumlah sampel masing-masing kelas.

### 6.4 Confusion Matrix

Confusion matrix digunakan sebagai evaluasi pendukung untuk melihat jumlah prediksi benar dan salah pada setiap kelas. Melalui matriks ini, dapat diketahui kelas penyakit yang sering tertukar oleh model serta kelas yang masih sulit diklasifikasikan.

### 6.5 Rencana Perbandingan Hasil

Hasil evaluasi kedua eksperimen akan dibandingkan menggunakan tabel berikut.

| Metrik | Baseline | Setelah Optimasi Optuna | Perubahan |
|---|---:|---:|---:|
| Accuracy | — | — | — |
| Macro Precision | — | — | — |
| Macro Recall | — | — | — |
| **Macro F1-score** | — | — | — |

Nilai perubahan dihitung dari selisih skor model setelah optimasi dengan skor baseline. Hasil positif menunjukkan peningkatan, sedangkan hasil negatif menunjukkan penurunan pada metrik terkait.

### 6.6 Strategi Optimasi dan Evaluasi

- **Data training:** digunakan untuk melatih model.
- **Data validation:** digunakan selama pencarian hiperparameter oleh Optuna. Macro F1-score pada validation set dapat digunakan sebagai *objective metric* untuk menentukan konfigurasi terbaik.
- **Data testing:** digunakan untuk mengevaluasi performa akhir model baseline dan model hasil optimasi menggunakan test set yang sama.

Test set tidak digunakan untuk memilih hiperparameter agar evaluasi akhir tetap objektif dan mengurangi risiko kebocoran data (*data leakage*).

### 6.7 Output Evaluasi

Hasil akhir penelitian diharapkan mencakup:

1. Perbandingan nilai accuracy, macro precision, macro recall, dan macro F1-score antara model baseline dan model setelah optimasi.
2. Confusion matrix untuk masing-masing eksperimen.
3. Analisis perubahan performa setelah optimasi hiperparameter menggunakan Optuna.
4. Identifikasi kelas yang memiliki performa klasifikasi terbaik dan terendah.
5. Konfigurasi hiperparameter terbaik yang diperoleh selama proses optimasi.

**Metrik utama:** Macro F1-score.

**Metrik pendukung:** Accuracy, Macro Precision, Macro Recall, dan Confusion Matrix.

## 7. Proposal Penelitian
https://1drv.ms/w/c/4a1629ba405cec2e/IQCEfFJ812oAQrNLPx4tvS4kAZPzvHO8ec8mtGclyWG7B1Y?e=bjubki
