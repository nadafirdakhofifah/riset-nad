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
