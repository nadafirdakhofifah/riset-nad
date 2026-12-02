# Analisis Pengaruh Weighted Cross-Entropy terhadap Kinerja EfficientNet-B3 pada Klasifikasi Penyakit Daun Kentang

---

## 1. Riset Kecil dan Formulasi Masalah

### A. Latar Belakang dan Riset Kecil

Tanaman kentang (*Solanum tuberosum L.*) merupakan salah satu komoditas tanaman pangan penting yang berperan dalam mendukung ketahanan pangan. Namun, produktivitas tanaman kentang dapat terganggu oleh berbagai penyakit yang menyerang bagian daun, seperti penyakit yang disebabkan oleh bakteri, jamur, virus, nematoda, dan organisme pengganggu lainnya. Identifikasi penyakit sejak dini menjadi salah satu langkah penting dalam mendukung pengendalian penyakit tanaman.

Perkembangan teknologi *computer vision* dan *deep learning* memungkinkan proses identifikasi penyakit tanaman dilakukan secara otomatis melalui analisis citra daun. Salah satu pendekatan yang dapat digunakan adalah Convolutional Neural Network (CNN), yang mampu mempelajari karakteristik visual berupa warna, tekstur, bentuk, dan pola kerusakan pada daun. Dalam penelitian ini digunakan arsitektur **EfficientNet-B3** dengan pendekatan *transfer learning* menggunakan bobot pralatih ImageNet.

Namun, klasifikasi penyakit daun kentang masih menghadapi permasalahan ketidakseimbangan jumlah sampel antarkelas (*class imbalance*). Permasalahan tersebut ditemukan pada *Potato Leaf Disease Dataset in Uncontrolled Environment* yang diperkenalkan oleh Shabrina et al. (2024). Dataset ini memiliki 3.076 citra yang terbagi menjadi tujuh kelas dengan distribusi jumlah sampel yang tidak merata. Kelas Fungi memiliki 748 citra, sedangkan kelas Nematode hanya memiliki 68 citra.

Ketimpangan distribusi tersebut berpotensi menyebabkan model lebih cenderung mempelajari kelas mayoritas dibandingkan kelas minoritas. Oleh karena itu, diperlukan pendekatan yang dapat mempertimbangkan kontribusi setiap kelas selama proses pelatihan model.

Penelitian ini menggunakan dua pendekatan utama:

1. **EfficientNet-B3:** Arsitektur CNN yang menggunakan pendekatan *compound scaling* untuk menyeimbangkan kedalaman jaringan, lebar jaringan, dan resolusi input. Model menggunakan bobot pralatih ImageNet melalui pendekatan *transfer learning* dan disesuaikan untuk mengklasifikasikan tujuh kelas penyakit dan kondisi daun kentang.
2. **Weighted Cross-Entropy (WCE):** Fungsi *loss* dengan pembobotan kelas (*class weights*) berdasarkan distribusi data latih. Pendekatan ini memberikan bobot lebih besar kepada kelas dengan jumlah sampel lebih sedikit sehingga kesalahan prediksi pada kelas minoritas memiliki kontribusi lebih besar terhadap perhitungan *loss*.

Penelitian dilakukan dengan membandingkan EfficientNet-B3 menggunakan Cross-Entropy (CE) standar sebagai model *baseline* dan EfficientNet-B3 menggunakan Weighted Cross-Entropy (WCE). Perbandingan dilakukan untuk mengetahui pengaruh pembobotan kelas terhadap kinerja klasifikasi penyakit daun kentang.

### B. Formulasi Masalah (Rumusan Masalah)

1. **Implementasi Model dan Loss Function:** Bagaimana implementasi EfficientNet-B3 menggunakan fungsi *Weighted Cross-Entropy* untuk klasifikasi penyakit daun kentang pada dataset dengan distribusi kelas tidak seimbang?
2. **Pengaruh Weighted Cross-Entropy:** Bagaimana pengaruh penerapan Weighted Cross-Entropy terhadap kinerja EfficientNet-B3 dibandingkan dengan penggunaan Cross-Entropy standar?
3. **Analisis Performa:** Bagaimana perbedaan kinerja kedua skenario berdasarkan metrik *accuracy*, *macro precision*, *macro recall*, dan *macro F1-score*, serta bagaimana perubahan performa pada masing-masing kelas?

---

## 2. Riset Gap (Research Gap) Penelitian Terdahulu

Penelitian ini diangkat berdasarkan permasalahan ketidakseimbangan data pada klasifikasi penyakit daun kentang serta kebutuhan untuk mengevaluasi efektivitas pembobotan kelas pada fungsi *loss*.

1. **Ketidakseimbangan Dataset (Shabrina et al., 2024):**
   - Shabrina et al. memperkenalkan *Potato Leaf Disease Dataset in Uncontrolled Environment* yang terdiri atas 3.076 citra dalam tujuh kelas.
   - Dataset memiliki distribusi sampel yang tidak seimbang, terutama antara kelas Fungi dengan 748 citra dan Nematode dengan 68 citra.
   - Kondisi tersebut menjadi tantangan dalam proses klasifikasi karena model berpotensi lebih mengutamakan kelas mayoritas.

2. **Penggunaan Arsitektur CNN pada Klasifikasi Penyakit Daun Kentang:**
   - Penelitian terdahulu telah mengevaluasi beberapa arsitektur CNN, seperti EfficientNetV2B3, MobileNetV3-Large, VGG-16, ResNet50, dan DenseNet121.
   - Penelitian ini menggunakan EfficientNet-B3 untuk mengevaluasi pengaruh fungsi *loss* terhadap kinerja model pada dataset yang sama.

3. **Penerapan Weighted Cross-Entropy pada Klasifikasi:**
   - Weighted Cross-Entropy menjadi pendekatan *cost-sensitive learning* untuk menangani ketidakseimbangan kelas.
   - Penelitian sebelumnya oleh Ahadian et al. (2024) menerapkan *weighted loss* untuk klasifikasi penyakit jagung.
   - Penelitian ini berfokus pada analisis pengaruh WCE terhadap kinerja EfficientNet-B3 melalui perbandingan langsung dengan fungsi Cross-Entropy standar.

**Fokus kontribusi penelitian:** Menganalisis pengaruh penggunaan Weighted Cross-Entropy terhadap performa EfficientNet-B3 pada klasifikasi penyakit daun kentang, baik berdasarkan metrik evaluasi keseluruhan maupun performa masing-masing kelas.

---

## 3. Peluang Pengembangan

Berdasarkan permasalahan dan penelitian terdahulu, penelitian ini memiliki peluang pengembangan sebagai berikut:

1. **Penggunaan EfficientNet-B3:** Memanfaatkan arsitektur CNN dengan pendekatan *compound scaling* dan *transfer learning* untuk mempelajari karakteristik visual penyakit daun kentang.
2. **Penerapan Weighted Cross-Entropy:** Memberikan bobot berbeda pada setiap kelas berdasarkan distribusi data latih untuk mengurangi kecenderungan model dalam mengutamakan kelas mayoritas.
3. **Analisis Perbandingan Fungsi Loss:** Melakukan eksperimen terkontrol menggunakan Cross-Entropy dan Weighted Cross-Entropy dengan arsitektur serta konfigurasi pelatihan yang sama.
4. **Evaluasi Per Kelas:** Menganalisis perubahan nilai precision, recall, dan F1-score pada setiap kelas untuk mengetahui efektivitas pembobotan kelas, khususnya terhadap kelas minoritas.

---

## 4. Rencana Topik yang Dipilih

### A. Judul Penelitian

**ANALISIS PENGARUH WEIGHTED CROSS-ENTROPY TERHADAP KINERJA EFFICIENTNET-B3 PADA KLASIFIKASI PENYAKIT DAUN KENTANG**

### B. Alur dan Tahapan Penelitian

1. **Pengumpulan Data Sekunder**
   - Menggunakan dataset penyakit daun kentang dari Mendeley Data.
   - Dataset terdiri atas 3.076 citra yang terbagi menjadi tujuh kelas.

2. **Preprocessing dan Pembagian Data**
   - Melakukan *resize* citra menjadi 300 × 300 piksel.
   - Mengonversi citra menjadi tensor menggunakan `ToTensor()`.
   - Melakukan normalisasi menggunakan nilai mean dan standard deviation ImageNet.
   - Membagi dataset menggunakan metode *stratified split* dengan proporsi 70% data latih, 15% data validasi, dan 15% data pengujian.
   - Menggunakan random state 42.

3. **Perhitungan Bobot Kelas (Class Weight Calculation)**
   - Menghitung jumlah sampel pada setiap kelas berdasarkan data latih.
   - Menghitung bobot kelas menggunakan frekuensi sampel setiap kelas.
   - Melakukan normalisasi bobot agar memiliki nilai rata-rata sebesar 1.
   - Menggunakan bobot tersebut pada fungsi Weighted Cross-Entropy.

4. **Pengembangan Model EfficientNet-B3**
   - Menggunakan EfficientNet-B3 dengan bobot pralatih ImageNet.
   - Mengganti lapisan klasifikasi terakhir menjadi tujuh keluaran sesuai jumlah kelas.
   - Menggunakan optimizer AdamW.
   - Melakukan pelatihan melalui dua skenario:
     - Skenario 1: EfficientNet-B3 dengan Cross-Entropy (CE).
     - Skenario 2: EfficientNet-B3 dengan Weighted Cross-Entropy (WCE).

5. **Evaluasi dan Analisis Hasil**
   - Menguji kedua model menggunakan test set yang sama.
   - Mengukur performa menggunakan Accuracy, Macro Precision, Macro Recall, dan Macro F1-score.
   - Membandingkan confusion matrix dan classification report.
   - Menganalisis perubahan performa setiap kelas setelah penerapan WCE.

---

## 5. Sumber Data dan Referensi

### A. Nama Repository Dataset Riset

- **Platform:** Mendeley Data
- **Nama Dataset:** *Potato Leaf Disease Dataset in Uncontrolled Environment*
- **Jumlah Data:** 3.076 citra
- **Jumlah Kelas:** 7 kelas

### B. Alamat Dataset

- **URL Dataset:** https://data.mendeley.com/datasets/ptz377bwb8/1
- **DOI:** `10.17632/ptz377bwb8.1`

### C. Distribusi Dataset

| No. | Kelas | Jumlah Citra |
|---|---|---:|
| 1 | Bacteria | 569 |
| 2 | Fungi | 748 |
| 3 | Nematode | 68 |
| 4 | Pest | 611 |
| 5 | Phytophthora | 347 |
| 6 | Virus | 532 |
| 7 | Healthy | 201 |
| | **Total** | **3.076** |

### D. Pembagian Dataset

Pembagian dataset dilakukan menggunakan metode *stratified splitting* dengan random state 42.

| Subset | Proporsi | Jumlah Citra |
|---|---:|---:|
| Data Latih | 70% | 2.153 |
| Data Validasi | 15% | 461 |
| Data Pengujian | 15% | 462 |
| **Total** | **100%** | **3.076** |

### E. Referensi Jurnal Utama

1. Shabrina, N. H., Indarti, S., Maharani, R., Kristiyanti, D. A., Irmawati, Prastomo, N., & Me, T. A. (2024). *A novel dataset of potato leaf disease in uncontrolled environment*. Data in Brief, 52, 109955. DOI: `10.1016/j.dib.2023.109955`.

2. Das, S., Mullick, S. S., & Zelinka, I. (2022). *On Supervised Class-Imbalanced Learning: An Updated Perspective and Some Key Challenges*. IEEE Transactions on Artificial Intelligence, 3(6), 973–993. DOI: `10.1109/TAI.2022.3160658`.

3. Fernando, K. R. M., & Tsokos, C. P. (2022). *Dynamically Weighted Balanced Loss: Class Imbalanced Learning and Confidence Calibration of Deep Neural Networks*. IEEE Transactions on Neural Networks and Learning Systems, 33(7), 2940–2951. DOI: `10.1109/TNNLS.2020.3047335`.

4. Wu, Y. X., Du, K., Wang, X. J., & Min, F. (2024). *Misclassification-guided loss under the weighted cross-entropy loss framework*. Knowledge and Information Systems, 66(8), 4685–4720. DOI: `10.1007/s10115-024-02123-5`.

5. Ahadian, K., et al. (2024). *Maize disease classification using transfer learning and convolutional neural network with weighted loss*. Heliyon, 10(21). DOI: `10.1016/j.heliyon.2024.e39569`.

6. Tan, M., & Le, Q. V. (2020). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. DOI: `10.48550/arXiv.1905.11946`.

---

## 6. Evaluation Metric

### 6.1 Tujuan Evaluasi

Evaluasi dilakukan untuk mengukur pengaruh penerapan Weighted Cross-Entropy terhadap kinerja EfficientNet-B3 dalam klasifikasi penyakit daun kentang.

Pengujian dilakukan dengan membandingkan dua skenario, yaitu model baseline menggunakan Cross-Entropy standar dan model dengan Weighted Cross-Entropy. Evaluasi menggunakan data pengujian sebanyak 462 citra yang tidak terlibat dalam proses pelatihan maupun pemilihan checkpoint.

### 6.2 Skenario Eksperimen

Penelitian membandingkan dua skenario eksperimen berikut.

| Eksperimen | Model | Fungsi Loss |
|---|---|---|
| Eksperimen 1 — Baseline | EfficientNet-B3 | Cross-Entropy (CE) |
| Eksperimen 2 — WCE | EfficientNet-B3 | Weighted Cross-Entropy (WCE) |

Kedua eksperimen menggunakan arsitektur, bobot pralatih, pembagian dataset, dan konfigurasi pelatihan yang sama. Perbedaan utama terletak pada penggunaan fungsi loss.

### 6.3 Konfigurasi Pelatihan

| Parameter | Konfigurasi |
|---|---|
| Arsitektur | EfficientNet-B3 |
| Pretrained Weights | ImageNet |
| Input Size | 300 × 300 piksel |
| Optimizer | AdamW |
| Learning Rate | 0,0001 |
| Weight Decay | 0,0001 |
| Batch Size | 32 |
| Maksimum Epoch | 15 |
| Random State | 42 |
| Jumlah Kelas | 7 |
| Checkpoint Selection | Validation Macro F1-Score |

### 6.4 Metrik Evaluasi

Metrik yang digunakan dalam penelitian meliputi:

#### 1. Accuracy

Accuracy mengukur proporsi seluruh prediksi yang benar terhadap jumlah keseluruhan data yang dievaluasi.

$$
Accuracy = \frac{TP+TN}{TP+TN+FP+FN}
$$

Accuracy digunakan untuk mengetahui ketepatan prediksi model secara keseluruhan.

#### 2. Precision

Precision mengukur proporsi prediksi suatu kelas yang benar dibandingkan dengan seluruh prediksi yang diberikan untuk kelas tersebut.

$$
Precision = \frac{TP}{TP+FP}
$$

Penelitian menggunakan Macro Precision untuk menghitung rata-rata precision dari seluruh kelas.

#### 3. Recall

Recall mengukur proporsi data aktual suatu kelas yang berhasil dikenali dengan benar oleh model.

$$
Recall = \frac{TP}{TP+FN}
$$

Macro Recall digunakan untuk mengetahui kemampuan model dalam mengenali sampel dari seluruh kelas.

#### 4. F1-Score

F1-score merupakan rata-rata harmonik antara precision dan recall.

$$
F1\text{-}Score =
2 \times \frac{Precision \times Recall}
{Precision+Recall}
$$

Penelitian menggunakan Macro F1-score sebagai salah satu metrik utama karena memberikan bobot yang sama kepada setiap kelas, terlepas dari jumlah sampelnya.

### 6.5 Confusion Matrix

Confusion matrix digunakan untuk melihat jumlah prediksi benar dan kesalahan klasifikasi pada setiap kelas.

Melalui visualisasi ini, dapat diketahui kelas penyakit yang sering tertukar oleh model serta perubahan pola prediksi antara skenario CE dan WCE.

### 6.6 Hasil Perbandingan Eksperimen

Hasil pengujian menggunakan 462 citra pada test set menunjukkan perbandingan sebagai berikut.

| Metrik | Baseline (CE) | Weighted CE | Perubahan |
|---|---:|---:|---:|
| Accuracy | 85,06% | 85,50% | +0,44 |
| Macro Precision | 82,86% | 85,33% | +2,47 |
| Macro Recall | 86,39% | 87,16% | +0,77 |
| **Macro F1-Score** | **84,23%** | **86,05%** | **+1,82** |

Berdasarkan hasil pengujian, penerapan Weighted Cross-Entropy menghasilkan peningkatan pada seluruh metrik evaluasi dibandingkan model baseline.

Peningkatan terbesar terdapat pada Macro Precision sebesar 2,47 poin persentase, diikuti Macro F1-Score sebesar 1,82 poin persentase.

### 6.7 Analisis Performa Berdasarkan Kelas

Perbandingan F1-score setiap kelas menunjukkan hasil berikut.

| Kelas | Baseline (CE) | WCE |
|---|---:|---:|
| Bacteria | 95,29% | 97,08% |
| Fungi | 81,42% | 78,97% |
| Healthy | 79,41% | 81,82% |
| Nematode | 78,26% | 85,71% |
| Pest | 78,45% | 75,14% |
| Phytophthora | 88,89% | 93,07% |
| Virus | 87,90% | 90,57% |

Hasil menunjukkan bahwa WCE meningkatkan F1-score pada lima kelas, yaitu Bacteria, Healthy, Nematode, Phytophthora, dan Virus.

Sebaliknya, kelas Fungi mengalami penurunan dari 81,42% menjadi 78,97%, sedangkan kelas Pest mengalami penurunan dari 78,45% menjadi 75,14%.

Temuan tersebut menunjukkan bahwa penerapan pembobotan kelas memberikan pengaruh yang berbeda terhadap setiap kelas, meskipun secara keseluruhan menghasilkan peningkatan Macro F1-score.

### 6.8 Output Penelitian

Hasil akhir penelitian mencakup:

1. Model EfficientNet-B3 baseline menggunakan Cross-Entropy.
2. Model EfficientNet-B3 menggunakan Weighted Cross-Entropy.
3. Hasil perhitungan bobot setiap kelas.
4. Perbandingan Accuracy, Macro Precision, Macro Recall, dan Macro F1-score.
5. Visualisasi confusion matrix kedua skenario.
6. Classification report untuk setiap kelas.
7. Analisis pengaruh penerapan Weighted Cross-Entropy terhadap kinerja klasifikasi penyakit daun kentang.

**Metrik utama:** Macro F1-Score.

**Metrik pendukung:** Accuracy, Macro Precision, Macro Recall, dan Confusion Matrix.

---

## 7. Proposal Penelitian

https://1drv.ms/w/c/4a1629ba405cec2e/IQCEfFJ812oAQrNLPx4tvS4kAZPzvHO8ec8mtGclyWG7B1Y?e=bjubki
