# Pemodelan Sensitivitas Parameter Fisis Persamaan Transpor Boltzmann pada $\text{SrTiO}_3$ Menggunakan Random Forest Regression dan SHAP

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-ff0051)
![Quantum ESPRESSO](https://img.shields.io/badge/DFT-Quantum%20ESPRESSO-green)
![BoltzTraP](https://img.shields.io/badge/Transport-BoltzTraP-orange)

Repositori ini mendokumentasikan alur komputasi (*end-to-end pipeline*), skrip *post-processing*, pemodelan *machine learning*, dan hasil visualisasi dari proyek Fisika Komputasi mengenai analisis sifat termoelektrik material perovskit kubik bulk **Stronsium Titanat ($\text{SrTiO}_3$)**. Di proyek ini, kami memadukan simulasi prinsip pertama (**Density Functional Theory / DFT**) dan persamaan transpor semi-klasik (**Boltzmann Transport Equation / BoltzTraP**) dengan **Random Forest Regression (RFR)** serta **SHAP (*SHapley Additive exPlanations*)** untuk memetakan seberapa besar dan ke arah mana tiap parameter fisis memengaruhi nilai *Figure of Merit* ($ZT$).

---

## 📋 Daftar Isi
- [Latar Belakang & Tujuan Proyek](#-latar-belakang--tujuan-proyek)
- [Metodologi & Alur Komputasi](#-metodologi--alur-komputasi)
- [Struktur Direktori Repositori](#-struktur-direktori-repositori)
- [Persiapan Lingkungan & Alur Eksekusi](#-persiapan-lingkungan--alur-eksekusi)
- [Hasil Simulasi, Pemodelan, & Visualisasi](#-hasil-simulasi-pemodelan--visualisasi)
  - [1. Uji Konvergensi DFT & Struktur Elektronik](#1--uji-konvergensi-dft--struktur-elektronik-bulk-textsrtio_3)
  - [2. Akurasi Model RFR & Analisis Sensitivitas SHAP](#2--akurasi-model-random-forest--analisis-sensitivitas-shap)
  - [3. Analisis Biaya Komputasi vs Ukuran Data & Bottleneck](#3-%EF%B8%8F-analisis-biaya-komputasi-vs-ukuran-data-n--identifikasi-bottleneck)
  - [4. Biaya Komputasi & Konvergensi Galat vs Jumlah Pohon](#4--biaya-komputasi--konvergensi-galat-terhadap-jumlah-pohon-n_estimators)
- [Batas Keberlakuan & Asumsi Model](#%EF%B8%8F-batas-keberlakuan--asumsi-model)
- [Tim Peneliti & Sitasi](#-tim-peneliti--sitasi)

---

## 🎯 Latar Belakang & Tujuan Proyek

$\text{SrTiO}_3$ merupakan salah satu kandidat material termoelektrik berbasis oksida yang ramah lingkungan, tidak beracun, dan stabil pada operasi temperatur tinggi, dengan koefisien Seebeck yang besar pada doping tipe-$n$ akibat karakter pita konduksi orbital $\text{Ti-}3d$ ($t_{2g}$). Namun, nilai $ZT = \frac{S^2 \sigma T}{\kappa_e + \kappa_l}$ ditentukan oleh besaran-besaran transpor yang saling tarik-menarik (*trade-off*): kenaikan konduktivitas listrik ($\sigma$) umumnya disertai penurunan koefisien Seebeck ($S$) serta kenaikan konduktivitas termal elektronik ($\kappa_e$). Oleh karena itu, diperlukan pendekatan pemodelan yang tidak hanya akurat memprediksi $ZT$, tetapi juga mampu menjelaskan sensitivitas tiap parameter secara kuantitatif.

Tujuan utama yang dicapai dalam proyek ini meliputi:
1. **Menghitung struktur elektronik dan sifat transpor termoelektrik bulk $\text{SrTiO}_3$** melalui simulasi *ab initio* DFT (*Quantum ESPRESSO*, fungsional GGA-PBE) yang dilanjutkan dengan penyelesaian persamaan transpor Boltzmann (*BoltzTraP*) pada rentang temperatur $300\text{ K} - 1000\text{ K}$.
2. **Membangun model regresi non-linier yang akurat dan tervalidasi** menggunakan *Random Forest Regression* (konfigurasi optimal `n_estimators = 200`, `max_depth = 15`) untuk memprediksi $ZT$ dari parameter transpor dan kondisi termodinamika.
3. **Mengukur sensitivitas dan arah pengaruh parameter fisis** terhadap nilai $ZT$ secara global maupun lokal menggunakan metode SHAP (`TreeExplainer`), sehingga hubungan *trade-off* antar-besaran transpor dapat diinterpretasikan secara fisis.
4. **Mengevaluasi skalabilitas komputasi, konvergensi numerik, dan batas keberlakuan model**, mencakup pengukuran *wall-clock time*, *CPU time*, penggunaan memori (`Peak RAM`) terhadap ukuran data ($N$) maupun jumlah pohon (`n_estimators`), identifikasi *bottleneck* program, serta analisis tren linear kompleksitas model.

---

## ⚙️ Metodologi & Alur Komputasi

Pengerjaan proyek ini tersusun secara berurutan dalam empat tahap utama:

### 1️⃣ Simulasi Struktur Elektronik (DFT — *Quantum ESPRESSO*)
* Melakukan uji konvergensi energi total ($E_{\text{tot}}$) terhadap energi *cutoff* fungsi gelombang (`ecutwfc` dari $40\text{ Ry}$ hingga $100\text{ Ry}$) dan kerapatan grid *k-points* Monkhorst–Pack ($2\times2\times2$ hingga $10\times10\times10$).
* Menghitung *Projected Density of States* (PDOS) dan struktur pita elektronik (*Band Structure*) menggunakan parameter yang telah konvergen (`ecutwfc = 80 Ry`, `k-points = 6x6x6`), dengan posisi energi Fermi diperoleh pada $E_F = 10.7633\text{ eV}$.

### 2️⃣ Perhitungan Transpor Semi-Klasik (*BoltzTraP*)
* Menginterpolasi struktur pita elektronik hasil DFT untuk menyelesaikan persamaan transpor Boltzmann pada rentang temperatur $300\text{ K} - 1000\text{ K}$.
* Menghasilkan keluaran mentah (`*.trace`) yang memuat potensial kimia ($\mu$), temperatur ($T$), konsentrasi pembawa muatan ($n$), koefisien Seebeck ($S$), konduktivitas listrik per waktu relaksasi ($\sigma/\tau$), dan konduktivitas termal elektronik per waktu relaksasi ($\kappa_e/\tau$).

### 3️⃣ *Post-Processing* & Pembentukan Dataset (`SrTiO3_PP_BTE.py`)
* Membaca berkas keluaran BoltzTraP, mengonversi satuan energi dari Ry ke eV, membersihkan nilai `NaN` maupun tak hingga (`inf`), dan menyusun dataset bersih berjumlah **$12.110$ sampel** (`dataset_termoelektrik_1.csv`).
* Menghitung besaran transpor absolut menggunakan aproksimasi waktu relaksasi konstan ($\tau = 1.0 \times 10^{-14}\text{ s}$) dan asumsi konduktivitas termal kisi konstan ($\kappa_l = 6.0\text{ W/m}\cdot\text{K}$):
  $$\sigma = \left(\frac{\sigma}{\tau}\right)\tau, \qquad \kappa_e = \left(\frac{\kappa_e}{\tau}\right)\tau, \qquad PF = S^2\sigma, \qquad ZT = \frac{S^2\sigma T}{\kappa_e + \kappa_l}$$

### 4️⃣ Pemodelan Random Forest, Interpretasi SHAP, & *Benchmarking*
* Membagi `dataset_termoelektrik.csv` dengan rasio **80% data latih** ($9.688$ sampel) dan **20% data uji** ($2.422$ sampel) menggunakan `random_state = 42`.
* Melatih model `RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)` (`SrTiO3_RFR_SHAP.py`) dan mengevaluasinya melalui metrik $R^2$, RMSE, dan MAE.
* Menghitung nilai kontribusi fitur menggunakan `shap.TreeExplainer` serta mengukur *wall-clock time*, *CPU time*, penggunaan `Peak RAM`, *bottleneck* tiap tahap, konvergensi galat, dan skala biaya komputasi terhadap jumlah pohon (`benchmark.py` & 'benchmark_n_pohon.py).

---

## 📁 Struktur Direktori Repositori

```text
├── dft_boltztrap/                      # Berkas input/output DFT & keluaran mentah BoltzTraP (*.trace)
├── results/                            # Seluruh grafik hasil konvergensi, struktur elektronik, SHAP, & benchmark
│   ├── ecutwfc_convergence.jpeg
│   ├── kpoints_convergence.jpeg
│   ├── pdos_srtio3.jpeg
│   ├── bands_srtio3.jpeg
│   ├── shap_summary_plot.png
│   ├── shap_bar_plot.png
│   ├── kurva_biaya_komputasi.png
│   ├── konvergensi_n_estimators.png
│   └── biaya_komputasi_n_estimators.png
├── dataset_termoelektrik_1.csv         # Dataset bersih hasil post-processing BoltzTraP (12.110 sampel)
├── SrTiO3_PP_BTE.py                    # Skrip parsing & perhitungan besaran termoelektrik dari BoltzTraP
├── SrTiO3_RFR_SHAP.py                  # Skrip pelatihan Random Forest (n_estimators=200) & visualisasi SHAP
├── benchmark.py                        # Skrip pengukuran biaya komputasi (N), bottleneck, & konvergensi galat
├── benchmark_n_estimators.py                # Skrip analisis skala waktu eksekusi & Peak RAM vs jumlah pohon
└── README.md
```

---

## 🚀 Persiapan Lingkungan & Alur Eksekusi

Seluruh tahap pengolahan data transpor dan pemodelan *machine learning* dijalankan menggunakan **Python 3.9+** dengan pustaka `numpy`, `pandas`, `matplotlib`, `scikit-learn`, dan `shap`.

```bash
pip install numpy pandas matplotlib scikit-learn shap
```

Setelah pustaka terpasang dan berkas proyek berada di direktori kerja yang sama, alur eksekusi skrip dijalankan secara bertahap sebagai berikut:

1. **Tahap 1 — *Post-Processing* Data BoltzTraP (`SrTiO3_PP_BTE.py`)**
   Mengonversi berkas keluaran mentah BoltzTraP (`*.trace`) menjadi dataset tabular siap latih (`dataset_termoelektrik_1.csv`) lengkap dengan perhitungan besaran transpor absolut dan $ZT$:
   ```bash
   python SrTiO3_PP_BTE.py
   ```

2. **Tahap 2 — Pelatihan Model & Analisis SHAP (`SrTiO3_RFR_SHAP.py`)**
   Melatih model *Random Forest Regression* (`n_estimators = 200`, `max_depth = 15`), menghitung metrik akurasi ($R^2$, RMSE, MAE), serta menyimpan visualisasi sensitivitas SHAP ke dalam folder `results/`:
   ```bash
   python SrTiO3_RFR_SHAP.py
   ```

3. **Tahap 3 — Evaluasi Biaya Komputasi & Konvergensi (`analisis_lengkap_srtio3.py` & `biaya_komputasi_pohon.py`)**
   Menjalankan *benchmark* waktu eksekusi (*wall-clock* & *CPU time*), pemantauan penggunaan memori (`Peak RAM`) terhadap ukuran data ($N$) dan jumlah pohon (`n_estimators`), identifikasi *bottleneck*, serta uji konvergensi galat:
   ```bash
   python benchmark.py
   python benchmark_n_estimators.py
   ```

> **Catatan:** Apabila `dataset_termoelektrik_1.csv` sudah tersedia di direktori utama, Tahap 2 dan Tahap 3 dapat langsung dijalankan tanpa perlu mengulang proses simulasi DFT maupun BoltzTraP dari awal.

---

## 📊 Hasil Simulasi, Pemodelan, & Visualisasi

### 1. Uji Konvergensi DFT & Struktur Elektronik Bulk $\text{SrTiO}_3$

Dari pengujian parameter dasar DFT (kriteria $\Delta E < 1\text{ mRy/sel}$), energi total sistem ($E_{\text{tot}}$) mulai stabil dan konvergen pada **`ecutwfc = 80 Ry`** ($E_{\text{tot}} \approx -562.005\text{ Ry}$) serta grid **`k-points = 6x6x6`** ($E_{\text{tot}} \approx -562.003\text{ Ry}$). Plot *Projected Density of States* (PDOS) dan *Band Structure* memperlihatkan bahwa $\text{SrTiO}_3$ kubik ($Pm\bar{3}m$) bersifat semikonduktor dengan celah pita tak langsung ($\text{R} \rightarrow \Gamma$), di mana puncak pita valensi didominasi orbital $\text{O-}2p$ sedangkan dasar pita konduksi didominasi orbital $\text{Ti-}3d$ ($t_{2g}$) yang relatif datar, dengan energi Fermi pada $E_F = 10.7633\text{ eV}$.

| Uji Konvergensi `ecutwfc` | Uji Konvergensi *k-points* |
| :---: | :---: |
| ![Konvergensi ecutwfc](results/ecutwfc_convergence.jpeg) | ![Konvergensi k-points](results/kpoints_convergence.jpeg) |

| Projected Density of States (PDOS) | Struktur Pita Elektronik (*Band Structure*) |
| :---: | :---: |
| ![PDOS SrTiO3](results/pdos_srtio3.jpeg) | ![Band Structure SrTiO3](results/bands_srtio3.jpeg) |

---

### 2. Akurasi Model Random Forest & Analisis Sensitivitas SHAP

Dengan konfigurasi **`n_estimators = 200`**, `max_depth = 15`, dan `random_state = 42`, model *Random Forest Regression* mencapai performa prediksi yang sangat akurat pada data uji:

| Metrik Evaluasi | Nilai | Keterangan |
| :--- | :---: | :--- |
| **$R^2$ Score** | **`0.9988`** (`0.99882`) | Variasi nilai $ZT$ terepresentasikan dengan sangat baik |
| **RMSE** | **`0.0045`** (`0.004543`) | Simpangan akar kuadrat rata-rata sangat kecil |
| **MAE** | **`0.0013`** (`0.001251`) | Galat mutlak rata-rata mendekati nol |

Berdasarkan **SHAP Summary Plot** dan **SHAP Feature Importance (Mean Absolute)**, peringkat sensitivitas parameter fisis terhadap prediksi $ZT$ dari yang paling dominan adalah sebagai berikut:

1. **`Electrical_Conductivity` ($\sigma$)** (`+0.06`): Fitur dengan sensitivitas global tertinggi. Sebaran titik merah (nilai $\sigma$ tinggi) di sisi negatif dan titik biru di sisi positif menunjukkan efek *trade-off* non-linier: peningkatan konduktivitas listrik yang terlalu besar pada tingkat doping tinggi justru menekan koefisien Seebeck ($S$) dan meningkatkan konduktivitas termal elektronik ($\kappa_e$).
2. **`Electronic_Thermal_Cond` ($\kappa_e$)** (`+0.05`): Berpengaruh terbesar kedua karena berkontribusi langsung memperbesar total konduktivitas termal pada penyebut persamaan $ZT$ (terkait dengan $\sigma$ melalui hukum Wiedemann–Franz, $\kappa_e = L\sigma T$).
3. **`Temperature_K` ($T$)** (`+0.02`): Titik merah (suhu tinggi mendekati $1000\text{ K}$) dominan berada pada sisi SHAP positif, memperlihatkan bahwa kenaikan temperatur meningkatkan performa termoelektrik bulk $\text{SrTiO}_3$.
4. **`Seebeck_Coefficient` ($S$)** (`+0.02`): Memberikan kontribusi positif moderat terhadap peningkatan $ZT$ pada rentang konsentrasi pembawa muatan yang sesuai.
5. **`Carrier_Concentration` ($n$) & `Chemical_Potential_eV` ($\mu$)** (`+0`): Kontribusi marjinal langsungnya sangat kecil karena perannya sebagai variabel pengendali hulu telah terwakili secara langsung oleh besaran-besaran transpor hilir ($\sigma$, $\kappa_e$, dan $S$).

| SHAP Summary Plot | SHAP Feature Importance (Bar Plot) |
| :---: | :---: |
| ![SHAP Summary Plot](results/shap_summary_plot.png) | ![SHAP Bar Plot](results/shap_bar_plot.png) |

---

### 3. Analisis Biaya Komputasi vs Ukuran Data ($N$) & Identifikasi *Bottleneck*

Untuk mengevaluasi efisiensi program terhadap pertambahan jumlah sampel, kami mencatat *wall-clock time*, *CPU time*, dan puncak alokasi memori (`Peak RAM`) dari $N = 1.000$ hingga ukuran dataset penuh $N = 12.110$:

| Ukuran Dataset ($N$) | *Wall-Clock Time* (s) | *CPU Time* (s) | *Peak RAM* (MB) |
| :---: | :---: | :---: | :---: |
| `1000` | `4.2101` | `4.9375` | `1.58` |
| `3000` | `3.8943` | `6.6250` | `1.25` |
| `6000` | `4.0065` | `9.5312` | `1.92` |
| `9000` | `4.3263` | `13.7031` | `2.83` |
| `12110` | `4.6839` | `18.2344` | `3.76` |

*CPU time* meningkat secara hampir linear terhadap ukuran data $N$, sementara *wall-clock time* tetap stabil di kisaran $3.89\text{–}4.68\text{ detik}$ karena beban pelatihan pohon didistribusikan ke seluruh inti prosesor (`n_jobs=-1`). Ketika waktu eksekusi dipecah per tahap program, ditemukan bahwa ***bottleneck* komputasi utama** terletak pada kalkulasi eksak nilai SHAP:

| Tahap Eksekusi Program | Waktu Eksekusi (s) | Analisis Performa |
| :--- | :---: | :--- |
| **Training Random Forest** | `2.6502` | Cepat karena pelatihan pohon berjalan paralel multi-inti |
| **Prediksi Random Forest** | `0.1340` | Sangat ringan untuk evaluasi seluruh data uji |
| **Kalkulasi SHAP (`TreeExplainer`)** | `411.6315` | ***Bottleneck* utama** karena mengevaluasi kontribusi eksak seluruh kombinasi fitur di setiap simpul pohon untuk ribuan sampel uji |

---

### 4. Biaya Komputasi & Konvergensi Galat terhadap Jumlah Pohon (`n_estimators`)

Kami juga mengevaluasi pengaruh variasi jumlah pohon keputusan (`n_estimators` dari $10$ hingga $250$) terhadap akurasi model ($R^2$, RMSE, MAE) sekaligus biaya komputasinya (*wall-clock time*, *CPU time*, dan `Peak RAM`):

| `n_estimators` | *Wall-Clock Time* (s) | *CPU Time* (s) | *Peak RAM* (MB) | $R^2$ Score | RMSE | MAE | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `10` | `0.4137` | `0.9844` | `3.77` | `0.99805` | `0.005834` | `0.001686` | Galat awal relatif tinggi |
| `30` | `0.8503` | `2.8333` | `3.57` | `0.99861` | `0.004932` | `0.001374` | Penurunan galat signifikan |
| `50` | `1.2764` | `4.6615` | `3.59` | `0.99864` | `0.004875` | `0.001348` | Mulai mendekati stabil |
| `100` | `2.4448` | `9.1719` | `3.61` | `0.99872` | `0.004728` | `0.001282` | Stabil |
| `150` | `3.6694` | `13.9010` | `3.63` | `0.99881` | `0.004554` | `0.001256` | Konvergen |
| **`200`** | **`4.8413`** | **`18.5521`** | **`3.65`** | **`0.99882`** | **`0.004543`** | **`0.001251`** | **✅ Model optimal terpilih** |
| `250` | `5.7783` | `22.7552` | `3.68` | `0.99880` | `0.004587` | `0.001256` | Sudah jenuh (*plateau*) |

* **Skala Waktu Komputasi Linear:** Penambahan jumlah pohon meningkatkan waktu eksekusi secara linear dengan tren empiris:
  $$t_{\text{wall}}(N_{\text{pohon}}) \approx 22.819\text{ ms/pohon} + 0.1781\text{ s}$$
* **Efisiensi Memori & Titik Optimal:** Kebutuhan memori puncak sangat ringan dan stabil di kisaran $3.57\text{–}3.77\text{ MB}$, sedangkan galat RMSE dan MAE mencapai titik minimum pada **`n_estimators = 200`** sebelum mendatar pada `n_estimators = 250`.

| Kurva Biaya Komputasi vs Ukuran Data ($N$) | Kurva Konvergensi Galat vs Jumlah Pohon |
| :---: | :---: |
| ![Kurva Biaya Komputasi N](results/kurva_biaya_komputasi.png) | ![Kurva Konvergensi n_estimators](results/konvergensi_n_estimators.png) |

| Skala Waktu Komputasi & Kebutuhan Memori Puncak RFR vs Jumlah Pohon |
| :---: |
| ![Biaya Komputasi vs Jumlah Pohon](results/biaya_komputasi_n_estimators.png) |

---

## Batas Keberlakuan & Asumsi Model

* **Aproksimasi Waktu Relaksasi Konstan (CRTA):** Nilai $\sigma$ dan $\kappa_e$ dihitung dengan asumsi $\tau = 1.0 \times 10^{-14}\text{ s}$ yang konstan terhadap energi maupun temperatur.
* **Konduktivitas Termal Kisi Konstan:** Nilai $\kappa_l = 6.0\text{ W/m}\cdot\text{K}$ diasumsikan tetap di seluruh rentang suhu $300\text{–}1000\text{ K}$.
* **Domain Validitas Model *Machine Learning*:** Prediksi *Random Forest* akurat di dalam rentang interpolasi data latih ($300\text{ K} \le T \le 1000\text{ K}$) dan tidak ditujukan untuk ekstrapolasi jauh di luar batas temperatur tersebut.

---

## Tim Peneliti & Sitasi

**Kelompok 6 — Mata Kuliah Fisika Komputasi (2026)**  
Program Studi Fisika, Fakultas Pendidikan Matematika dan Ilmu Pengetahuan Alam  
**Universitas Pendidikan Indonesia (UPI)**

* **Indri Novita** (`2406387`)
* **Nabila Maharani** (`2400729`)
* **Nabilah Sulaimah Zahroh** (`2406310`)
* **Rd. Sri Haifa Nurul Azmi** (`2407505`)
