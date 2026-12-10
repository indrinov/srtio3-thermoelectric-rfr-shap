#  Pemodelan Sensitivitas Parameter Fisis Persamaan Transpor Boltzmann pada Bulk $\text{SrTiO}_3$ Menggunakan Random Forest Regression dan SHAP

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest-F7931E?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-ff0051)
![Quantum ESPRESSO](https://img.shields.io/badge/DFT-Quantum%20ESPRESSO-green)
![BoltzTraP](https://img.shields.io/badge/Transport-BoltzTraP-orange)

Repositori ini mendokumentasikan alur komputasi, skrip pengolahan data, pemodelan *machine learning*, dan hasil visualisasi dari proyek Fisika Komputasi kami mengenai analisis sifat termoelektrik material perovskit bulk **Stronsium Titanat ($\text{SrTiO}_3$)**. Di proyek ini, kami memadukan simulasi prinsip pertama (**Density Functional Theory / DFT**) dan persamaan transpor semi-klasik (**Boltzmann Transport Equation / BoltzTraP**) dengan **Random Forest Regression** serta **SHAP (*SHapley Additive exPlanations*)** untuk memetakan seberapa besar dan ke arah mana tiap parameter fisis memengaruhi nilai *Figure of Merit* ($ZT$).

---

## 🎯 Latar Belakang & Tujuan Proyek

$\text{SrTiO}_3$ merupakan salah satu kandidat material termoelektrik berbasis oksida yang menarik untuk operasi temperatur tinggi karena kestabilan struktur dan termalnya. Namun, nilai $ZT = \frac{S^2 \sigma T}{\kappa_e + \kappa_l}$ ditentukan oleh besaran-besaran transpor yang saling tarik-menarik (*trade-off*): kenaikan konduktivitas listrik ($\sigma$) umumnya disertai penurunan koefisien Seebeck ($S$) serta kenaikan konduktivitas termal elektronik ($\kappa_e$). Oleh karena itu, diperlukan pendekatan pemodelan yang tidak hanya akurat memprediksi $ZT$, tetapi juga mampu menjelaskan sensitivitas tiap parameter secara kuantitatif.

Tujuan utama yang ingin dicapai dalam proyek ini meliputi:
1. 🔬 **Menghitung struktur elektronik dan sifat transpor termoelektrik bulk $\text{SrTiO}_3$** melalui simulasi *ab initio* DFT (*Quantum ESPRESSO*) yang dilanjutkan dengan penyelesaian persamaan transpor Boltzmann (*BoltzTraP*) pada rentang temperatur $300\text{ K} - 1000\text{ K}$.
2. 🌲 **Membangun model regresi non-linier yang akurat dan tervalidasi** menggunakan *Random Forest Regression* (dengan konfigurasi optimal `n_estimators = 200`) untuk memprediksi $ZT$ dari parameter transpor dan kondisi termodinamika.
3. 🔍 **Mengukur sensitivitas dan arah pengaruh parameter fisis** terhadap nilai $ZT$ secara global maupun lokal menggunakan metode SHAP (`TreeExplainer`), sehingga hubungan *trade-off* antar-besaran transpor dapat diinterpretasikan secara fisis.
4. ⚡ **Mengevaluasi aspek komputasi, akurasi numerik, dan konsistensi fisis**, mencakup pengukuran *wall-clock time*, *CPU time*, penggunaan memori (`Peak RAM`), identifikasi *bottleneck* program, uji konvergensi parameter numerik (DFT dan jumlah pohon *Random Forest*), serta batas keberlakuan asumsi model.

---

## ⚙️ Metodologi & Alur Komputasi

Pengerjaan proyek ini tersusun secara berurutan dalam empat tahap utama:

### 1️⃣ Simulasi Struktur Elektronik (DFT — *Quantum ESPRESSO*)
* Melakukan uji konvergensi energi total ($E_{\text{tot}}$) terhadap energi *cutoff* fungsi gelombang (`ecutwfc` dari $40\text{ Ry}$ hingga $100\text{ Ry}$) dan kerapatan grid *k-points* ($2\times2\times2$ hingga $10\times10\times10$).
* Menghitung *Projected Density of States* (PDOS) dan struktur pita elektronik (*Band Structure*) menggunakan parameter yang telah konvergen (`ecutwfc = 80 Ry`, `k-points = 6x6x6`), dengan posisi energi Fermi diperoleh pada $E_F = 10.7633\text{ eV}$.

### 2️⃣ Perhitungan Transpor Semi-Klasik (*BoltzTraP*)
* Menginterpolasi struktur pita elektronik hasil DFT untuk menyelesaikan persamaan transpor Boltzmann pada rentang temperatur $300\text{ K} - 1000\text{ K}$.
* Menghasilkan keluaran mentah (`*.trace`) yang memuat potensial kimia ($\mu$), temperatur ($T$), konsentrasi pembawa muatan ($n$), koefisien Seebeck ($S$), konduktivitas listrik per waktu relaksasi ($\sigma/\tau$), dan konduktivitas termal elektronik per waktu relaksasi ($\kappa_e/\tau$).

### 3️⃣ *Post-Processing* & Pembentukan Dataset (`SrTiO3_PP_BTE.py`)
* Membaca berkas keluaran BoltzTraP, membersihkan nilai `NaN` maupun tak hingga (`inf`), dan menyusun dataset bersih berjumlah **$12.110$ sampel** (`dataset_termoelektrik.csv`).
* Menghitung besaran transpor absolut menggunakan aproksimasi waktu relaksasi konstan ($\tau = 1.0 \times 10^{-14}\text{ s}$) dan asumsi konduktivitas termal kisi konstan ($\kappa_l = 6.0\text{ W/m}\cdot\text{K}$):
  $$\sigma = \left(\frac{\sigma}{\tau}\right)\tau, \qquad \kappa_e = \left(\frac{\kappa_e}{\tau}\right)\tau, \qquad PF = S^2\sigma, \qquad ZT = \frac{S^2\sigma T}{\kappa_e + \kappa_l}$$

### 4️⃣ Pemodelan Random Forest, Interpretasi SHAP, & *Benchmarking* (`SrTiO3_RFR_SHAP.py` & `analisis_lengkap_srtio3.py`)
* Membagi `dataset_termoelektrik.csv` dengan rasio **80% data latih** ($9.688$ sampel) dan **20% data uji** ($2.422$ sampel) menggunakan `random_state = 42`.
* Melatih model `RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)` dan mengevaluasinya melalui metrik $R^2$, RMSE, dan MAE.
* Menghitung nilai kontribusi fitur menggunakan `shap.TreeExplainer` serta mengukur *wall-clock time*, *CPU time*, penggunaan RAM, *bottleneck* tiap tahap, dan kurva konvergensi `n_estimators`.

---

## 📁 Struktur Direktori Repositori

```text
├── dft_boltztrap/                      # Berkas input/output DFT & keluaran mentah BoltzTraP (*.trace)
├── results/                            # Seluruh grafik hasil konvergensi, struktur elektronik, SHAP, & benchmark
│   ├── ecutwfc_convergence.png
│   ├── kpoints_convergence.png
│   ├── pdos_srtio3.png
│   ├── bands_srtio3.png
│   ├── shap_summary_plot.png
│   ├── shap_bar_plot.png
│   ├── shap_dependence_plot.png
│   ├── kurva_biaya_komputasi.png
│   └── konvergensi_n_estimators.png
├── dataset_termoelektrik.csv           # Dataset bersih hasil post-processing BoltzTraP (12.110 sampel)
├── SrTiO3_PP_BTE.py                    # Skrip parsing & perhitungan besaran termoelektrik dari BoltzTraP
├── SrTiO3_RFR_SHAP.py                  # Skrip pelatihan Random Forest (n_estimators=200) & visualisasi SHAP
├── analisis_lengkap_srtio3.py          # Skrip pengukuran biaya komputasi, bottleneck, & konvergensi pohon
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
   Mengonversi berkas keluaran mentah BoltzTraP (`*.trace`) menjadi dataset tabular siap latih (`dataset_termoelektrik.csv`) lengkap dengan perhitungan besaran transpor absolut dan $ZT$:
   ```bash
   python SrTiO3_PP_BTE.py
   ```

2. **Tahap 2 — Pelatihan Model & Analisis SHAP (`SrTiO3_RFR_SHAP.py`)**
   Melatih model *Random Forest Regression* (`n_estimators = 200`, `max_depth = 15`), menghitung metrik akurasi ($R^2$, RMSE, MAE), serta menyimpan visualisasi sensitivitas SHAP ke dalam folder `results/`:
   ```bash
   python SrTiO3_RFR_SHAP.py
   ```

3. **Tahap 3 — Evaluasi Biaya Komputasi & Konvergensi (`analisis_lengkap_srtio3.py`)**
   Menjalankan *benchmark* waktu eksekusi (*wall-clock* & *CPU time*), pemantauan penggunaan memori (`Peak RAM`), identifikasi *bottleneck*, serta uji konvergensi jumlah pohon:
   ```bash
   python analisis_lengkap_srtio3.py
   ```

> **Catatan:** Apabila `dataset_termoelektrik.csv` sudah tersedia di direktori utama, Tahap 2 dan Tahap 3 dapat langsung dijalankan tanpa perlu mengulang proses simulasi DFT maupun BoltzTraP dari awal.

---

## 📊 Hasil Simulasi, Pemodelan, & Visualisasi

### 1. 🧪 Uji Konvergensi DFT & Struktur Elektronik Bulk $\text{SrTiO}_3$

Dari pengujian parameter dasar DFT, energi total sistem ($E_{\text{tot}}$) mulai stabil dan konvergen pada **`ecutwfc = 80 Ry`** ($E_{\text{tot}} \approx -562.005\text{ Ry}$) serta grid **`k-points = 6x6x6`** ($E_{\text{tot}} \approx -562.003\text{ Ry}$). Plot *Projected Density of States* (PDOS) dan *Band Structure* memperlihatkan bahwa $\text{SrTiO}_3$ bersifat semikonduktor dengan celah pita tak langsung (*indirect band gap*), di mana puncak pita valensi didominasi orbital $\text{O-}2p$ sedangkan dasar pita konduksi didominasi orbital $\text{Ti-}3d$, dengan energi Fermi pada $E_F = 10.7633\text{ eV}$.

| Uji Konvergensi `ecutwfc` | Uji Konvergensi *k-points* |
| :---: | :---: |
| ![Konvergensi ecutwfc](results/ecutwfc_convergence.png) | ![Konvergensi k-points](results/kpoints_convergence.png) |

| Projected Density of States (PDOS) | Struktur Pita Elektronik (*Band Structure*) |
| :---: | :---: |
| ![PDOS SrTiO3](results/pdos_srtio3.png) | ![Band Structure SrTiO3](results/bands_srtio3.png) |

---

### 2. 📈 Akurasi Model Random Forest & Analisis Sensitivitas SHAP

Dengan konfigurasi **`n_estimators = 200`**, `max_depth = 15`, dan `random_state = 42`, model *Random Forest Regression* mencapai performa prediksi yang sangat akurat pada data uji:

| Metrik Evaluasi | Nilai | Keterangan |
| :--- | :---: | :--- |
| **$R^2$ Score** | **`0.99882`** | Variasi nilai $ZT$ terepresentasikan dengan sangat baik |
| **RMSE** | **`0.004543`** | Simpangan akar kuadrat rata-rata sangat kecil |
| **MAE** | **`0.001251`** | Galat mutlak rata-rata mendekati nol |

Berdasarkan **SHAP Summary Plot** dan **SHAP Bar Plot** (`mean(|SHAP value|)`), peringkat sensitivitas parameter fisis terhadap prediksi $ZT$ dari yang paling dominan adalah sebagai berikut:

1. ⚡ **`Electrical_Conductivity` ($\sigma$)** (`+0.06`): Merupakan fitur dengan sensitivitas global tertinggi. Sebaran titik merah (nilai $\sigma$ tinggi) di sisi negatif dan titik biru di sisi positif menunjukkan adanya efek *trade-off* non-linier: peningkatan konduktivitas listrik yang terlalu besar pada tingkat doping tinggi justru menekan koefisien Seebeck ($S$) dan meningkatkan konduktivitas termal elektronik ($\kappa_e$).
2. 🔥 **`Electronic_Thermal_Cond` ($\kappa_e$)** (`+0.05`): Berpengaruh terbesar kedua karena berkontribusi langsung memperbesar total konduktivitas termal pada penyebut persamaan $ZT$.
3. 🌡️ **`Temperature_K` ($T$)** (`+0.02`): Titik merah (suhu tinggi mendekati $1000\text{ K}$) dominan berada pada sisi SHAP positif, memperlihatkan bahwa kenaikan temperatur meningkatkan performa termoelektrik bulk $\text{SrTiO}_3$.
4. 🔋 **`Seebeck_Coefficient` ($S$)** (`+0.02`): Memberikan kontribusi positif moderat terhadap peningkatan $ZT$ pada rentang konsentrasi pembawa yang sesuai.
5. ⚛️ **`Carrier_Concentration` ($n$) & `Chemical_Potential_eV` ($\mu$)** (`~0.00`): Kontribusi rata-rata globalnya kecil dibanding besaran transpor langsung, namun pada *SHAP Dependence Plot* terlihat lonjakan sensitivitas yang tajam di sekitar tepi pita elektronik ($\mu \approx 10\text{ eV}$ dan $\mu \approx 12\text{ eV}$).

| SHAP Summary Plot | SHAP Feature Importance (Bar Plot) |
| :---: | :---: |
| ![SHAP Summary Plot](results/shap_summary_plot.png) | ![SHAP Bar Plot](results/shap_bar_plot.png) |

| Pengaruh Potensial Kimia & Temperatur (SHAP Dependence Plot) |
| :---: |
| ![SHAP Dependence Plot](results/shap_dependence_plot.png) |

---

### 3. ⏱️ Analisis Biaya Komputasi (*Computational Cost*) & Identifikasi *Bottleneck*

Untuk mengevaluasi efisiensi program, kami mencatat *wall-clock time*, *CPU time*, dan puncak alokasi memori (`Peak RAM`) pada variasi ukuran data $N = 1.000$ hingga ukuran dataset penuh $N = 12.110$:

| Ukuran Dataset ($N$) | *Wall-Clock Time* (s) | *CPU Time* (s) | *Peak RAM* (MB) |
| :---: | :---: | :---: | :---: |
| `1000` | `4.2101` | `4.9375` | `1.58` |
| `3000` | `3.8943` | `6.6250` | `1.25` |
| `6000` | `4.0065` | `9.5312` | `1.92` |
| `9000` | `4.3263` | `13.7031` | `2.83` |
| `12110` | `4.6839` | `18.2344` | `3.76` |

Dari hasil tersebut, *CPU time* meningkat secara hampir linear terhadap pertambahan ukuran data $N$, sementara *wall-clock time* tetap stabil di kisaran $3.89\text{–}4.68\text{ detik}$ karena beban pelatihan pohon didistribusikan ke seluruh inti prosesor (`n_jobs=-1`). Ketika waktu eksekusi dipecah per tahap program, ditemukan bahwa ***bottleneck* komputasi utama** terletak pada kalkulasi nilai SHAP:

| Tahap Eksekusi Program | Waktu Eksekusi (s) | Analisis Performa |
| :--- | :---: | :--- |
| **Training Random Forest** | `2.6502` | Cepat karena pelatihan pohon berjalan paralel multi-inti |
| **Prediksi Random Forest** | `0.1340` | Sangat ringan untuk evaluasi seluruh data uji |
| **Kalkulasi SHAP (`TreeExplainer`)** | `411.6315` | ***Bottleneck* utama** karena mengevaluasi kontribusi eksak seluruh kombinasi fitur di setiap simpul pohon untuk ribuan sampel uji |

---

### 4. 🎯 Uji Konvergensi Parameter Model (`n_estimators`)

Uji konvergensi dilakukan dengan memvariasikan jumlah pohon keputusan (`n_estimators`) dari $10$ hingga $250$ untuk memastikan kestabilan akurasi model:

| `n_estimators` | $R^2$ Score | RMSE | MAE | Status Konvergensi |
| :---: | :---: | :---: | :---: | :--- |
| `10` | `0.99805` | `0.005834` | `0.001686` | Galat masih relatif tinggi |
| `30` | `0.99861` | `0.004932` | `0.001374` | Penurunan galat signifikan |
| `50` | `0.99864` | `0.004875` | `0.001348` | Mulai mendekati stabil |
| `100` | `0.99872` | `0.004728` | `0.001282` | Stabil |
| `150` | `0.99881` | `0.004554` | `0.001256` | Konvergen |
| **`200`** | **`0.99882`** | **`0.004543`** | **`0.001251`** | **✅ Konfigurasi optimal yang dipilih** |
| `250` | `0.99880` | `0.004587` | `0.001256` | Sudah jenuh (*plateau*) |

Pada titik **`n_estimators = 200`**, model mencapai nilai $R^2$ tertinggi serta RMSE dan MAE terendah sebelum kurva galat mendatar pada jumlah pohon yang lebih besar.

| Kurva Biaya Komputasi vs Ukuran Data | Kurva Konvergensi Galat vs Jumlah Pohon |
| :---: | :---: |
| ![Kurva Biaya Komputasi](results/kurva_biaya_komputasi.png) | ![Kurva Konvergensi n_estimators](results/konvergensi_n_estimators.png) |

---

## ⚠️ Batas Keberlakuan & Asumsi Model

* **Aproksimasi Waktu Relaksasi Konstan (CRTA):** Nilai $\sigma$ dan $\kappa_e$ dihitung dengan asumsi $\tau = 1.0 \times 10^{-14}\text{ s}$ yang konstan terhadap energi maupun temperatur.
* **Konduktivitas Termal Kisi Konstan:** Nilai $\kappa_l = 6.0\text{ W/m}\cdot\text{K}$ diasumsikan tetap di seluruh rentang suhu $300\text{–}1000\text{ K}$.
* **Domain Validitas Model *Machine Learning*:** Prediksi *Random Forest* akurat di dalam rentang interpolasi data latih ($300\text{ K} \le T \le 1000\text{ K}$) dan tidak ditujukan untuk ekstrapolasi jauh di luar batas temperatur tersebut.

---

## 👥 Tim Penyusun

* **Indri Novita** 
* **Nabila Maharani** 
* **Nabilah Sulaimah Zahroh**
* **Rd. Sri Haifa Nurul Azmi** 

