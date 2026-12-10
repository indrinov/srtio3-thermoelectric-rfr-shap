import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
import shap


def train_rf_and_evaluate_shap(dataset_path):
  """Melatih Random Forest Regression untuk memprediksi ZT dan menghasilkan plot SHAP."""
  print(f" Memuat dataset dari {dataset_path}...")
  df = pd.read_csv(dataset_path)

  # Menampilkan informasi dasar dataset
  print(f"Ukuran dataset: {df.shape}")
  print(df.head())

  # 1. Menentukan Fitur (X) dan Target (y)
  # Pastikan kolom-kolom ini sesuai dengan dataset hasil parsing BoltzTraP Anda
  # Anda juga bisa menambahkan fitur DFT seperti massa efektif (m_star) atau band gap (E_g) jika ada di CSV.
  feature_cols = [
      "Temperature_K",
      "Carrier_Concentration",
      "Seebeck_Coefficient",
      "Electrical_Conductivity",
      "Electronic_Thermal_Cond",
      "Chemical_Potential_eV",
  ]

  # Periksa apakah semua kolom fitur ada di dataframe
  missing_cols = [col for col in feature_cols if col not in df.columns]
  if missing_cols:
    print(
        f"Peringatan: Kolom berikut tidak ditemukan di dataset: {missing_cols}"
    )
    print("Gunakan kolom yang tersedia saja.")
    feature_cols = [col for col in feature_cols if col in df.columns]

  X = df[feature_cols]
  y = df["ZT"]  # Target prediksi adalah Figure of Merit (ZT)

  # Mengatasi missing value atau inf jika ada
  X = X.replace([np.inf, -np.inf], np.nan).dropna()
  y = y[X.index]

  # 2. Membagi Data (Train-Test Split: 80% Latih, 20% Uji)
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )

  # 3. Melatih Model Random Forest Regression
  print("\nMelatih model Random Forest Regressor...")
  rf_model = RandomForestRegressor(
      n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
  )
  rf_model.fit(X_train, y_train)

  # 4. Evaluasi Performa Model
  y_pred = rf_model.predict(X_test)
  r2 = r2_score(y_test, y_pred)
  rmse = root_mean_squared_error(y_test, y_pred)
  mae = mean_absolute_error(y_test, y_pred)

  print("\n--- Performa Model Random Forest ---")
  print(f"R² Score : {r2:.4f}")
  print(f"RMSE     : {rmse:.4f}")
  print(f"MAE      : {mae:.4f}")

  # 5. Analisis SHAP (Explainable AI)
  print("\nMenghitung nilai SHAP (TreeExplainer)...")
  # Menggunakan TreeExplainer yang dioptimalkan khusus untuk model berbasis pohon (Random Forest)
  explainer = shap.TreeExplainer(rf_model)
  shap_values = explainer(X_test)

  # 6. Visualisasi SHAP
  print("Menghasilkan plot SHAP...")

  # A. SHAP Summary Plot (Global Feature Importance & Direct Correlation)
  plt.figure(figsize=(10, 6))
  shap.summary_plot(shap_values, X_test, show=False)
  plt.title(
      "SHAP Summary Plot - Analisis Termoelektrik SrTiO3",
      fontsize=12,
      fontweight="bold",
  )
  plt.tight_layout()
  plt.savefig("shap_summary_plot.png", dpi=300)
  print("-> Disimpan sebagai 'shap_summary_plot.png'")
  plt.close()

  # B. SHAP Bar Plot (Mean Absolute SHAP Value / Peringkat Kepentingan Fitur)
  plt.figure(figsize=(10, 6))
  shap.plots.bar(shap_values, max_display=10, show=False)
  plt.title(
      "SHAP Feature Importance (Mean Absolute)",
      fontsize=12,
      fontweight="bold",
  )
  plt.tight_layout()
  plt.savefig("shap_bar_plot.png", dpi=300)
  print("-> Disimpan sebagai 'shap_bar_plot.png'")
  plt.close()

  print(
      "\nAnalisis selesai! Anda dapat memeriksa file gambar SHAP yang telah"
      " dihasilkan."
  )


if __name__ == "__main__":
  # Ganti dengan nama file CSV hasil parsing BoltzTraP Anda
  dataset_filename = "dataset_termoelektrik_1.csv"

  try:
    train_rf_and_evaluate_shap(dataset_filename)
  except FileNotFoundError:
    print(
        f"File '{dataset_filename}' tidak ditemukan. Jalankan skrip parsing"
        " sebelumnya terlebih dahulu."
    )