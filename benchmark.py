import time
import tracemalloc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
import shap

# 1. Memuat dataset
df = pd.read_csv("dataset_termoelektrik_1.csv")
feature_cols = [
    "Temperature_K",
    "Chemical_Potential_eV",
    "Carrier_Concentration",
    "Seebeck_Coefficient",
    "Electrical_Conductivity",
    "Electronic_Thermal_Cond",
]
feature_cols = [c for c in feature_cols if c in df.columns]

X = df[feature_cols].replace([np.inf, -np.inf], np.nan).dropna()
y = df.loc[X.index, "ZT"]

# ==============================================================================
# BAGIAN A: BIAYA KOMPUTASI VS UKURAN DATA (N)
# ==============================================================================
print("=== 1. SKALA BIAYA KOMPUTASI TERHADAP UKURAN DATA (N) ===")
sample_sizes = [1000, 3000, 6000, 9000, len(X)]
wall_times, cpu_times, ram_peaks = [], [], []

for n in sample_sizes:
  X_sub = X.iloc[:n]
  y_sub = y.iloc[:n]
  X_tr, X_te, y_tr, y_te = train_test_split(
      X_sub, y_sub, test_size=0.2, random_state=42
  )

  tracemalloc.start()
  t_w0 = time.perf_counter()
  t_c0 = time.process_time()

  model = RandomForestRegressor(
      n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
  )
  model.fit(X_tr, y_tr)
  _ = model.predict(X_te)

  t_wall = time.perf_counter() - t_w0
  t_cpu = time.process_time() - t_c0
  _, peak = tracemalloc.get_traced_memory()
  tracemalloc.stop()

  wall_times.append(t_wall)
  cpu_times.append(t_cpu)
  ram_peaks.append(peak / 1e6)
  print(
      f"N = {n:5d} | Wall-clock = {t_wall:.4f} s | CPU time = {t_cpu:.4f} s |"
      f" Peak RAM = {peak/1e6:.2f} MB"
  )

# Simpan kurva kompleksitas praktis
plt.figure(figsize=(7, 4.5))
plt.plot(sample_sizes, wall_times, "o-", label="Wall-clock Time (s)")
plt.plot(sample_sizes, cpu_times, "s--", label="CPU Time (s)")
plt.xlabel("Ukuran Dataset (N)")
plt.ylabel("Waktu Eksekusi (detik)")
plt.title("Kurva Biaya Komputasi Random Forest vs Ukuran Data")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("kurva_biaya_komputasi.png", dpi=300)
plt.close()

# ==============================================================================
# BAGIAN B: IDENTIFIKASI BOTTLENECK PER TAHAP
# ==============================================================================
print("\n=== 2. IDENTIFIKASI BOTTLENECK PER TAHAP PROGRAM ===")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

t0 = time.perf_counter()
rf = RandomForestRegressor(
    n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
t_fit = time.perf_counter() - t0

t0 = time.perf_counter()
y_pred = rf.predict(X_test)
t_pred = time.perf_counter() - t0

t0 = time.perf_counter()
explainer = shap.TreeExplainer(rf)
shap_values = explainer(X_test)
t_shap = time.perf_counter() - t0

print(f"Tahap Training RF   : {t_fit:.4f} s")
print(f"Tahap Prediksi RF   : {t_pred:.4f} s")
print(f"Tahap Hitung SHAP   : {t_shap:.4f} s  <-- Bottleneck utama")

# ==============================================================================
# BAGIAN C: UJI KONVERGENSI & GALAT (n_estimators)
# ==============================================================================
print("\n=== 3. UJI KONVERGENSI PARAMETER MODEL & GALAT ===")
tree_list = [10, 30, 50, 100, 150, 200, 250]
rmse_list, mae_list, r2_list = [], [], []

for n_trees in tree_list:
  m = RandomForestRegressor(
      n_estimators=n_trees, max_depth=15, random_state=42, n_jobs=-1
  )
  m.fit(X_train, y_train)
  yp = m.predict(X_test)

  r2_list.append(r2_score(y_test, yp))
  rmse_list.append(root_mean_squared_error(y_test, yp))
  mae_list.append(mean_absolute_error(y_test, yp))
  r2 = r2_score(y_test, yp)
  rmse = root_mean_squared_error(y_test, yp)
  mae = mean_absolute_error(y_test, yp)
  mask = y_test > 1e-6  # hindari pembagian mendekati nol
  mape = np.mean(np.abs((y_test[mask] - yp[mask]) / y_test[mask])) * 100

  print(
      f"n_estimators = {n_trees:3d} | R2 = {r2:.5f} | RMSE = {rmse:.6f} | MAE"
      f" = {mae:.6f} | Galat Relatif (MAPE) = {mape:.2f}%"
  )

# Plot Konvergensi Galat (RMSE & MAE) terhadap Jumlah Pohon
plt.figure(figsize=(7, 4.5))
plt.plot(tree_list, rmse_list, "o-", label="RMSE")
plt.plot(tree_list, mae_list, "s--", label="MAE")
plt.xlabel("Jumlah Pohon (n_estimators)")
plt.ylabel("Nilai Galat")
plt.title("Uji Konvergensi Galat Random Forest vs Jumlah Pohon")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("konvergensi_n_estimators.png", dpi=300)
plt.close()