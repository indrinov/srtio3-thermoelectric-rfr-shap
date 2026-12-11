import time
import tracemalloc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Skala biaya komputasi RFR terhadap jumlah pohon
tree_list = [10, 30, 50, 100, 150, 200, 250]
n_repeats = 3

wall_times, cpu_times, ram_peaks = [], [], []
r2_scores, rmse_scores, mae_scores = [], [], []

print("=== SKALA BIAYA KOMPUTASI PROSES RFR VS JUMLAH POHON ===")
for n_trees in tree_list:
  w_runs, c_runs, r_runs = [], [], []
  r2_runs, rmse_runs, mae_runs = [], [], []

  for _ in range(n_repeats):
    tracemalloc.start()
    t_w0 = time.perf_counter()
    t_c0 = time.process_time()

    model = RandomForestRegressor(
        n_estimators=n_trees, max_depth=15, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    t_wall = time.perf_counter() - t_w0
    t_cpu = time.process_time() - t_c0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    w_runs.append(t_wall)
    c_runs.append(t_cpu)
    r_runs.append(peak / 1e6)

    r2_runs.append(r2_score(y_test, y_pred))
    rmse_runs.append(root_mean_squared_error(y_test, y_pred))
    mae_runs.append(mean_absolute_error(y_test, y_pred))

  mean_w = float(np.mean(w_runs))
  mean_c = float(np.mean(c_runs))
  mean_r = float(np.mean(r_runs))

  wall_times.append(mean_w)
  cpu_times.append(mean_c)
  ram_peaks.append(mean_r)
  r2_scores.append(float(np.mean(r2_runs)))
  rmse_scores.append(float(np.mean(rmse_runs)))
  mae_scores.append(float(np.mean(mae_runs)))

  print(
      f"n_estimators = {n_trees:3d} | Wall-clock = {mean_w:.4f} s | "
      f"CPU time = {mean_c:.4f} s | Peak RAM = {mean_r:.2f} MB | "
      f"RMSE = {rmse_scores[-1]:.6f}"
  )

# Regresi linear sederhana wall-clock time terhadap jumlah pohon
slope_w, intercept_w = np.polyfit(tree_list, wall_times, 1)
est_wall_times = [slope_w * n + intercept_w for n in tree_list]
print(
    f"\nTren linear wall-clock RFR: t_wall(N) ≈ {slope_w * 1000:.3f} ms/pohon "
    f"+ {intercept_w:.4f} s"
)

df_rfr_scale = pd.DataFrame({
    "n_estimators": tree_list,
    "wall_clock_s": wall_times,
    "est_wall_clock_s": est_wall_times,
    "cpu_time_s": cpu_times,
    "peak_ram_mb": ram_peaks,
    "R2": r2_scores,
    "RMSE": rmse_scores,
    "MAE": mae_scores,
})
df_rfr_scale.to_csv("skala_biaya_rfr_jumlah_pohon.csv", index=False)

# 3. Visualisasi
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

axes[0].plot(tree_list, wall_times, "o-", label="Wall-clock Time (s)")
axes[0].plot(tree_list, est_wall_times, "--", label="Tren Linear Wall-clock")
axes[0].plot(tree_list, cpu_times, "s--", label="CPU Time (s)")
axes[0].axvline(200, color="gray", linestyle=":", label="Pilihan Model (n=200)")
axes[0].set_xlabel("Jumlah Pohon (n_estimators)")
axes[0].set_ylabel("Waktu Eksekusi (detik)")
axes[0].set_title("Skala Waktu Komputasi RFR vs Jumlah Pohon")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(tree_list, ram_peaks, "d-", color="tab:green", label="Peak RAM (MB)")
axes[1].axvline(200, color="gray", linestyle=":", label="Pilihan Model (n=200)")
axes[1].set_xlabel("Jumlah Pohon (n_estimators)")
axes[1].set_ylabel("Peak RAM (MB)")
axes[1].set_title("Kebutuhan Memori Puncak RFR vs Jumlah Pohon")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("skala_biaya_rfr_jumlah_pohon.png", dpi=300)
plt.close()