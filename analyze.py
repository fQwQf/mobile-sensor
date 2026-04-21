#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats, signal
import os

# ============================================================
# Configuration
# ============================================================
BASE = "/data1/tongjizhou/mobile-sensor/extracted"
OUT  = "/data1/tongjizhou/mobile-sensor/figures"
os.makedirs(OUT, exist_ok=True)

SESSIONS = {
    "session1": {"label": "Session 1: 兜里骑车", "short": "兜里骑车", "color": "#e74c3c"},
    "session2": {"label": "Session 2: 车上骑车", "short": "车上骑车", "color": "#3498db"},
    "session3": {"label": "Session 3: 手持走路", "short": "手持走路", "color": "#2ecc71"},
}

SENSORS = ["Accelerometer", "Gyroscope", "TotalAcceleration", "Gravity", "Orientation"]

import matplotlib.font_manager as fm
_font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(_font_path)
_cjk_font = fm.FontProperties(fname=_font_path).get_name()

plt.rcParams.update({
    'font.size': 11,
    'font.family': [_cjk_font, 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.figsize': (14, 5),
    'figure.dpi': 150,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.facecolor': 'white',
})

# ============================================================
# Load Data
# ============================================================
def load_session(session_name):
    """Load all sensor CSVs for a session into a dict of DataFrames."""
    data = {}
    path = os.path.join(BASE, session_name)
    for sensor in SENSORS:
        fpath = os.path.join(path, f"{sensor}.csv")
        if os.path.exists(fpath):
            df = pd.read_csv(fpath)
            data[sensor] = df
    return data

all_data = {}
for s in SESSIONS:
    all_data[s] = load_session(s)
    print(f"Loaded {s}: {', '.join(f'{k}({len(v)} rows)' for k,v in all_data[s].items())}")

# ============================================================
# 1. Overview Statistics Table
# ============================================================
print("\n" + "="*80)
print("1. 数据集概览 (Dataset Overview)")
print("="*80)

overview_rows = []
for sname, meta in SESSIONS.items():
    d = all_data[sname]
    acc = d["Accelerometer"]
    gyro = d["Gyroscope"]
    total_acc = d["TotalAcceleration"]
    dur = acc["seconds_elapsed"].max() - acc["seconds_elapsed"].min()

    # Compute magnitude
    acc["mag"] = np.sqrt(acc["x"]**2 + acc["y"]**2 + acc["z"]**2)
    total_acc["mag"] = np.sqrt(total_acc["x"]**2 + total_acc["y"]**2 + total_acc["z"]**2)
    gyro["mag"] = np.sqrt(gyro["x"]**2 + gyro["y"]**2 + gyro["z"]**2)

    overview_rows.append({
        "Session": meta["label"],
        "持续时间(s)": round(dur, 1),
        "采样数": len(acc),
        "采样率(Hz)": round(len(acc)/dur, 1) if dur > 0 else 0,
        "加速度幅值均值(m/s²)": round(acc["mag"].mean(), 3),
        "加速度幅值标准差": round(acc["mag"].std(), 3),
        "TotalAcc幅值均值(m/s²)": round(total_acc["mag"].mean(), 3),
        "TotalAcc幅值标准差": round(total_acc["mag"].std(), 3),
        "角速度幅值均值(rad/s)": round(gyro["mag"].mean(), 4),
        "角速度幅值标准差": round(gyro["mag"].std(), 4),
    })

overview_df = pd.DataFrame(overview_rows)
print(overview_df.to_string(index=False))

# ============================================================
# 2. Per-axis Statistics
# ============================================================
print("\n" + "="*80)
print("2. 各轴加速度统计 (Per-axis Accelerometer Statistics)")
print("="*80)

for sname, meta in SESSIONS.items():
    acc = all_data[sname]["Accelerometer"]
    total = all_data[sname]["TotalAcceleration"]
    gyro = all_data[sname]["Gyroscope"]
    print(f"\n--- {meta['label']} ---")
    print(f"  Accelerometer (linear):")
    for axis in ['x', 'y', 'z']:
        print(f"    {axis}: mean={acc[axis].mean():.4f}, std={acc[axis].std():.4f}, "
              f"min={acc[axis].min():.4f}, max={acc[axis].max():.4f}")
    print(f"  TotalAcceleration (with gravity):")
    for axis in ['x', 'y', 'z']:
        print(f"    {axis}: mean={total[axis].mean():.4f}, std={total[axis].std():.4f}, "
              f"min={total[axis].min():.4f}, max={total[axis].max():.4f}")
    print(f"  Gyroscope:")
    for axis in ['x', 'y', 'z']:
        print(f"    {axis}: mean={gyro[axis].mean():.4f}, std={gyro[axis].std():.4f}, "
              f"min={gyro[axis].min():.4f}, max={gyro[axis].max():.4f}")

# ============================================================
# 3. FIGURE: Accelerometer magnitude time series (3 sessions)
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle("Linear Acceleration Magnitude Comparison", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    t = acc["seconds_elapsed"] - acc["seconds_elapsed"].iloc[0]
    mag = acc["mag"]
    axes[i].plot(t, mag, color=meta["color"], alpha=0.6, linewidth=0.3)
    # Moving average
    window = max(1, len(t) // 200)
    ma = mag.rolling(window=window, center=True).mean()
    axes[i].plot(t, ma, color='black', linewidth=1.5, label=f'Moving Avg (w={window})')
    axes[i].set_title(meta["label"], fontsize=13)
    axes[i].set_ylabel("Acceleration (m/s²)")
    axes[i].legend(loc='upper right')
    axes[i].grid(True, alpha=0.3)

axes[2].set_xlabel("Time (seconds)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig1_accel_magnitude_timeseries.png"), bbox_inches='tight')
plt.close()
print("\nSaved: fig1_accel_magnitude_timeseries.png")

# ============================================================
# 4. FIGURE: Total Acceleration magnitude time series
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle("Total Acceleration (with Gravity) Magnitude Comparison", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    total = all_data[sname]["TotalAcceleration"]
    t = total["seconds_elapsed"] - total["seconds_elapsed"].iloc[0]
    mag = total["mag"]
    axes[i].plot(t, mag, color=meta["color"], alpha=0.5, linewidth=0.3)
    window = max(1, len(t) // 200)
    ma = mag.rolling(window=window, center=True).mean()
    axes[i].plot(t, ma, color='black', linewidth=1.5, label=f'Moving Avg')
    axes[i].axhline(y=9.81, color='gray', linestyle='--', alpha=0.5, label='1g = 9.81 m/s²')
    axes[i].set_title(meta["label"], fontsize=13)
    axes[i].set_ylabel("Total Acc (m/s²)")
    axes[i].legend(loc='upper right')
    axes[i].grid(True, alpha=0.3)

axes[2].set_xlabel("Time (seconds)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_total_accel_timeseries.png"), bbox_inches='tight')
plt.close()
print("Saved: fig2_total_accel_timeseries.png")

# ============================================================
# 5. FIGURE: Gyroscope magnitude time series
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle("Angular Velocity (Gyroscope) Magnitude Comparison", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    gyro = all_data[sname]["Gyroscope"]
    t = gyro["seconds_elapsed"] - gyro["seconds_elapsed"].iloc[0]
    mag = gyro["mag"]
    axes[i].plot(t, mag, color=meta["color"], alpha=0.5, linewidth=0.3)
    window = max(1, len(t) // 200)
    ma = mag.rolling(window=window, center=True).mean()
    axes[i].plot(t, ma, color='black', linewidth=1.5, label='Moving Avg')
    axes[i].set_title(meta["label"], fontsize=13)
    axes[i].set_ylabel("Angular Vel (rad/s)")
    axes[i].legend(loc='upper right')
    axes[i].grid(True, alpha=0.3)

axes[2].set_xlabel("Time (seconds)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_gyroscope_timeseries.png"), bbox_inches='tight')
plt.close()
print("Saved: fig3_gyroscope_timeseries.png")

# ============================================================
# 6. FIGURE: Accelerometer XYZ per session
# ============================================================
fig, axes = plt.subplots(3, 3, figsize=(20, 12))
fig.suptitle("Accelerometer XYZ Axes per Session", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    t = acc["seconds_elapsed"] - acc["seconds_elapsed"].iloc[0]
    for j, axis in enumerate(['x', 'y', 'z']):
        axes[i][j].plot(t, acc[axis], color=meta["color"], alpha=0.4, linewidth=0.3)
        window = max(1, len(t) // 200)
        ma = acc[axis].rolling(window=window, center=True).mean()
        axes[i][j].plot(t, ma, color='black', linewidth=1.2)
        axes[i][j].set_title(f"{meta['short']} - {axis.upper()}")
        axes[i][j].set_ylabel(f"Acc {axis} (m/s²)")
        axes[i][j].grid(True, alpha=0.3)

axes[2][0].set_xlabel("Time (s)")
axes[2][1].set_xlabel("Time (s)")
axes[2][2].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig4_accel_xyz.png"), bbox_inches='tight')
plt.close()
print("Saved: fig4_accel_xyz.png")

# ============================================================
# 7. FIGURE: Accelerometer distribution (histogram + KDE)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Linear Acceleration Magnitude Distribution", fontsize=16, fontweight='bold')

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    mag = acc["mag"]
    axes[i].hist(mag, bins=100, density=True, alpha=0.6, color=meta["color"], label='Histogram')
    # KDE
    kde_x = np.linspace(mag.min(), mag.max(), 300)
    kde = stats.gaussian_kde(mag.dropna())
    axes[i].plot(kde_x, kde(kde_x), color='black', linewidth=2, label='KDE')
    axes[i].axvline(mag.mean(), color='blue', linestyle='--', label=f'Mean={mag.mean():.3f}')
    axes[i].axvline(mag.median(), color='green', linestyle=':', label=f'Median={mag.median():.3f}')
    axes[i].set_title(meta["label"])
    axes[i].set_xlabel("Acceleration Magnitude (m/s²)")
    axes[i].set_ylabel("Density")
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig5_accel_distribution.png"), bbox_inches='tight')
plt.close()
print("Saved: fig5_accel_distribution.png")

# ============================================================
# 8. FIGURE: Gyroscope distribution
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Angular Velocity Magnitude Distribution", fontsize=16, fontweight='bold')

for i, (sname, meta) in enumerate(SESSIONS.items()):
    gyro = all_data[sname]["Gyroscope"]
    mag = gyro["mag"]
    axes[i].hist(mag, bins=100, density=True, alpha=0.6, color=meta["color"], label='Histogram')
    kde_x = np.linspace(mag.min(), mag.max(), 300)
    kde = stats.gaussian_kde(mag.dropna())
    axes[i].plot(kde_x, kde(kde_x), color='black', linewidth=2, label='KDE')
    axes[i].axvline(mag.mean(), color='blue', linestyle='--', label=f'Mean={mag.mean():.4f}')
    axes[i].set_title(meta["label"])
    axes[i].set_xlabel("Angular Velocity Magnitude (rad/s)")
    axes[i].set_ylabel("Density")
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig6_gyro_distribution.png"), bbox_inches='tight')
plt.close()
print("Saved: fig6_gyro_distribution.png")

# ============================================================
# 9. FIGURE: Box plot comparison
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Feature Distribution Comparison Across Sessions", fontsize=16, fontweight='bold')

# Acc magnitude box plots
acc_data = []
acc_labels = []
for sname, meta in SESSIONS.items():
    acc = all_data[sname]["Accelerometer"]
    acc_data.append(acc["mag"].values)
    acc_labels.append(meta["short"])

bp1 = axes[0].boxplot(acc_data, labels=acc_labels, patch_artist=True, showfliers=False)
colors = [SESSIONS[s]["color"] for s in SESSIONS]
for patch, color in zip(bp1['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
axes[0].set_title("Linear Acceleration Magnitude")
axes[0].set_ylabel("m/s²")
axes[0].grid(True, alpha=0.3)

# Gyro magnitude box plots
gyro_data = []
for sname, meta in SESSIONS.items():
    gyro = all_data[sname]["Gyroscope"]
    gyro_data.append(gyro["mag"].values)

bp2 = axes[1].boxplot(gyro_data, labels=acc_labels, patch_artist=True, showfliers=False)
for patch, color in zip(bp2['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
axes[1].set_title("Angular Velocity Magnitude")
axes[1].set_ylabel("rad/s")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig7_boxplot_comparison.png"), bbox_inches='tight')
plt.close()
print("Saved: fig7_boxplot_comparison.png")

# ============================================================
# 10. Frequency Domain Analysis (FFT)
# ============================================================
print("\n" + "="*80)
print("3. 频域分析 (Frequency Domain Analysis)")
print("="*80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Frequency Spectrum Analysis (FFT)", fontsize=16, fontweight='bold')

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    gyro = all_data[sname]["Gyroscope"]

    # Compute sampling rate
    dt = np.median(np.diff(acc["seconds_elapsed"].values))
    fs = 1.0 / dt

    # Acc FFT
    mag_acc = acc["mag"].values
    N = len(mag_acc)
    freqs = np.fft.rfftfreq(N, d=dt)
    fft_vals = np.abs(np.fft.rfft(mag_acc - mag_acc.mean())) / N
    axes[0][i].plot(freqs[1:], fft_vals[1:], color=meta["color"], linewidth=0.5)
    axes[0][i].set_title(f"{meta['short']} - Acc Spectrum")
    axes[0][i].set_xlabel("Frequency (Hz)")
    axes[0][i].set_ylabel("Amplitude")
    axes[0][i].set_xlim(0, 10)
    axes[0][i].grid(True, alpha=0.3)

    # Find dominant frequency
    peak_idx = np.argmax(fft_vals[1:]) + 1
    print(f"  {meta['short']} Acc dominant freq: {freqs[peak_idx]:.2f} Hz (amplitude: {fft_vals[peak_idx]:.4f})")

    # Gyro FFT
    mag_gyro = gyro["mag"].values
    N_g = len(mag_gyro)
    freqs_g = np.fft.rfftfreq(N_g, d=dt)
    fft_vals_g = np.abs(np.fft.rfft(mag_gyro - mag_gyro.mean())) / N_g
    axes[1][i].plot(freqs_g[1:], fft_vals_g[1:], color=meta["color"], linewidth=0.5)
    axes[1][i].set_title(f"{meta['short']} - Gyro Spectrum")
    axes[1][i].set_xlabel("Frequency (Hz)")
    axes[1][i].set_ylabel("Amplitude")
    axes[1][i].set_xlim(0, 10)
    axes[1][i].grid(True, alpha=0.3)

    peak_idx_g = np.argmax(fft_vals_g[1:]) + 1
    print(f"  {meta['short']} Gyro dominant freq: {freqs_g[peak_idx_g]:.2f} Hz (amplitude: {fft_vals_g[peak_idx_g]:.4f})")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig8_fft_spectrum.png"), bbox_inches='tight')
plt.close()
print("Saved: fig8_fft_spectrum.png")

# ============================================================
# 11. Orientation Analysis
# ============================================================
print("\n" + "="*80)
print("4. 姿态分析 (Orientation Analysis)")
print("="*80)

fig, axes = plt.subplots(3, 3, figsize=(18, 12))
fig.suptitle("Device Orientation (Roll, Pitch, Yaw) per Session", fontsize=16, fontweight='bold')

orient_labels = ['Roll', 'Pitch', 'Yaw']
orient_cols = ['roll', 'pitch', 'yaw']

for i, (sname, meta) in enumerate(SESSIONS.items()):
    ori = all_data[sname]["Orientation"]
    t = ori["seconds_elapsed"] - ori["seconds_elapsed"].iloc[0]
    for j, (col, label) in enumerate(zip(orient_cols, orient_labels)):
        axes[i][j].plot(t, ori[col], color=meta["color"], alpha=0.4, linewidth=0.3)
        window = max(1, len(t) // 200)
        ma = ori[col].rolling(window=window, center=True).mean()
        axes[i][j].plot(t, ma, color='black', linewidth=1.2)
        axes[i][j].set_title(f"{meta['short']} - {label}")
        axes[i][j].set_ylabel(f"{label} (rad)")
        axes[i][j].grid(True, alpha=0.3)

        # Statistics
        print(f"  {meta['short']} {label}: mean={ori[col].mean():.3f}, std={ori[col].std():.3f}")

for j in range(3):
    axes[2][j].set_xlabel("Time (s)")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig9_orientation.png"), bbox_inches='tight')
plt.close()
print("Saved: fig9_orientation.png")

# ============================================================
# 12. Signal Variability Analysis (windowed std)
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(16, 10))
fig.suptitle("Signal Variability Over Time (Windowed Std Dev)", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    t = acc["seconds_elapsed"] - acc["seconds_elapsed"].iloc[0]
    mag = acc["mag"]

    window_size = max(1, len(t) // 100)
    rolling_std = mag.rolling(window=window_size, center=True).std()

    axes[i].plot(t, rolling_std, color=meta["color"], linewidth=1)
    axes[i].fill_between(t, 0, rolling_std, color=meta["color"], alpha=0.2)
    axes[i].set_title(meta["label"])
    axes[i].set_ylabel("Acc Mag Std (m/s²)")
    axes[i].grid(True, alpha=0.3)

    print(f"  {meta['short']} variability - mean std: {rolling_std.mean():.4f}, max std: {rolling_std.max():.4f}")

axes[2].set_xlabel("Time (seconds)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig10_variability.png"), bbox_inches='tight')
plt.close()
print("Saved: fig10_variability.png")

# ============================================================
# 13. Comparative Summary Table (for report)
# ============================================================
print("\n" + "="*80)
print("5. 综合对比表 (Comparative Summary)")
print("="*80)

summary_rows = []
for sname, meta in SESSIONS.items():
    acc = all_data[sname]["Accelerometer"]
    total = all_data[sname]["TotalAcceleration"]
    gyro = all_data[sname]["Gyroscope"]

    dur = acc["seconds_elapsed"].max() - acc["seconds_elapsed"].min()
    fs = len(acc) / dur if dur > 0 else 0

    summary_rows.append({
        "场景": meta["short"],
        "持续时间": f"{dur:.1f}s ({dur/60:.1f}min)",
        "采样率": f"{fs:.1f} Hz",
        "加速度幅值-均值": f"{acc['mag'].mean():.3f} m/s²",
        "加速度幅值-标准差": f"{acc['mag'].std():.3f}",
        "加速度幅值-峰值": f"{acc['mag'].max():.3f} m/s²",
        "TotalAcc幅值-均值": f"{total['mag'].mean():.3f} m/s²",
        "TotalAcc幅值-标准差": f"{total['mag'].std():.3f}",
        "角速度幅值-均值": f"{gyro['mag'].mean():.4f} rad/s",
        "角速度幅值-标准差": f"{gyro['mag'].std():.4f}",
        "角速度幅值-峰值": f"{gyro['mag'].max():.4f} rad/s",
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))

# ============================================================
# 14. Gravity Vector Analysis
# ============================================================
print("\n" + "="*80)
print("6. 重力向量分析 (Gravity Vector Analysis)")
print("="*80)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Gravity Vector Components per Session", fontsize=16, fontweight='bold')

for i, (sname, meta) in enumerate(SESSIONS.items()):
    grav = all_data[sname]["Gravity"]
    t = grav["seconds_elapsed"] - grav["seconds_elapsed"].iloc[0]
    for axis, color in zip(['x', 'y', 'z'], ['#e74c3c', '#3498db', '#2ecc71']):
        axes[i].plot(t, grav[axis], label=f'g{axis}', alpha=0.5, linewidth=0.3, color=color)
        window = max(1, len(t) // 200)
        ma = grav[axis].rolling(window=window, center=True).mean()
        axes[i].plot(t, ma, color=color, linewidth=1.5)
    axes[i].set_title(meta["label"])
    axes[i].set_ylabel("Gravity (m/s²)")
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

    grav_mag = np.sqrt(grav['x']**2 + grav['y']**2 + grav['z']**2)
    print(f"  {meta['short']}: grav magnitude mean={grav_mag.mean():.3f}, std={grav_mag.std():.4f}")

axes[2].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig11_gravity.png"), bbox_inches='tight')
plt.close()
print("Saved: fig11_gravity.png")

# ============================================================
# 15. Acc Magnitude KDE Overlay
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))
ax.set_title("Acceleration Magnitude Distribution Comparison (KDE)", fontsize=14, fontweight='bold')

for sname, meta in SESSIONS.items():
    acc = all_data[sname]["Accelerometer"]
    mag = acc["mag"]
    kde_x = np.linspace(0, mag.quantile(0.99), 300)
    kde = stats.gaussian_kde(mag.dropna())
    ax.plot(kde_x, kde(kde_x), color=meta["color"], linewidth=2, label=meta["short"])
    ax.fill_between(kde_x, kde(kde_x), alpha=0.15, color=meta["color"])

ax.set_xlabel("Acceleration Magnitude (m/s²)")
ax.set_ylabel("Density")
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig12_accel_kde_overlay.png"), bbox_inches='tight')
plt.close()
print("Saved: fig12_accel_kde_overlay.png")

# ============================================================
# 16. Gyro Magnitude KDE Overlay
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))
ax.set_title("Angular Velocity Magnitude Distribution Comparison (KDE)", fontsize=14, fontweight='bold')

for sname, meta in SESSIONS.items():
    gyro = all_data[sname]["Gyroscope"]
    mag = gyro["mag"]
    kde_x = np.linspace(0, mag.quantile(0.99), 300)
    kde = stats.gaussian_kde(mag.dropna())
    ax.plot(kde_x, kde(kde_x), color=meta["color"], linewidth=2, label=meta["short"])
    ax.fill_between(kde_x, kde(kde_x), alpha=0.15, color=meta["color"])

ax.set_xlabel("Angular Velocity Magnitude (rad/s)")
ax.set_ylabel("Density")
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig13_gyro_kde_overlay.png"), bbox_inches='tight')
plt.close()
print("Saved: fig13_gyro_kde_overlay.png")

print("\n\nAll figures saved to:", OUT)
print("Analysis complete!")
