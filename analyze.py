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
fig.suptitle("线性加速度幅值时序对比", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    t = acc["seconds_elapsed"] - acc["seconds_elapsed"].iloc[0]
    mag = acc["mag"]
    axes[i].plot(t, mag, color=meta["color"], alpha=0.6, linewidth=0.3)
    # Moving average
    window = max(1, len(t) // 200)
    ma = mag.rolling(window=window, center=True).mean()
    axes[i].plot(t, ma, color='black', linewidth=1.5, label=f'滑动平均 (w={window})')
    axes[i].set_title(meta["label"], fontsize=13)
    axes[i].set_ylabel("加速度 (m/s²)")

axes[2].set_xlabel("时间 (秒)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig1_accel_magnitude_timeseries.png"), bbox_inches='tight')
plt.close()
print("\nSaved: fig1_accel_magnitude_timeseries.png")

# ============================================================
# 4. FIGURE: Total Acceleration magnitude time series
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle("总加速度（含重力）幅值时序对比", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    total = all_data[sname]["TotalAcceleration"]
    t = total["seconds_elapsed"] - total["seconds_elapsed"].iloc[0]
    mag = total["mag"]
    axes[i].plot(t, mag, color=meta["color"], alpha=0.5, linewidth=0.3)
    window = max(1, len(t) // 200)
    ma = mag.rolling(window=window, center=True).mean()
    axes[i].plot(t, ma, color='black', linewidth=1.5, label='滑动平均')
    axes[i].axhline(y=9.81, color='gray', linestyle='--', alpha=0.5, label='1g = 9.81 m/s²')
    axes[i].set_title(meta["label"], fontsize=13)
    axes[i].set_ylabel("总加速度 (m/s²)")

axes[2].set_xlabel("时间 (秒)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_total_accel_timeseries.png"), bbox_inches='tight')
plt.close()
print("Saved: fig2_total_accel_timeseries.png")

# ============================================================
# 5. FIGURE: Gyroscope magnitude time series
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle("角速度（陀螺仪）幅值时序对比", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    gyro = all_data[sname]["Gyroscope"]
    t = gyro["seconds_elapsed"] - gyro["seconds_elapsed"].iloc[0]
    mag = gyro["mag"]
    axes[i].plot(t, mag, color=meta["color"], alpha=0.5, linewidth=0.3)
    window = max(1, len(t) // 200)
    ma = mag.rolling(window=window, center=True).mean()
    axes[i].plot(t, ma, color='black', linewidth=1.5, label='滑动平均')
    axes[i].set_title(meta["label"], fontsize=13)
    axes[i].set_ylabel("角速度 (rad/s)")

axes[2].set_xlabel("时间 (秒)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_gyroscope_timeseries.png"), bbox_inches='tight')
plt.close()
print("Saved: fig3_gyroscope_timeseries.png")

# ============================================================
# 6. FIGURE: Accelerometer XYZ per session
# ============================================================
fig, axes = plt.subplots(3, 3, figsize=(20, 12))
fig.suptitle("加速度各轴时序对比", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    t = acc["seconds_elapsed"] - acc["seconds_elapsed"].iloc[0]
    for j, axis in enumerate(['x', 'y', 'z']):
        axes[i][j].plot(t, acc[axis], color=meta["color"], alpha=0.4, linewidth=0.3)
        window = max(1, len(t) // 200)
        ma = acc[axis].rolling(window=window, center=True).mean()
        axes[i][j].plot(t, ma, color='black', linewidth=1.2)
        axes[i][j].set_title(f"{meta['short']} - {axis.upper()}轴加速度")
        axes[i][j].set_ylabel(f"{axis.upper()}轴加速度 (m/s²)")
        axes[i][j].grid(True, alpha=0.3)

axes[2][0].set_xlabel("时间 (秒)")
axes[2][1].set_xlabel("时间 (秒)")
axes[2][2].set_xlabel("时间 (秒)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig4_accel_xyz.png"), bbox_inches='tight')
plt.close()
print("Saved: fig4_accel_xyz.png")

# ============================================================
# 7. FIGURE: Accelerometer distribution (histogram + KDE)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("线性加速度幅值分布", fontsize=16, fontweight='bold')

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    mag = acc["mag"]
    axes[i].hist(mag, bins=100, density=True, alpha=0.6, color=meta["color"], label='直方图')
    # KDE
    kde_x = np.linspace(mag.min(), mag.max(), 300)
    kde = stats.gaussian_kde(mag.dropna())
    axes[i].plot(kde_x, kde(kde_x), color='black', linewidth=2, label='核密度估计')
    axes[i].axvline(mag.mean(), color='blue', linestyle='--', label=f'均值={mag.mean():.3f}')
    axes[i].axvline(mag.median(), color='green', linestyle=':', label=f'中位数={mag.median():.3f}')
    axes[i].set_title(meta["label"])
    axes[i].set_xlabel("加速度幅值 (m/s²)")
    axes[i].set_ylabel("概率密度")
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
fig.suptitle("角速度幅值分布", fontsize=16, fontweight='bold')

for i, (sname, meta) in enumerate(SESSIONS.items()):
    gyro = all_data[sname]["Gyroscope"]
    mag = gyro["mag"]
    axes[i].hist(mag, bins=100, density=True, alpha=0.6, color=meta["color"], label='直方图')
    kde_x = np.linspace(mag.min(), mag.max(), 300)
    kde = stats.gaussian_kde(mag.dropna())
    axes[i].plot(kde_x, kde(kde_x), color='black', linewidth=2, label='核密度估计')
    axes[i].axvline(mag.mean(), color='blue', linestyle='--', label=f'均值={mag.mean():.4f}')
    axes[i].set_title(meta["label"])
    axes[i].set_xlabel("角速度幅值 (rad/s)")
    axes[i].set_ylabel("概率密度")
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
fig.suptitle("各场景特征分布对比", fontsize=16, fontweight='bold')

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
axes[0].set_title("线性加速度幅值")
axes[0].set_ylabel("m/s²")
axes[0].grid(True, alpha=0.3)

gyro_data = []
for sname, meta in SESSIONS.items():
    gyro = all_data[sname]["Gyroscope"]
    gyro_data.append(gyro["mag"].values)

bp2 = axes[1].boxplot(gyro_data, labels=acc_labels, patch_artist=True, showfliers=False)
for patch, color in zip(bp2['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
axes[1].set_title("角速度幅值")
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
fig.suptitle("频谱分析（FFT）", fontsize=16, fontweight='bold')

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
    axes[0][i].set_title(f"{meta['short']} - 加速度频谱")
    axes[0][i].set_xlabel("频率 (Hz)")
    axes[0][i].set_ylabel("幅值")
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
    axes[1][i].set_title(f"{meta['short']} - 陀螺仪频谱")
    axes[1][i].set_xlabel("频率 (Hz)")
    axes[1][i].set_ylabel("幅值")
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
fig.suptitle("设备姿态（Roll, Pitch, Yaw）时序对比", fontsize=16, fontweight='bold')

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
    axes[2][j].set_xlabel("时间 (s)")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig9_orientation.png"), bbox_inches='tight')
plt.close()
print("Saved: fig9_orientation.png")

# ============================================================
# 12. Signal Variability Analysis (windowed std)
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(16, 10))
fig.suptitle("信号变异性时序分析（窗口标准差）", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    t = acc["seconds_elapsed"] - acc["seconds_elapsed"].iloc[0]
    mag = acc["mag"]

    window_size = max(1, len(t) // 100)
    rolling_std = mag.rolling(window=window_size, center=True).std()

    axes[i].plot(t, rolling_std, color=meta["color"], linewidth=1)
    axes[i].fill_between(t, 0, rolling_std, color=meta["color"], alpha=0.2)
    axes[i].set_title(meta["label"])
    axes[i].set_ylabel("加速度幅值标准差 (m/s²)")
    axes[i].grid(True, alpha=0.3)

    print(f"  {meta['short']} variability - mean std: {rolling_std.mean():.4f}, max std: {rolling_std.max():.4f}")

axes[2].set_xlabel("时间 (秒)")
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
fig.suptitle("重力向量各分量时序对比", fontsize=16, fontweight='bold')

for i, (sname, meta) in enumerate(SESSIONS.items()):
    grav = all_data[sname]["Gravity"]
    t = grav["seconds_elapsed"] - grav["seconds_elapsed"].iloc[0]
    for axis, color in zip(['x', 'y', 'z'], ['#e74c3c', '#3498db', '#2ecc71']):
        axes[i].plot(t, grav[axis], label=f'g{axis}', alpha=0.5, linewidth=0.3, color=color)
        window = max(1, len(t) // 200)
        ma = grav[axis].rolling(window=window, center=True).mean()
        axes[i].plot(t, ma, color=color, linewidth=1.5)
    axes[i].set_title(meta["label"])
    axes[i].set_ylabel("重力 (m/s²)")
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

    grav_mag = np.sqrt(grav['x']**2 + grav['y']**2 + grav['z']**2)
    print(f"  {meta['short']}: grav magnitude mean={grav_mag.mean():.3f}, std={grav_mag.std():.4f}")

axes[2].set_xlabel("时间 (秒)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig11_gravity.png"), bbox_inches='tight')
plt.close()
print("Saved: fig11_gravity.png")

# ============================================================
# 15. Acc Magnitude KDE Overlay
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))
ax.set_title("加速度幅值分布对比（KDE）", fontsize=14, fontweight='bold')

for sname, meta in SESSIONS.items():
    acc = all_data[sname]["Accelerometer"]
    mag = acc["mag"]
    kde_x = np.linspace(0, mag.quantile(0.99), 300)
    kde = stats.gaussian_kde(mag.dropna())
    ax.plot(kde_x, kde(kde_x), color=meta["color"], linewidth=2, label=meta["short"])
    ax.fill_between(kde_x, kde(kde_x), alpha=0.15, color=meta["color"])

ax.set_xlabel("加速度幅值 (m/s²)")
ax.set_ylabel("概率密度")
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
ax.set_title("角速度幅值分布对比（KDE）", fontsize=14, fontweight='bold')

for sname, meta in SESSIONS.items():
    gyro = all_data[sname]["Gyroscope"]
    mag = gyro["mag"]
    kde_x = np.linspace(0, mag.quantile(0.99), 300)
    kde = stats.gaussian_kde(mag.dropna())
    ax.plot(kde_x, kde(kde_x), color=meta["color"], linewidth=2, label=meta["short"])
    ax.fill_between(kde_x, kde(kde_x), alpha=0.15, color=meta["color"])

ax.set_xlabel("角速度幅值 (rad/s)")
ax.set_ylabel("概率密度")
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig13_gyro_kde_overlay.png"), bbox_inches='tight')
plt.close()
print("Saved: fig13_gyro_kde_overlay.png")

print("\n\nAll figures saved to:", OUT)

# ============================================================
# 17. PDR Analysis - Step Detection (Walking session only)
# ============================================================
print("\n" + "="*80)
print("7. PDR 步行检测分析 (Pedestrian Dead Reckoning - Step Detection)")
print("="*80)

# Session 3 is the walking session - primary target for PDR
walk_data = all_data["session3"]
acc_walk = walk_data["Accelerometer"].copy()
gyro_walk = walk_data["Gyroscope"].copy()
ori_walk = walk_data["Orientation"].copy()

# Compute total acceleration magnitude for step detection
total_walk = walk_data["TotalAcceleration"].copy()
t_walk = acc_walk["seconds_elapsed"] - acc_walk["seconds_elapsed"].iloc[0]
dt_walk = np.median(np.diff(acc_walk["seconds_elapsed"].values))
fs_walk = 1.0 / dt_walk

# --- Step Detection using peak detection on linear acceleration magnitude ---
from scipy.signal import find_peaks

# Low-pass filter the acceleration magnitude to isolate walking frequency
# Butterworth low-pass at 3 Hz (walking is typically 1-2 Hz)
b, a = signal.butter(4, 3.0 / (fs_walk / 2), btype='low')
acc_mag_filtered = signal.filtfilt(b, a, acc_walk["mag"].values)

# Detect peaks (steps)
min_distance = int(fs_walk * 0.4)  # Minimum ~0.4s between steps (max ~2.5 Hz)
threshold = np.mean(acc_mag_filtered) + 0.3 * np.std(acc_mag_filtered)
peaks, properties = find_peaks(acc_mag_filtered, height=threshold, distance=min_distance)

num_steps = len(peaks)
duration_walk = t_walk.iloc[-1]
step_frequency = num_steps / duration_walk
step_period = duration_walk / num_steps if num_steps > 0 else 0

print(f"\n--- Session 3 (手持走路) 步行检测 ---")
print(f"  信号采样率: {fs_walk:.1f} Hz")
print(f"  记录时长: {duration_walk:.1f} s")
print(f"  检测到的步数: {num_steps}")
print(f"  步频: {step_frequency:.2f} Hz ({step_frequency*60:.1f} 步/分钟)")
print(f"  平均步周期: {step_period:.3f} s")
print(f"  峰值检测阈值: {threshold:.3f} m/s²")

# Estimate step length using empirical formula: step_length ≈ K * sqrt(acc_peak_val)
# K is typically 0.3-0.5, we use 0.4 as a reasonable estimate
K = 0.4
peak_heights = properties["peak_heights"]
step_lengths = K * np.sqrt(np.maximum(peak_heights, 0))
mean_step_length = np.mean(step_lengths)
estimated_distance = mean_step_length * num_steps
estimated_speed = estimated_distance / duration_walk

print(f"  平均步长估计: {mean_step_length:.3f} m")
print(f"  估计总行走距离: {estimated_distance:.1f} m")
print(f"  估计行走速度: {estimated_speed:.2f} m/s")

# Step length K-value sensitivity analysis
print(f"\n  --- 步长K值敏感性分析 ---")
K_values = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
print(f"  {'K':>6s}  {'步长(m)':>8s}  {'总距离(m)':>10s}  {'速度(m/s)':>10s}")
for K_test in K_values:
    sl = K_test * np.sqrt(np.maximum(peak_heights, 0))
    dist = np.mean(sl) * num_steps
    spd = dist / duration_walk
    print(f"  {K_test:>6.2f}  {np.mean(sl):>8.3f}  {dist:>10.1f}  {spd:>10.2f}")

# Also analyze Session 1 for comparison (walking while biking - pocket)
acc_s1 = all_data["session1"]["Accelerometer"].copy()
t_s1 = acc_s1["seconds_elapsed"] - acc_s1["seconds_elapsed"].iloc[0]
dt_s1 = np.median(np.diff(acc_s1["seconds_elapsed"].values))
fs_s1 = 1.0 / dt_s1
acc_mag_filtered_s1 = signal.filtfilt(signal.butter(4, 3.0 / (fs_s1 / 2), btype='low')[0],
                                        signal.butter(4, 3.0 / (fs_s1 / 2), btype='low')[1],
                                        acc_s1["mag"].values)
threshold_s1 = np.mean(acc_mag_filtered_s1) + 0.3 * np.std(acc_mag_filtered_s1)
peaks_s1, props_s1 = find_peaks(acc_mag_filtered_s1, height=threshold_s1,
                                 distance=int(fs_s1 * 0.4))
dur_s1 = t_s1.iloc[-1]

print(f"\n--- Session 1 (兜里骑车) 周期性运动检测 ---")
print(f"  检测到的周期峰值: {len(peaks_s1)}")
print(f"  峰值频率: {len(peaks_s1)/dur_s1:.2f} Hz ({len(peaks_s1)/dur_s1*60:.1f} 次/分钟)")

# --- FIGURE: Step Detection ---
fig, axes = plt.subplots(2, 1, figsize=(16, 10))
fig.suptitle("PDR 步行检测分析", fontsize=16, fontweight='bold', y=0.98)

# Walking step detection
axes[0].plot(t_walk, acc_mag_filtered, color='#2ecc71', linewidth=0.8, label='滤波后加速度幅值', alpha=0.8)
axes[0].plot(t_walk.iloc[peaks], acc_mag_filtered[peaks], 'rv', markersize=4, label=f'检测到的步数 (n={num_steps})')
axes[0].axhline(y=threshold, color='orange', linestyle='--', alpha=0.5, label=f'阈值={threshold:.2f}')
axes[0].set_title(f"Session 3: 手持走路 — 步数={num_steps}, 步频={step_frequency:.2f} Hz")
axes[0].set_ylabel("滤波后加速度幅值 (m/s²)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Session 1 periodic detection
axes[1].plot(t_s1, acc_mag_filtered_s1, color='#e74c3c', linewidth=0.8, label='滤波后加速度幅值', alpha=0.8)
axes[1].plot(t_s1.iloc[peaks_s1], acc_mag_filtered_s1[peaks_s1], 'rv', markersize=3, label=f'周期峰值 (n={len(peaks_s1)})')
axes[1].axhline(y=threshold_s1, color='orange', linestyle='--', alpha=0.5)
axes[1].set_title(f"Session 1: 兜里骑车 — 周期峰值={len(peaks_s1)}, 频率={len(peaks_s1)/dur_s1:.2f} Hz")
axes[1].set_ylabel("滤波后加速度幅值 (m/s²)")
axes[1].set_xlabel("时间 (秒)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig14_step_detection.png"), bbox_inches='tight')
plt.close()
print("\nSaved: fig14_step_detection.png")

# ============================================================
# 18. Heading Change Analysis (for PDR)
# ============================================================
print("\n" + "="*80)
print("8. 航向变化分析 (Heading Change Analysis for PDR)")
print("="*80)

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle("航向角 (Yaw) 及其变化 — 室内定位 PDR 航向分析", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    ori = all_data[sname]["Orientation"].copy()
    t = ori["seconds_elapsed"] - ori["seconds_elapsed"].iloc[0]

    # Unwrap yaw to handle -pi/pi discontinuity
    yaw_unwrapped = np.unwrap(ori["yaw"].values)

    # Compute heading rate (rad/s)
    dt_ori = np.median(np.diff(ori["seconds_elapsed"].values))
    heading_rate = np.diff(yaw_unwrapped) / dt_ori
    heading_rate = np.concatenate([[0], heading_rate])

    # Smooth heading rate
    window = max(1, len(t) // 200)
    heading_rate_smooth = pd.Series(heading_rate).rolling(window=window, center=True).mean()

    axes[i].plot(t, np.degrees(yaw_unwrapped), color=meta["color"], linewidth=0.5, alpha=0.6, label='航向角原始值')
    yaw_smooth = pd.Series(yaw_unwrapped).rolling(window=window, center=True).mean()
    axes[i].plot(t, np.degrees(yaw_smooth), color='black', linewidth=1.5, label='平滑航向')

    # Mark heading changes > 30 degrees
    yaw_changes = np.abs(np.diff(yaw_smooth.dropna().values))
    total_heading_change = np.sum(np.abs(np.diff(yaw_unwrapped)))
    total_heading_change_deg = np.degrees(total_heading_change)

    axes[i].set_title(f"{meta['label']} — 总航向变化: {total_heading_change_deg:.0f}°")
    axes[i].set_ylabel("航向角 (度)")
    axes[i].legend(loc='upper right')
    axes[i].grid(True, alpha=0.3)

    print(f"  {meta['short']}:")
    print(f"    总航向变化量: {total_heading_change_deg:.1f}°")
    print(f"    航向变化速率均值: {np.degrees(np.mean(np.abs(heading_rate))):.2f} °/s")
    print(f"    航向变化速率标准差: {np.degrees(np.std(heading_rate)):.2f} °/s")
    print(f"    峰值航向变化率: {np.degrees(np.max(np.abs(heading_rate))):.1f} °/s")

axes[2].set_xlabel("时间 (秒)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig15_heading_analysis.png"), bbox_inches='tight')
plt.close()
print("Saved: fig15_heading_analysis.png")

# ============================================================
# 19. IMU Integration Drift Analysis
# ============================================================
print("\n" + "="*80)
print("9. IMU 积分漂移分析 (IMU Integration Drift for Positioning)")
print("="*80)

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle("加速度单次积分速度漂移分析", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    acc = all_data[sname]["Accelerometer"]
    t = acc["seconds_elapsed"] - acc["seconds_elapsed"].iloc[0]
    dt = np.median(np.diff(acc["seconds_elapsed"].values))

    # Integrate each axis of linear acceleration to get velocity
    vx = np.cumsum(acc["x"].values * dt)
    vy = np.cumsum(acc["y"].values * dt)
    vz = np.cumsum(acc["z"].values * dt)

    axes[i].plot(t, vx, color='#e74c3c', linewidth=0.5, alpha=0.7, label='Vx (东西)')
    axes[i].plot(t, vy, color='#3498db', linewidth=0.5, alpha=0.7, label='Vy (南北)')
    axes[i].plot(t, vz, color='#2ecc71', linewidth=0.5, alpha=0.7, label='Vz (竖直)')
    axes[i].axhline(y=0, color='gray', linestyle='--', alpha=0.3)

    v_mag_drift = np.sqrt(vx**2 + vy**2 + vz**2)
    print(f"  {meta['short']}:")
    print(f"    单次积分后速度漂移 (末态): vx={vx[-1]:.2f}, vy={vy[-1]:.2f}, vz={vz[-1]:.2f} m/s")
    print(f"    速度漂移幅值 (末态): {v_mag_drift[-1]:.2f} m/s")
    print(f"    速度漂移率: {v_mag_drift[-1]/t.iloc[-1]:.4f} m/s²")

    axes[i].set_title(f"{meta['label']} — 速度漂移 {v_mag_drift[-1]:.1f} m/s")
    axes[i].set_ylabel("积分速度 (m/s)")
    axes[i].legend(loc='upper right')
    axes[i].grid(True, alpha=0.3)

axes[2].set_xlabel("时间 (秒)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig16_velocity_drift.png"), bbox_inches='tight')
plt.close()
print("Saved: fig16_velocity_drift.png")

# ============================================================
# 20. Sensor Noise Analysis (Allan Variance approximation)
# ============================================================
print("\n" + "="*80)
print("10. 传感器噪声分析 (Sensor Noise Analysis for Positioning)")
print("="*80)

# Static period analysis: use first 2 seconds of each session (relatively stable)
for sname, meta in SESSIONS.items():
    acc = all_data[sname]["Accelerometer"]
    gyro = all_data[sname]["Gyroscope"]
    t_acc = acc["seconds_elapsed"] - acc["seconds_elapsed"].iloc[0]
    t_gyro = gyro["seconds_elapsed"] - gyro["seconds_elapsed"].iloc[0]

    acc_static = acc.loc[t_acc <= 5.0]
    gyro_static = gyro.loc[t_gyro <= 5.0]

    if len(acc_static) > 100:
        acc_noise = acc_static[["x", "y", "z"]].std()
        gyro_noise = gyro_static[["x", "y", "z"]].std()

        # Compute noise spectral density (simplified)
        dt = np.median(np.diff(acc["seconds_elapsed"].values))
        fs = 1.0 / dt

        # Noise floor from FFT
        N = len(acc_static)
        for axis in ['x', 'y', 'z']:
            fft_vals = np.abs(np.fft.rfft(acc_static[axis].values - acc_static[axis].values.mean()))
            noise_floor = np.median(fft_vals[len(fft_vals)//4:]) / N
            print(f"  {meta['short']} Acc {axis} noise: std={acc_noise[axis]:.6f} m/s², FFT noise floor={noise_floor:.6f}")

        print(f"  {meta['short']} Gyro noise: std_x={gyro_noise['x']:.6f}, std_y={gyro_noise['y']:.6f}, std_z={gyro_noise['z']:.6f} rad/s")
    print()

# ============================================================
# 21. Walking-specific FFT with step frequency band highlight
# ============================================================
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle("Session 3 (手持走路) 步行频域分析 — 步频谐波结构", fontsize=16, fontweight='bold')

acc_s3 = all_data["session3"]["Accelerometer"]
gyro_s3 = all_data["session3"]["Gyroscope"]
dt_s3 = np.median(np.diff(acc_s3["seconds_elapsed"].values))
fs_s3 = 1.0 / dt_s3

# Accelerometer FFT — use filtered signal for cleaner spectrum
b_walk, a_walk = signal.butter(4, 5.0 / (fs_s3 / 2), btype='low')
mag_s3_filtered = signal.filtfilt(b_walk, a_walk, acc_s3["mag"].values)
N = len(mag_s3_filtered)
freqs = np.fft.rfftfreq(N, d=dt_s3)
fft_vals = np.abs(np.fft.rfft(mag_s3_filtered - mag_s3_filtered.mean())) / N * 2
power = fft_vals ** 2

# Use Power Spectral Density (PSD) for clearer peak identification
axes[0].plot(freqs[1:], power[1:], color='#2ecc71', linewidth=0.8)
axes[0].axvspan(0.5, 3.0, alpha=0.12, color='orange', label='步行频段 (0.5~3 Hz)')
axes[0].axvline(x=0.65, color='blue', linestyle='--', alpha=0.7, linewidth=1, label='手臂摆动基频 ≈0.65 Hz')
axes[0].axvline(x=1.30, color='red', linestyle='--', alpha=0.7, linewidth=1, label='步频 ≈1.30 Hz')

# Find and annotate peaks in 0.3~5 Hz range
walk_band_mask = (freqs >= 0.3) & (freqs <= 5.0)
walk_band_power = power[walk_band_mask]
walk_band_freqs = freqs[walk_band_mask]
peak_indices = find_peaks(walk_band_power, height=np.max(walk_band_power)*0.05, distance=10)[0]
peak_indices_sorted = peak_indices[np.argsort(walk_band_power[peak_indices])[::-1]]
for pi in peak_indices_sorted[:6]:
    f_hz = walk_band_freqs[pi]
    p_val = walk_band_power[pi]
    harmonic_label = ""
    if abs(f_hz - 0.65) < 0.15:
        harmonic_label = " (手臂摆动基频 f₁)"
    elif abs(f_hz - 1.30) < 0.15:
        harmonic_label = " (步频 2f₁)"
    elif abs(f_hz - 1.95) < 0.15:
        harmonic_label = " (3f₁)"
    print(f"  Acc PSD peak: {f_hz:.3f} Hz, power: {p_val:.6f}{harmonic_label}")
    axes[0].annotate(f'{f_hz:.2f} Hz{harmonic_label}',
                     xy=(f_hz, p_val),
                     xytext=(f_hz + 0.25, p_val * 1.15),
                     arrowprops=dict(arrowstyle='->', color='darkred', lw=1.2),
                     fontsize=8, color='darkred', fontweight='bold')

axes[0].set_title("加速度功率谱 (滤波后信号)")
axes[0].set_xlabel("频率 (Hz)")
axes[0].set_ylabel("功率")
axes[0].set_xlim(0, 8)
axes[0].legend(fontsize=8, loc='upper right')
axes[0].grid(True, alpha=0.3)

# Gyroscope FFT — same approach
mag_gyro_s3 = gyro_s3["mag"].values
N_g = len(mag_gyro_s3)
freqs_g = np.fft.rfftfreq(N_g, d=dt_s3)
fft_gyro = np.abs(np.fft.rfft(mag_gyro_s3 - mag_gyro_s3.mean())) / N_g * 2
power_gyro = fft_gyro ** 2

axes[1].plot(freqs_g[1:], power_gyro[1:], color='#2ecc71', linewidth=0.8)
axes[1].axvspan(0.5, 3.0, alpha=0.12, color='orange', label='步行频段 (0.5~3 Hz)')
axes[1].axvline(x=0.65, color='blue', linestyle='--', alpha=0.7, linewidth=1, label='手臂摆动基频 ≈0.65 Hz')
axes[1].axvline(x=1.30, color='red', linestyle='--', alpha=0.7, linewidth=1, label='步频 ≈1.30 Hz')

# Annotate gyro peaks
walk_band_mask_g = (freqs_g >= 0.3) & (freqs_g <= 5.0)
walk_band_power_g = power_gyro[walk_band_mask_g]
walk_band_freqs_g = freqs_g[walk_band_mask_g]
peak_indices_g = find_peaks(walk_band_power_g, height=np.max(walk_band_power_g)*0.05, distance=10)[0]
peak_indices_g_sorted = peak_indices_g[np.argsort(walk_band_power_g[peak_indices_g])[::-1]]
for pi in peak_indices_g_sorted[:6]:
    f_hz = walk_band_freqs_g[pi]
    p_val = walk_band_power_g[pi]
    print(f"  Gyro PSD peak: {f_hz:.3f} Hz, power: {p_val:.6f}")
    axes[1].annotate(f'{f_hz:.2f} Hz',
                     xy=(f_hz, p_val),
                     xytext=(f_hz + 0.25, p_val * 1.15),
                     arrowprops=dict(arrowstyle='->', color='darkred', lw=1.2),
                     fontsize=8, color='darkred', fontweight='bold')

axes[1].set_title("陀螺仪功率谱")
axes[1].set_xlabel("频率 (Hz)")
axes[1].set_ylabel("功率")
axes[1].set_xlim(0, 8)
axes[1].legend(fontsize=8, loc='upper right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig17_walking_fft.png"), bbox_inches='tight')
plt.close()
print("Saved: fig17_walking_fft.png")

# ============================================================
# 22. Device Orientation Stability (Critical for PDR heading accuracy)
# ============================================================
print("\n" + "="*80)
print("11. 设备姿态稳定性对PDR航向精度的影响 (Orientation Stability for PDR)")
print("="*80)

fig, axes = plt.subplots(3, 1, figsize=(16, 10))
fig.suptitle("Roll/Pitch 稳定性 — 对 PDR 航向精度的影响", fontsize=16, fontweight='bold', y=0.98)

for i, (sname, meta) in enumerate(SESSIONS.items()):
    ori = all_data[sname]["Orientation"]
    t = ori["seconds_elapsed"] - ori["seconds_elapsed"].iloc[0]
    window = max(1, len(t) // 200)

    roll = ori["roll"].values
    pitch = ori["pitch"].values

    # Windowed standard deviation of roll and pitch
    roll_series = pd.Series(roll)
    pitch_series = pd.Series(pitch)
    roll_std = roll_series.rolling(window=window, center=True).std()
    pitch_std = pitch_series.rolling(window=window, center=True).std()

    axes[i].plot(t, np.degrees(roll_std), color=meta["color"], linewidth=1, label='Roll σ')
    axes[i].plot(t, np.degrees(pitch_std), color='gray', linewidth=1, alpha=0.7, label='Pitch σ')
    axes[i].set_title(f"{meta['label']} — Roll σ 均值={np.degrees(roll_std.mean()):.2f}°, Pitch σ 均值={np.degrees(pitch_std.mean()):.2f}°")
    axes[i].set_ylabel("标准差 (度)")
    axes[i].legend(loc='upper right')
    axes[i].grid(True, alpha=0.3)

    print(f"  {meta['short']}:")
    print(f"    Roll 窗口标准差均值: {np.degrees(roll_std.mean()):.2f}°")
    print(f"    Pitch 窗口标准差均值: {np.degrees(pitch_std.mean()):.2f}°")
    print(f"    → 航向估计不确定性来源: Roll波动对Yaw的影响程度取决于手机放置方式")

axes[2].set_xlabel("时间 (秒)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig18_orientation_stability.png"), bbox_inches='tight')
plt.close()
print("Saved: fig18_orientation_stability.png")

# ============================================================
# 23. Positioning Feature Summary for Indoor Localization
# ============================================================
print("\n" + "="*80)
print("12. 室内定位特征汇总 (Indoor Positioning Feature Summary)")
print("="*80)

pdr_summary = []
for sname, meta in SESSIONS.items():
    acc = all_data[sname]["Accelerometer"]
    gyro = all_data[sname]["Gyroscope"]
    ori = all_data[sname]["Orientation"]

    dt = np.median(np.diff(acc["seconds_elapsed"].values))
    fs = 1.0 / dt
    dur = acc["seconds_elapsed"].max() - acc["seconds_elapsed"].min()

    # Heading statistics
    yaw_unwrapped = np.unwrap(ori["yaw"].values)
    total_heading_change = np.degrees(np.sum(np.abs(np.diff(yaw_unwrapped))))

    # Step detection
    b_lp, a_lp = signal.butter(4, 3.0 / (fs / 2), btype='low')
    acc_filt = signal.filtfilt(b_lp, a_lp, acc["mag"].values)
    thresh = np.mean(acc_filt) + 0.3 * np.std(acc_filt)
    peaks_s, _ = find_peaks(acc_filt, height=thresh, distance=int(fs * 0.4))

    # Drift
    vx = np.cumsum(acc["x"].values * dt)
    vy = np.cumsum(acc["y"].values * dt)
    vz = np.cumsum(acc["z"].values * dt)
    v_drift = np.sqrt(vx[-1]**2 + vy[-1]**2 + vz[-1]**2)

    pdr_summary.append({
        "场景": meta["short"],
        "采样率(Hz)": f"{fs:.1f}",
        "检测周期数": len(peaks_s),
        "周期频率(Hz)": f"{len(peaks_s)/dur:.2f}",
        "总航向变化(°)": f"{total_heading_change:.1f}",
        "航向变化率(°/s)": f"{total_heading_change/dur:.1f}",
        "速度漂移(m/s)": f"{v_drift:.2f}",
        "漂移率(m/s²)": f"{v_drift/dur:.4f}",
        "Roll σ(°)": f"{np.degrees(ori['roll'].std()):.2f}",
        "Pitch σ(°)": f"{np.degrees(ori['pitch'].std()):.2f}",
    })

pdr_df = pd.DataFrame(pdr_summary)
print(pdr_df.to_string(index=False))

print("\n\nAll figures saved to:", OUT)
print("Analysis complete!")
