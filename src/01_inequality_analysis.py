"""
01_inequality_analysis.py
Analisis disparitas dan pemerataan digital kabupaten/kota di Indonesia.

Sumber: Dataset/Dataset_Analisis_KabKota.csv (keluaran 00_build_dataset.py)
Tahun acuan: IMDI 2025; panel 2022-2025 dianalisis berbasis peringkat karena
metodologi penyusunan IMDI berubah antartahun sehingga level skor tidak
sepenuhnya sebanding.

Output:
  output/tables/table1_disparity_metrics.csv
  output/tables/table1b_group_comparison.csv
  output/tables/table1c_pillar_disparity.csv
  output/tables/table1d_theil_decomposition.csv
  output/tables/table1e_rank_mobility.csv
  output/tables/table1e_quintile_transition.csv
  output/figures/fig1_disparity_boxplot.png
  output/figures/fig2_pillar_gap.png
  output/figures/fig3_lorenz_theil.png
  output/figures/fig4_rank_dynamics.png
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("JNEST_ANALYSIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "Dataset", "Dataset_Analisis_KabKota.csv")
FIG_DIR = os.path.join(BASE_DIR, "output", "figures")
TAB_DIR = os.path.join(BASE_DIR, "output", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 12,
    "axes.labelsize": 10, "figure.dpi": 300, "savefig.dpi": 300,
})

YEAR = 2025
YEARS = (2022, 2023, 2024, 2025)
TARGET = f"imdi_{YEAR}"
PILLARS = {
    "Infrastruktur": f"pilar_infrastruktur_{YEAR}",
    "Keterampilan": f"pilar_keterampilan_{YEAR}",
    "Pemberdayaan": f"pilar_pemberdayaan_{YEAR}",
    "Pekerjaan": f"pilar_pekerjaan_{YEAR}",
}

print("=" * 70)
print("01 - ANALISIS DISPARITAS DAN PEMERATAAN DIGITAL")
print("=" * 70)
df = pd.read_csv(DATA_PATH)
print(f"Dataset: {len(df)} kabupaten/kota, {df.shape[1]} variabel\n")


# ── Ukuran ketimpangan ───────────────────────────────────────────────────────
def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return (n + 1 - 2 * np.sum(np.cumsum(x)) / np.sum(x)) / n


def theil_t(x):
    x = np.asarray(x, float)
    x = x[x > 0]
    r = x / x.mean()
    return np.mean(r * np.log(r))


def mean_log_dev(x):
    x = np.asarray(x, float)
    x = x[x > 0]
    return np.log(x.mean()) - np.mean(np.log(x))


def atkinson(x, eps=0.5):
    x = np.asarray(x, float)
    x = x[x > 0]
    return 1 - (np.mean(x ** (1 - eps)) ** (1 / (1 - eps))) / x.mean()


def cliffs_delta(a, b):
    """Besaran efek non-parametrik; |d| 0,147/0,33/0,474 = kecil/sedang/besar."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.sign(a[:, None] - b[None, :]).sum() / (len(a) * len(b))


def theil_decompose(x, groups):
    """Dekomposisi Theil-T menjadi komponen dalam-kelompok dan antar-kelompok."""
    x = np.asarray(x, float)
    groups = np.asarray(groups)
    n = len(x)
    within = between = 0.0
    for g in np.unique(groups):
        xg = x[groups == g]
        s = xg.sum() / x.sum()
        p = len(xg) / n
        within += s * theil_t(xg)
        between += s * np.log(s / p)
    return within, between


# ── 1. Metrik disparitas global ──────────────────────────────────────────────
print("[1] Metrik disparitas global, 2022-2025 …")
rows = []
for y in YEARS:
    v = df[f"imdi_{y}"].values
    rows.append({
        "Tahun": y, "Mean": v.mean(), "Median": np.median(v), "SD": v.std(ddof=1),
        "Min": v.min(), "Max": v.max(), "Rasio_Max_Min": v.max() / v.min(),
        "Rasio_P90_P10": np.percentile(v, 90) / np.percentile(v, 10),
        "CV": v.std(ddof=1) / v.mean(), "Gini": gini(v), "Theil_T": theil_t(v),
        "MLD": mean_log_dev(v), "Atkinson_e05": atkinson(v),
    })
df_global = pd.DataFrame(rows).round(4)
print(df_global.to_string(index=False))
df_global.to_csv(os.path.join(TAB_DIR, "table1_disparity_metrics.csv"),
                 index=False, encoding="utf-8-sig")

# ── 2. Perbandingan antarkelompok ────────────────────────────────────────────
print(f"\n[2] Perbandingan antarkelompok, IMDI {YEAR} …")
GROUPS = [
    ("is_kota", 1, "Kota", 0, "Kabupaten"),
    ("is_jawa_bali", 1, "Jawa-Bali", 0, "Luar Jawa-Bali"),
    ("status_3t", 0, "Non-3T", 1, "Daerah 3T"),
]

grp_rows = []
for col, va, la, vb, lb in GROUPS:
    a = df[df[col] == va][TARGET].values
    b = df[df[col] == vb][TARGET].values
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    grp_rows.append({
        "Perbandingan": f"{la} vs {lb}", "n_A": len(a), "n_B": len(b),
        "Mean_A": a.mean(), "Mean_B": b.mean(), "Selisih": a.mean() - b.mean(),
        "Gap_Persen": (a.mean() - b.mean()) / b.mean() * 100,
        "Mann_Whitney_U": u, "p_value": p, "Cliffs_delta": cliffs_delta(a, b),
    })
df_grp = pd.DataFrame(grp_rows).round(4)
print(df_grp.to_string(index=False))
df_grp.to_csv(os.path.join(TAB_DIR, "table1b_group_comparison.csv"),
              index=False, encoding="utf-8-sig")

# ── 3. Disparitas per pilar ──────────────────────────────────────────────────
print(f"\n[3] Disparitas per pilar IMDI {YEAR} …")
pil_rows = []
for label, col in PILLARS.items():
    v = df[col].values
    r = {"Pilar": label, "Mean": v.mean(), "SD": v.std(ddof=1),
         "CV": v.std(ddof=1) / v.mean(), "Gini": gini(v), "Theil_T": theil_t(v)}
    for gcol, va, la, vb, lb in GROUPS:
        ma, mb = df[df[gcol] == va][col].mean(), df[df[gcol] == vb][col].mean()
        r[f"Mean_{la}"], r[f"Mean_{lb}"] = ma, mb
        r[f"Gap_{la}_vs_{lb}_pct"] = (ma - mb) / mb * 100
    pil_rows.append(r)
df_pillar = pd.DataFrame(pil_rows).round(3)
print(df_pillar[["Pilar", "Mean", "CV", "Gini", "Gap_Kota_vs_Kabupaten_pct",
                 "Gap_Jawa-Bali_vs_Luar Jawa-Bali_pct",
                 "Gap_Non-3T_vs_Daerah 3T_pct"]].to_string(index=False))
df_pillar.to_csv(os.path.join(TAB_DIR, "table1c_pillar_disparity.csv"),
                 index=False, encoding="utf-8-sig")

# ── 4. Dekomposisi Theil ─────────────────────────────────────────────────────
print(f"\n[4] Dekomposisi Theil-T, IMDI {YEAR} …")
dec_rows = []
partitions = [("Kota / Kabupaten", df.is_kota.map({1: "Kota", 0: "Kabupaten"})),
              ("Jawa-Bali / Luar Jawa-Bali",
               df.is_jawa_bali.map({1: "Jawa-Bali", 0: "Luar Jawa-Bali"})),
              ("Non-3T / Daerah 3T", df.status_3t.map({1: "3T", 0: "Non-3T"})),
              ("Antarprovinsi (38)", df.provinsi)]
for name, labels in partitions:
    w, b = theil_decompose(df[TARGET].values, labels.values)
    total = w + b
    dec_rows.append({"Partisi": name, "Theil_Total": total, "Dalam_Kelompok": w,
                     "Antar_Kelompok": b, "Kontribusi_Dalam_pct": w / total * 100,
                     "Kontribusi_Antar_pct": b / total * 100})
df_dec = pd.DataFrame(dec_rows).round(5)
print(df_dec.to_string(index=False))
df_dec.to_csv(os.path.join(TAB_DIR, "table1d_theil_decomposition.csv"),
              index=False, encoding="utf-8-sig")

# ── 5. Dinamika peringkat 2022-2025 ──────────────────────────────────────────
print("\n[5] Dinamika peringkat (robust terhadap perubahan metodologi) …")
rank_rows = []
for i, y1 in enumerate(YEARS[:-1]):
    for y2 in YEARS[i + 1:]:
        rho, p = stats.spearmanr(df[f"imdi_{y1}"], df[f"imdi_{y2}"])
        rank_rows.append({"Pasangan": f"{y1}-{y2}", "Spearman_rho": rho, "p_value": p,
                          "Rata_Perpindahan_Peringkat":
                              (df[f"rank_imdi_{y1}"] - df[f"rank_imdi_{y2}"]).abs().mean()})
df_rank = pd.DataFrame(rank_rows).round(4)
print(df_rank.to_string(index=False))
df_rank.to_csv(os.path.join(TAB_DIR, "table1e_rank_mobility.csv"),
               index=False, encoding="utf-8-sig")

qlab = [f"Q{i}" for i in range(1, 6)]
q22 = pd.qcut(df.imdi_2022, 5, labels=qlab)
q25 = pd.qcut(df.imdi_2025, 5, labels=qlab)
trans = pd.crosstab(q22, q25, normalize="index").round(3)
trans.index.name = "Kuintil 2022"
trans.columns.name = "Kuintil 2025"
print("\nMatriks transisi kuintil 2022 -> 2025 (proporsi baris):")
print(trans.to_string())
print(f"Proporsi bertahan di kuintil semula: {np.diag(trans.values).mean():.3f}")
trans.to_csv(os.path.join(TAB_DIR, "table1e_quintile_transition.csv"), encoding="utf-8-sig")

# ── 6. Visualisasi ───────────────────────────────────────────────────────────
print("\n[6] Membuat gambar …")
d = df.copy()
d["Municipality type"] = np.where(d.is_kota == 1, "Cities", "Regencies")
d["Region"] = np.where(d.is_jawa_bali == 1, "Java–Bali", "Outside Java–Bali")
d["Development status"] = np.where(d.status_3t == 1, "3T areas", "Non-3T areas")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
specs = [("Municipality type", ["Cities", "Regencies"], ["#1a6faf", "#c0392b"]),
         ("Region", ["Java–Bali", "Outside Java–Bali"], ["#27ae60", "#e67e22"]),
         ("Development status", ["Non-3T areas", "3T areas"], ["#8e44ad", "#c0392b"])]
for ax, (col, order, colors) in zip(axes, specs):
    sns.boxplot(data=d, x=col, y=TARGET, order=order, ax=ax, width=0.5,
                palette=dict(zip(order, colors)), showfliers=False)
    sns.stripplot(data=d, x=col, y=TARGET, order=order, ax=ax,
                  color="0.25", alpha=0.25, size=2, jitter=0.2)
    for i, group in enumerate(order):
        median = d.loc[d[col] == group, TARGET].median()
        ax.text(i, median, f"Median = {median:.1f}", ha="center", va="bottom", fontsize=8.5,
                fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.18", fc="0.2", ec="none", alpha=0.78))
    ax.set_xlabel("")
    ax.grid(axis="y", ls="--", alpha=0.35)
axes[0].set_ylabel(f"IMDI score, {YEAR}")
fig.suptitle(f"Distribution of Indonesia Digital Society Index scores by region group, {YEAR}",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_disparity_boxplot.png"), bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
x = np.arange(len(PILLARS))
pillar_labels_en = ["Infrastructure", "Skills", "Empowerment", "Employment"]
plot_groups = [("is_kota", 1, "Cities", 0, "Regencies"),
               ("is_jawa_bali", 1, "Java–Bali", 0, "Outside Java–Bali"),
               ("status_3t", 0, "Non-3T areas", 1, "3T areas")]
for ax, (col, va, la, vb, lb) in zip(axes, plot_groups):
    for j, (label, val, color) in enumerate([(la, va, "#1a6faf"), (lb, vb, "#c0392b")]):
        means = [df[df[col] == val][pillar].mean() for pillar in PILLARS.values()]
        bars = ax.bar(x + (j - 0.5) * 0.36, means, 0.36, label=label, color=color, alpha=0.88)
        ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(pillar_labels_en, rotation=14, ha="right")
    ax.set_ylim(0, 80)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)
axes[0].set_ylabel(f"Mean pillar score, {YEAR}")
fig.suptitle(f"Mean IMDI pillar scores by regional group, {YEAR}",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_pillar_gap.png"), bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axes[0]
for y, color in zip(YEARS, ["#bdc3c7", "#7f8c8d", "#e67e22", "#1a6faf"]):
    values = np.sort(df[f"imdi_{y}"].values)
    cumulative = np.insert(np.cumsum(values) / values.sum(), 0, 0)
    ax.plot(np.linspace(0, 1, len(cumulative)), cumulative, color=color, lw=1.9,
            label=f"{y} (Gini = {gini(values):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect equality")
ax.set_xlabel("Cumulative share of districts/cities")
ax.set_ylabel("Cumulative share of IMDI score")
ax.set_title("IMDI Lorenz curves, 2022–2025", fontweight="bold")
ax.legend(frameon=False, fontsize=8.2, loc="upper left")
ax.grid(ls="--", alpha=0.35)

ax = axes[1]
dec_labels_en = {
    "Antarprovinsi (38)": "Across provinces (38)",
    "Non-3T / Daerah 3T": "Non-3T / 3T areas",
    "Jawa-Bali / Luar Jawa-Bali": "Java–Bali / outside Java–Bali",
    "Kota / Kabupaten": "Cities / regencies",
}
dec_order = df_dec.copy()
dec_order["Partition_EN"] = dec_order.Partisi.map(dec_labels_en)
ypos = np.arange(len(dec_order))
bars_within = ax.barh(ypos, dec_order["Kontribusi_Dalam_pct"], color="#1a6faf",
                      label="Within group")
bars_between = ax.barh(ypos, dec_order["Kontribusi_Antar_pct"],
                       left=dec_order["Kontribusi_Dalam_pct"],
                       color="#e67e22", label="Between groups")
for i, (within, between) in enumerate(zip(dec_order["Kontribusi_Dalam_pct"],
                                           dec_order["Kontribusi_Antar_pct"])):
    ax.text(within / 2, i, f"{within:.1f}%", ha="center", va="center", fontsize=8.2, color="white")
    ax.text(within + between / 2, i, f"{between:.1f}%", ha="center", va="center", fontsize=8.2, color="white")
ax.set_yticks(ypos)
ax.set_yticklabels(dec_order.Partition_EN, fontsize=8.5)
ax.set_xlabel("Share of total Theil-T (%)")
ax.set_title(f"IMDI inequality decomposition, {YEAR}", fontweight="bold")
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="lower right",
           bbox_to_anchor=(0.99, 0.005), ncol=2)
fig.tight_layout(rect=[0, 0.09, 1, 1])
fig.savefig(os.path.join(FIG_DIR, "fig3_lorenz_theil.png"), bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
sns.heatmap(trans, annot=True, fmt=".2f", cmap="Blues", ax=axes[0], linewidths=0.5,
            cbar_kws={"label": "Row proportion"}, annot_kws={"size": 8.5})
axes[0].set_title("IMDI quintile transitions, 2022 to 2025", fontweight="bold")
axes[0].set_xlabel("2025 quintile")
axes[0].set_ylabel("2022 quintile")

ax = axes[1]
ax.plot(df_global.Tahun, df_global.Gini, "o-", color="#1a6faf", label="Gini")
ax.plot(df_global.Tahun, df_global.CV, "s-", color="#e67e22", label="CV")
ax.plot(df_global.Tahun, df_global.Theil_T * 5, "^-", color="#27ae60", label="Theil-T (×5)")
ax.set_xticks(list(YEARS))
ax.set_xlabel("Year")
ax.set_ylabel("Inequality index value")
ax.set_title("National digital inequality indices", fontweight="bold")
ax.legend(frameon=False, fontsize=8.5)
ax.grid(ls="--", alpha=0.35)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig4_rank_dynamics.png"), bbox_inches="tight")
plt.close(fig)
print(f"  Gambar tersimpan di {FIG_DIR}")

# ── 7. Ringkasan ─────────────────────────────────────────────────────────────
g = df_global[df_global.Tahun == YEAR].iloc[0]
print("\n" + "=" * 70)
print(f"RINGKASAN (IMDI {YEAR}, n = {len(df)})")
print("=" * 70)
print(f"  Rata-rata / SD      : {g.Mean:.2f} / {g.SD:.2f}")
print(f"  Rentang             : {g.Min:.2f} - {g.Max:.2f} (rasio {g.Rasio_Max_Min:.2f}x)")
print(f"  Gini / CV / Theil-T : {g.Gini:.4f} / {g.CV:.4f} / {g.Theil_T:.4f}")
for _, r in df_grp.iterrows():
    print(f"  {r.Perbandingan:30s}: gap {r.Gap_Persen:6.2f}%  "
          f"(delta Cliff = {r.Cliffs_delta:+.3f}, p = {r.p_value:.2e})")
print("\nSelesai. Tabel di output/tables, gambar di output/figures.")
