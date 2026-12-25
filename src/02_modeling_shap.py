"""
02_modeling_shap.py
Prediksi IMDI 2025 kabupaten/kota dengan explainable machine learning.

Desain temporal: seluruh prediktor berada pada t-1 (pilar IMDI 2024, umur
harapan hidup 2024) atau t (indikator sosial-ekonomi struktural 2025), sehingga
tidak ada prediktor yang mendahului target dari tahun setelahnya.

IPM sengaja dikeluarkan dari himpunan fitur karena secara definisi merupakan
komposit dari umur harapan hidup, lama sekolah, dan pengeluaran riil yang sudah
masuk model; memasukkannya menimbulkan multikolinearitas dan membuat atribusi
SHAP terbagi antarvariabel yang saling menyusun.

Dua spesifikasi diuji:
  Model A  fitur lengkap (lag digital + sosial-ekonomi + geografi)
  Model B  fitur struktural saja (tanpa lag digital), untuk mengisolasi peran
           determinan sosial-ekonomi

Output:
  output/tables/table2_vif.csv
  output/tables/table3_model_performance.csv
  output/tables/table3b_spatial_cv.csv
  output/tables/table4_shap_importance.csv
  output/tables/table5_shap_by_group.csv
  output/tables/table6_policy_simulation.csv
  output/figures/fig5_model_comparison.png
  output/figures/fig6_shap_summary.png
  output/figures/fig7_shap_dependence.png
  output/figures/fig8_shap_group.png
  output/figures/fig9_policy_simulation.png
"""

import os
import textwrap
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from matplotlib.patches import Patch
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
except ModuleNotFoundError:
    def variance_inflation_factor(exog, exog_idx):
        """Statsmodels-compatible VIF fallback using ordinary least squares."""
        values = np.asarray(exog, dtype=float)
        target = values[:, exog_idx]
        predictors = np.delete(values, exog_idx, axis=1)
        coefficients, *_ = np.linalg.lstsq(predictors, target, rcond=None)
        residual = target - predictors @ coefficients
        ss_res = float(residual @ residual)
        centred = target - target.mean()
        ss_tot = float(centred @ centred)
        if ss_tot == 0:
            return np.inf
        r_squared = 1.0 - ss_res / ss_tot
        return np.inf if r_squared >= 1.0 else 1.0 / (1.0 - r_squared)
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

# Interpreter Python Store pada Windows tidak menyediakan _posixsubprocess yang
# dibutuhkan backend loky joblib, sehingga seluruh proses dijalankan serial.
N_JOBS = 1
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_SEARCH_ITER = 3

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

TARGET = "imdi_2025"
LAG_FEATURES = ["pilar_infrastruktur_2024", "pilar_keterampilan_2024",
                "pilar_pemberdayaan_2024", "pilar_pekerjaan_2024"]
MOMENTUM_FEATURES = ["delta_pilar_infrastruktur", "delta_pilar_keterampilan",
                     "delta_pilar_pemberdayaan", "delta_pilar_pekerjaan"]
SOSEK_FEATURES = ["umur_harapan_hidup_2024", "rata_rata_lama_sekolah_2025",
                  "persentase_penduduk_miskin_2025", "pengeluaran_riil_per_kapita_2025"]
GEO_FEATURES = ["is_kota", "is_jawa_bali", "status_3t"]

FEATURES_A = LAG_FEATURES + MOMENTUM_FEATURES + SOSEK_FEATURES + GEO_FEATURES
FEATURES_B = SOSEK_FEATURES + GEO_FEATURES

LABEL = {
    "pilar_infrastruktur_2024": "Pilar Infrastruktur 2024",
    "pilar_keterampilan_2024": "Pilar Keterampilan 2024",
    "pilar_pemberdayaan_2024": "Pilar Pemberdayaan 2024",
    "pilar_pekerjaan_2024": "Pilar Pekerjaan 2024",
    "delta_pilar_infrastruktur": "Momentum Infrastruktur 2023-24",
    "delta_pilar_keterampilan": "Momentum Keterampilan 2023-24",
    "delta_pilar_pemberdayaan": "Momentum Pemberdayaan 2023-24",
    "delta_pilar_pekerjaan": "Momentum Pekerjaan 2023-24",
    "umur_harapan_hidup_2024": "Umur harapan hidup 2024",
    "rata_rata_lama_sekolah_2025": "Rata-rata lama sekolah 2025",
    "persentase_penduduk_miskin_2025": "Penduduk miskin (%) 2025",
    "pengeluaran_riil_per_kapita_2025": "Pengeluaran riil per kapita 2025",
    "is_kota": "Status kota",
    "is_jawa_bali": "Wilayah Jawa-Bali",
    "status_3t": "Daerah 3T",
    "ipm_2024": "IPM 2024",
}

LABEL_EN = {
    "pilar_infrastruktur_2024": "Infrastructure pillar, 2024",
    "pilar_keterampilan_2024": "Skills pillar, 2024",
    "pilar_pemberdayaan_2024": "Empowerment pillar, 2024",
    "pilar_pekerjaan_2024": "Employment pillar, 2024",
    "delta_pilar_infrastruktur": "Infrastructure momentum, 2023–24",
    "delta_pilar_keterampilan": "Skills momentum, 2023–24",
    "delta_pilar_pemberdayaan": "Empowerment momentum, 2023–24",
    "delta_pilar_pekerjaan": "Employment momentum, 2023–24",
    "umur_harapan_hidup_2024": "Life expectancy, 2024",
    "rata_rata_lama_sekolah_2025": "Mean years of schooling, 2025",
    "persentase_penduduk_miskin_2025": "Poverty rate (%), 2025",
    "pengeluaran_riil_per_kapita_2025": "Real expenditure per capita, 2025",
    "is_kota": "Municipality status",
    "is_jawa_bali": "Java–Bali region",
    "status_3t": "Underdeveloped-region status (3T)",
}

print("=" * 70)
print("02 - PREDIKSI DAN EXPLAINABLE MACHINE LEARNING")
print("=" * 70)
df = pd.read_csv(DATA_PATH)
for p in ("infrastruktur", "keterampilan", "pemberdayaan", "pekerjaan"):
    df[f"delta_pilar_{p}"] = df[f"pilar_{p}_2024"] - df[f"pilar_{p}_2023"]
y = df[TARGET].values
groups = df["provinsi"].values
print(f"Dataset: {len(df)} kabupaten/kota | target: {TARGET} "
      f"(mean {y.mean():.2f}, sd {y.std(ddof=1):.2f})")
print(f"Fitur: Model A = {len(FEATURES_A)}, Model B = {len(FEATURES_B)}")


# ── 1. Diagnosis multikolinearitas ───────────────────────────────────────────
def vif_table(frame, cols, tag):
    X = frame[cols].assign(const=1.0)
    rows = [{"Spesifikasi": tag, "Variabel": LABEL.get(c, c),
             "VIF": variance_inflation_factor(X.values, i)}
            for i, c in enumerate(cols)]
    return pd.DataFrame(rows)


print("\n[1] Diagnosis multikolinearitas …")
vif = pd.concat([
    vif_table(df, FEATURES_A + ["ipm_2024"], "Dengan IPM (ditolak)"),
    vif_table(df, FEATURES_A, "Model A (IPM dikeluarkan)"),
    vif_table(df, FEATURES_B, "Model B"),
], ignore_index=True).round(3)
print(vif.to_string(index=False))
vif.to_csv(os.path.join(TAB_DIR, "table2_vif.csv"), index=False, encoding="utf-8-sig")


# ── 2. Kandidat model ────────────────────────────────────────────────────────
def build_models():
    return {
        "OLS": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
        "Ridge": Pipeline([("sc", StandardScaler()), ("m", Ridge())]),
        "Random Forest": RandomForestRegressor(random_state=SEED, n_jobs=N_JOBS),
        "Extra Trees": ExtraTreesRegressor(random_state=SEED, n_jobs=N_JOBS),
        "XGBoost": xgb.XGBRegressor(random_state=SEED, n_jobs=N_JOBS, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(random_state=SEED, n_jobs=N_JOBS, verbose=-1),
    }


SEARCH_SPACE = {
    "Ridge": {"m__alpha": np.logspace(-3, 3, 25)},
    "Random Forest": {"n_estimators": [100, 200, 300], "max_depth": [None, 6, 10, 16],
                      "min_samples_leaf": [1, 2, 4, 8], "max_features": [0.4, 0.6, 0.8, 1.0]},
    "Extra Trees": {"n_estimators": [100, 200, 300], "max_depth": [None, 8, 14],
                    "min_samples_leaf": [1, 2, 4], "max_features": [0.5, 0.7, 1.0]},
    "XGBoost": {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 6],
                "learning_rate": [0.01, 0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0], "reg_lambda": [0.5, 1.0, 3.0, 10.0],
                "min_child_weight": [1, 3, 5]},
    "LightGBM": {"n_estimators": [100, 200, 300], "num_leaves": [7, 15, 31],
                 "learning_rate": [0.01, 0.03, 0.05, 0.1], "min_child_samples": [5, 10, 20],
                 "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.7, 0.85, 1.0],
                 "reg_lambda": [0.0, 1.0, 5.0]},
}

cv_random = KFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED)
cv_spatial = GroupKFold(n_splits=N_OUTER_FOLDS)


def nested_evaluate(name, base, X, tag, outer_cv, grouped=False):
    """Evaluate each candidate with tuning confined to each outer training fold."""
    predictions = np.full(len(X), np.nan)
    fold_ids = np.full(len(X), -1, dtype=int)
    fold_models = []
    outer_groups = groups if grouped else None

    for fold, (train_idx, test_idx) in enumerate(
            outer_cv.split(X, y, outer_groups), start=1):
        model = base
        if name in SEARCH_SPACE:
            if grouped:
                inner_cv = GroupKFold(n_splits=min(
                    N_INNER_FOLDS, len(np.unique(groups[train_idx]))))
                search_groups = groups[train_idx]
            else:
                inner_cv = KFold(n_splits=N_INNER_FOLDS, shuffle=True,
                                 random_state=SEED + fold)
                search_groups = None
            search = RandomizedSearchCV(
                base, SEARCH_SPACE[name], n_iter=N_SEARCH_ITER, cv=inner_cv,
                scoring="neg_root_mean_squared_error", random_state=SEED + fold,
                n_jobs=N_JOBS)
            if grouped:
                search.fit(X.iloc[train_idx], y[train_idx], groups=search_groups)
            else:
                search.fit(X.iloc[train_idx], y[train_idx])
            model = search.best_estimator_
        else:
            model.fit(X.iloc[train_idx], y[train_idx])

        predictions[test_idx] = model.predict(X.iloc[test_idx])
        fold_ids[test_idx] = fold
        fold_models.append((test_idx, model))

    assert np.isfinite(predictions).all()
    label = "Provinsi nested 5-fold" if grouped else "Acak nested 5-fold"
    metrics = {
        "Spesifikasi": tag,
        "Validasi": label,
        "Model": name,
        "R2": r2_score(y, predictions),
        "RMSE": np.sqrt(mean_squared_error(y, predictions)),
        "MAE": mean_absolute_error(y, predictions),
    }
    return metrics, predictions, fold_ids, fold_models


print("\n[2] Nested cross-validation (5 outer folds; 3 inner folds; 3 tuning candidates) …")
results, spatial, preds, fold_models, fold_ids = [], [], {}, {}, {}
for tag, feats in [("Model A", FEATURES_A), ("Model B", FEATURES_B)]:
    X = df[feats]
    for name, base in build_models().items():
        for scheme, outer_cv, grouped, destination in [
                ("random", cv_random, False, results),
                ("spatial", cv_spatial, True, spatial)]:
            metrics, pred, folds, models = nested_evaluate(
                name, base, X, tag, outer_cv, grouped=grouped)
            destination.append(metrics)
            preds[(tag, name, scheme)] = pred
            fold_ids[(tag, name, scheme)] = folds
            fold_models[(tag, name, scheme)] = models
            print(f"  {tag} | {name:14s} | {scheme:7s} "
                  f"R2={metrics['R2']:.4f}  RMSE={metrics['RMSE']:.3f} "
                  f"MAE={metrics['MAE']:.3f}")

df_perf = pd.DataFrame(results).round(4)
df_perf.to_csv(os.path.join(TAB_DIR, "table3_model_performance.csv"),
               index=False, encoding="utf-8-sig")
df_spatial = pd.DataFrame(spatial).round(4)
df_spatial.to_csv(os.path.join(TAB_DIR, "table3b_spatial_cv.csv"),
                  index=False, encoding="utf-8-sig")

# ── 3. Model terbaik ─────────────────────────────────────────────────────────
perf_A = df_perf[df_perf.Spesifikasi == "Model A"].sort_values("RMSE")
best_row = perf_A.iloc[0]
BEST = best_row.Model

TREE_MODELS = ("Random Forest", "Extra Trees", "XGBoost", "LightGBM")
tree_row = perf_A[perf_A.Model.isin(TREE_MODELS)].iloc[0]
BEST_TREE = tree_row.Model

print(f"\n[4] Model prediktif terbaik (nested CV): {BEST} "
      f"(R2={best_row.R2:.4f}, RMSE={best_row.RMSE:.3f})")
print(f"    Model pohon terbaik (nested CV)    : {BEST_TREE} "
      f"(R2={tree_row.R2:.4f}, RMSE={tree_row.RMSE:.3f})")
print(f"    Selisih RMSE                       : {tree_row.RMSE - best_row.RMSE:.3f} poin "
      f"({(tree_row.RMSE / best_row.RMSE - 1) * 100:.1f}%)")

X_A = df[FEATURES_A]


def fit_full_model(tag, name):
    """Refit a selected model on all observations for descriptive interpretation."""
    features = FEATURES_A if tag == "Model A" else FEATURES_B
    base = build_models()[name]
    if name in SEARCH_SPACE:
        search = RandomizedSearchCV(
            base, SEARCH_SPACE[name], n_iter=N_SEARCH_ITER,
            cv=KFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED),
            scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=N_JOBS)
        search.fit(df[features], y)
        return search.best_estimator_
    return base.fit(df[features], y)


linear_model = fit_full_model("Model A", "Ridge")
shap_model = fit_full_model("Model A", BEST_TREE)

# Koefisien Ridge terstandardisasi sebagai pembanding linier untuk atribusi SHAP.
coef = pd.DataFrame({
    "Variabel": [LABEL.get(c, c) for c in FEATURES_A],
    "Koef_terstandardisasi": linear_model.named_steps["m"].coef_,
    "Korelasi_bivariat": [np.corrcoef(X_A[c], y)[0, 1] for c in FEATURES_A],
})
coef["Tanda_berbalik"] = np.sign(coef.Koef_terstandardisasi) != np.sign(coef.Korelasi_bivariat)
coef = coef.reindex(coef.Koef_terstandardisasi.abs().sort_values(ascending=False).index).round(4)
coef.to_csv(os.path.join(TAB_DIR, "table4b_ridge_coefficients.csv"),
            index=False, encoding="utf-8-sig")
print("\n    Koefisien Ridge terstandardisasi:")
print(coef.to_string(index=False))

# ── 4. SHAP ──────────────────────────────────────────────────────────────────
# Interpretasi memakai model pohon terbaik: akurasinya setara model linier namun
# SHAP-nya menangkap hubungan nonlinier dan interaksi antarwilayah.
print(f"\n[5] Menghitung nilai SHAP untuk {BEST_TREE} …")
explainer = shap.TreeExplainer(shap_model)
sv = explainer.shap_values(X_A)
X_disp = X_A

mean_abs = np.abs(sv).mean(axis=0)
shap_imp = (pd.DataFrame({"Variabel": [LABEL.get(c, c) for c in FEATURES_A],
                          "Mean_abs_SHAP": mean_abs,
                          "Kontribusi_pct": mean_abs / mean_abs.sum() * 100,
                          "Korelasi_dgn_target": [np.corrcoef(X_A[c], y)[0, 1] for c in FEATURES_A],
                          "Arah_rata_rata": [np.corrcoef(X_A[c], sv[:, i])[0, 1]
                                             for i, c in enumerate(FEATURES_A)]})
             .sort_values("Mean_abs_SHAP", ascending=False).round(4))
print(shap_imp.to_string(index=False))
shap_imp.to_csv(os.path.join(TAB_DIR, "table4_shap_importance.csv"),
                index=False, encoding="utf-8-sig")

print("\n[6] SHAP per kelompok wilayah …")
grp_rows = []
for gcol, la, lb in [("is_kota", "Kota", "Kabupaten"),
                     ("is_jawa_bali", "Jawa-Bali", "Luar Jawa-Bali"),
                     ("status_3t", "Daerah 3T", "Non-3T")]:
    for val, lab in [(1, la), (0, lb)]:
        m = df[gcol].values == val
        for i, c in enumerate(FEATURES_A):
            grp_rows.append({"Partisi": f"{la} vs {lb}", "Kelompok": lab, "n": int(m.sum()),
                             "Variabel": LABEL.get(c, c),
                             "Mean_SHAP": sv[m, i].mean(),
                             "Mean_abs_SHAP": np.abs(sv[m, i]).mean()})
df_shap_grp = pd.DataFrame(grp_rows).round(4)
df_shap_grp.to_csv(os.path.join(TAB_DIR, "table5_shap_by_group.csv"),
                   index=False, encoding="utf-8-sig")
piv = df_shap_grp[df_shap_grp.Partisi == "Daerah 3T vs Non-3T"].pivot(
    index="Variabel", columns="Kelompok", values="Mean_SHAP")
print(piv.round(3).to_string())

# ── 5. Simulasi sensitivitas ─────────────────────────────────────────────────
print("\n[7] Simulasi sensitivitas berbasis prediksi out-of-fold antarprovinsi …")
med = {c: df[c].median() for c in LAG_FEATURES}
p90 = {c: df[c].quantile(0.90) for c in LAG_FEATURES}
lag_3t = df.status_3t == 1
# Fix the estimator for scenario analysis rather than selecting it from the
# same outer-fold scores used to report performance.
SIMULATION_MODEL = "Random Forest"
simulation_key = ("Model A", SIMULATION_MODEL, "spatial")
base_pred = preds[simulation_key]
simulation_models = fold_models[simulation_key]

sims = [("Baseline (tanpa intervensi)", {})]
for c in LAG_FEATURES:
    sims.append((f"Naikkan {LABEL[c]} daerah tertinggal ke median nasional", {c: med[c]}))
sims.append(("Naikkan seluruh pilar ke median nasional", med))
sims.append(("Naikkan Infrastruktur + Pemberdayaan ke persentil 90",
             {"pilar_infrastruktur_2024": p90["pilar_infrastruktur_2024"],
              "pilar_pemberdayaan_2024": p90["pilar_pemberdayaan_2024"]}))


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return (n + 1 - 2 * np.sum(np.cumsum(x)) / np.sum(x)) / n


sim_rows = []
for label, changes in sims:
    Xs = X_A.copy()
    for c, v in changes.items():
        Xs.loc[lag_3t, c] = np.maximum(Xs.loc[lag_3t, c], v)
        pillar = c.removeprefix("pilar_").removesuffix("_2024")
        momentum_col = f"delta_pilar_{pillar}"
        previous_col = f"pilar_{pillar}_2023"
        Xs.loc[lag_3t, momentum_col] = (
            Xs.loc[lag_3t, c] - df.loc[lag_3t, previous_col])
    p = np.full(len(Xs), np.nan)
    for test_idx, model in simulation_models:
        p[test_idx] = model.predict(Xs.iloc[test_idx])
    assert np.isfinite(p).all()
    sim_rows.append({
        "Skenario": label,
        "Model": SIMULATION_MODEL,
        "Validasi": "Nested province-blocked out-of-fold",
        "IMDI_rata2_nasional": p.mean(),
        "IMDI_rata2_3T": p[lag_3t.values].mean(),
        "Kenaikan_3T": p[lag_3t.values].mean() - base_pred[lag_3t.values].mean(),
        "Gap_3T_vs_Non3T_pct": (p[~lag_3t.values].mean() - p[lag_3t.values].mean())
                               / p[lag_3t.values].mean() * 100,
        "Gini_prediksi": gini(p),
    })
df_sim = pd.DataFrame(sim_rows).round(4)
print(df_sim.to_string(index=False))
df_sim.to_csv(os.path.join(TAB_DIR, "table6_policy_simulation.csv"),
              index=False, encoding="utf-8-sig")

# ── 6. Visualisasi ───────────────────────────────────────────────────────────
print("\n[8] Membuat gambar …")

# Figure 5 — nested-CV performance and outer-fold prediction fit
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
ax = axes[0]
order = df_perf[df_perf.Spesifikasi == "Model A"].sort_values("R2")
ypos = np.arange(len(order))
ax.barh(ypos - 0.2, order.R2, 0.38, color="#1a6faf", label="Random nested CV")
sp = df_spatial[df_spatial.Spesifikasi == "Model A"].set_index("Model").loc[order.Model]
ax.barh(ypos + 0.2, sp.R2, 0.38, color="#e67e22", label="Province-blocked nested CV")
ax.set_yticks(ypos)
ax.set_yticklabels(order.Model, fontsize=9)
ax.set_xlabel("Nested-CV $R^2$")
ax.set_title("Model A: full feature set", fontweight="bold")
ax.grid(axis="x", ls="--", alpha=0.35)

ax = axes[1]
order_b = df_perf[df_perf.Spesifikasi == "Model B"].sort_values("R2")
ypos = np.arange(len(order_b))
ax.barh(ypos - 0.2, order_b.R2, 0.38, color="#1a6faf", label="Random nested CV")
sp_b = df_spatial[df_spatial.Spesifikasi == "Model B"].set_index("Model").loc[order_b.Model]
ax.barh(ypos + 0.2, sp_b.R2, 0.38, color="#e67e22", label="Province-blocked nested CV")
ax.set_yticks(ypos)
ax.set_yticklabels(order_b.Model, fontsize=9)
ax.set_xlabel("Nested-CV $R^2$")
ax.set_title("Model B: structural features only", fontweight="bold")
ax.grid(axis="x", ls="--", alpha=0.35)

ax = axes[2]
pb = preds[("Model A", BEST, "random")]
colors = np.where(df.status_3t == 1, "#c0392b", "#1a6faf")
ax.scatter(y, pb, s=12, c=colors, alpha=0.6, edgecolors="none")
lim = [min(y.min(), pb.min()) - 1, max(y.max(), pb.max()) + 1]
ax.plot(lim, lim, "k--", lw=1)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("Observed IMDI, 2025")
ax.set_ylabel("Outer-fold predicted IMDI, 2025")
ax.set_title(f"{BEST}: $R^2$ = {best_row.R2:.3f}", fontweight="bold")
ax.scatter([], [], c="#c0392b", s=14, label="3T areas")
ax.scatter([], [], c="#1a6faf", s=14, label="Non-3T areas")
ax.legend(frameon=False, fontsize=8.2, loc="upper left")
ax.grid(ls="--", alpha=0.35)
handles = [Patch(facecolor="#1a6faf", label="Random nested CV"),
           Patch(facecolor="#e67e22", label="Province-blocked nested CV")]
fig.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower center",
           bbox_to_anchor=(0.34, 0.005), ncol=2)
fig.tight_layout(rect=[0, 0.12, 1, 0.98])
fig.savefig(os.path.join(FIG_DIR, "fig5_model_comparison.png"), bbox_inches="tight")
plt.close(fig)

# Figure 6 — global SHAP importance and distribution
X_lab = X_disp.rename(columns=LABEL_EN)
shap_imp_viz = shap_imp.copy()
shap_imp_viz["Variable_EN"] = shap_imp_viz["Variabel"].map(
    {LABEL[key]: value for key, value in LABEL_EN.items()})
fig = plt.figure(figsize=(12, 5.2))
ax1 = fig.add_subplot(1, 2, 1)
o = shap_imp_viz.sort_values("Mean_abs_SHAP")
ax1.barh(np.arange(len(o)), o.Mean_abs_SHAP, color="#1a6faf")
ax1.set_yticks(np.arange(len(o)))
ax1.set_yticklabels(o.Variable_EN, fontsize=8.2)
ax1.set_xlabel("Mean absolute SHAP value (IMDI points)")
ax1.set_title("Global feature importance", fontweight="bold")
ax1.grid(axis="x", ls="--", alpha=0.35)
ax2 = fig.add_subplot(1, 2, 2)
plt.sca(ax2)
shap.summary_plot(sv, X_lab, show=False, plot_size=None,
                  max_display=len(FEATURES_A), color_bar_label="Feature value")
ax2.set_xlabel("SHAP value (contribution to predicted IMDI 2025)")
ax2.set_title("SHAP value distribution by district/city", fontweight="bold")
for t in ax2.get_yticklabels():
    t.set_fontsize(8.5)
fig.suptitle(f"SHAP interpretation — {BEST_TREE}", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig6_shap_summary.png"), bbox_inches="tight")
plt.close(fig)

# Figure 7 — SHAP dependence for the four leading features
top4 = shap_imp.head(4).Variabel.tolist()
inv = {v: k for k, v in LABEL.items()}
fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
for ax, variable in zip(axes, top4):
    c = inv[variable]
    i = FEATURES_A.index(c)
    ax.scatter(X_A[c], sv[:, i], c=df.status_3t.map({1: "#c0392b", 0: "#1a6faf"}),
                    s=11, alpha=0.65, edgecolors="none")
    ax.axhline(0, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel(LABEL_EN[c], fontsize=8.5)
    ax.set_ylabel("SHAP value (IMDI points)" if ax is axes[0] else "")
    ax.grid(ls="--", alpha=0.3)
fig.legend(handles=[Patch(color="#c0392b", label="3T areas"),
                    Patch(color="#1a6faf", label="Non-3T areas")],
           frameon=False, fontsize=8.5, loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, 0.005))
fig.suptitle("SHAP dependence plots for the four leading features",
             fontsize=12, fontweight="bold")
fig.tight_layout(rect=[0, 0.08, 1, 0.93])
fig.savefig(os.path.join(FIG_DIR, "fig7_shap_dependence.png"), bbox_inches="tight")
plt.close(fig)

# Figure 8 — mean SHAP contributions across regional groups
feature_order = ["pilar_infrastruktur_2024", "persentase_penduduk_miskin_2025",
                 "umur_harapan_hidup_2024", "pengeluaran_riil_per_kapita_2025",
                 "pilar_pemberdayaan_2024", "status_3t"]
feature_labels = [LABEL[feature] for feature in feature_order]
group_panels = [
    ("Kota vs Kabupaten", "Cities", "Regencies", "Kota", "Kabupaten"),
    ("Jawa-Bali vs Luar Jawa-Bali", "Java–Bali", "Outside Java–Bali", "Jawa-Bali", "Luar Jawa-Bali"),
    ("Daerah 3T vs Non-3T", "3T areas", "Non-3T areas", "Daerah 3T", "Non-3T"),
]
fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.8), sharey=True, sharex=True)
for ax, (part, label_a, label_b, source_a, source_b) in zip(axes, group_panels):
    sub = df_shap_grp[df_shap_grp.Partisi == part].copy()
    p = sub.pivot(index="Variabel", columns="Kelompok", values="Mean_SHAP").loc[feature_labels]
    ypos = np.arange(len(p))
    ax.barh(ypos - 0.2, p[source_a], 0.38, color="#c0392b", label=label_a)
    ax.barh(ypos + 0.2, p[source_b], 0.38, color="#1a6faf", label=label_b)
    ax.axvline(0, color="0.3", lw=0.9)
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABEL_EN[feature] for feature in feature_order], fontsize=8.2)
    ax.set_title(f"{label_a} vs {label_b}", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Mean SHAP value (IMDI points)")
    ax.grid(axis="x", ls="--", alpha=0.35)
max_abs = max(abs(df_shap_grp[df_shap_grp.Variabel.isin(feature_labels)].Mean_SHAP).max(), 0.5)
x_limit = np.ceil(max_abs * 1.08)
for ax in axes:
    ax.set_xlim(-x_limit, x_limit)
fig.legend(handles=[Patch(color="#c0392b", label="First group in panel title"),
                    Patch(color="#1a6faf", label="Second group in panel title")],
           frameon=False, fontsize=8.5, loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, 0.005))
fig.suptitle("Mean SHAP contributions by regional group (common x-axis)",
             fontsize=12, fontweight="bold")
fig.tight_layout(rect=[0, 0.08, 1, 0.93])
fig.savefig(os.path.join(FIG_DIR, "fig8_shap_group.png"), bbox_inches="tight")
plt.close(fig)

# Figure 9 — model-based scenario sensitivity
scenario_labels_en = [
    "Baseline",
    "Infrastructure: national median",
    "Skills: national median",
    "Empowerment: national median",
    "Employment: national median",
    "All pillars: national median",
    "Infrastructure + Empowerment: 90th percentile",
]
wrapped_labels = [textwrap.fill(label, width=28) for label in scenario_labels_en]
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
s = df_sim
ypos = np.arange(len(s))
ax = axes[0]
bars = ax.barh(ypos, s.Kenaikan_3T, color="#27ae60")
ax.bar_label(bars, fmt="+%.2f", fontsize=8.5, padding=2)
ax.set_yticks(ypos)
ax.set_yticklabels(wrapped_labels, fontsize=8)
ax.set_xlabel("Change in predicted mean IMDI for 3T areas (points)")
ax.set_title("Predicted change by scenario", fontweight="bold")
ax.grid(axis="x", ls="--", alpha=0.35)

ax = axes[1]
ax.plot(df_sim.Gap_3T_vs_Non3T_pct, np.arange(len(df_sim)), "o-", color="#c0392b")
ax.set_yticks(np.arange(len(df_sim)))
ax.set_yticklabels([])
ax.set_xlabel("Predicted non-3T vs 3T gap (%)")
ax.set_title("Predicted group gap by scenario", fontweight="bold")
ax.invert_yaxis()
ax.grid(ls="--", alpha=0.35)
axes[0].invert_yaxis()
fig.suptitle("Model-based scenario sensitivity (panels use different units)",
             fontsize=12, fontweight="bold")
fig.subplots_adjust(left=0.34, right=0.98, bottom=0.12, top=0.88, wspace=0.38)
fig.savefig(os.path.join(FIG_DIR, "fig9_policy_simulation.png"), bbox_inches="tight")
plt.close(fig)

print(f"  Gambar tersimpan di {FIG_DIR}")
print("\n" + "=" * 70)
print("RINGKASAN PEMODELAN")
print("=" * 70)
print(df_perf.pivot(index="Model", columns="Spesifikasi", values="R2").round(4).to_string())
print(f"\nModel prediktif terbaik : {BEST}")
print(f"Model untuk SHAP        : {BEST_TREE}")
print(f"Tiga determinan  : {', '.join(shap_imp.head(3).Variabel)}")
print(f"Kontribusi top-3 : {shap_imp.head(3).Kontribusi_pct.sum():.1f}% dari total |SHAP|")
print("\nSelesai.")
