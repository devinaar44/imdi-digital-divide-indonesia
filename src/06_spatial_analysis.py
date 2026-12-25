"""
06_spatial_analysis.py
Analisis autokorelasi spasial dan pemetaan kesenjangan digital.

Menjawab keterbatasan naskah mengenai ketergantungan spasial dengan menguji
apakah skor IMDI dan sisaan model mengelompok secara geografis.

Metode:
  - Batas administrasi GADM level 2 dipadankan ke dataset analitik lewat nama.
  - Bobot spasial k-tetangga terdekat (k = 6) berbasis sentroid, distandardisasi baris.
  - Moran's I global dengan inferensi permutasi (999 acakan).
  - Moran's I lokal (LISA) untuk mengidentifikasi klaster tinggi-tinggi dan rendah-rendah.

Output:
  output/tables/table7_spatial_autocorrelation.csv
  output/tables/table7b_lisa_clusters.csv
  output/figures/fig10_choropleth.png
  output/figures/fig11_spatial_clusters.png
"""

import json
import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Polygon as MplPolygon
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
K_NEIGHBOURS = 6
N_PERM = 999
rng = np.random.default_rng(SEED)

BASE_DIR = os.environ.get("JNEST_ANALYSIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "Dataset", "Dataset_Analisis_KabKota.csv")
GEO_PATH = os.path.join(BASE_DIR, "Dataset", "GeoJSON", "gadm41_IDN_2.json")
FIG_DIR = os.path.join(BASE_DIR, "output", "figures")
TAB_DIR = os.path.join(BASE_DIR, "output", "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 12,
    "figure.dpi": 300, "savefig.dpi": 300,
})

ALIAS = {
    "KOTAMAKASAR": "KOTAMAKASSAR", "KOTAPADANGSIDEMPUAN": "KOTAPADANGSIDIMPUAN",
    "PAHUWATO": "POHUWATO", "KEPSIAUTAGULANDANGBIARO": "SIAUTAGULANDANGBIARO",
    "MALUKUTENGGARABARAT": "KEPTANIMBAR", "MAMUJUUTARA": "PASANGKAYU",
    "TOBASAMOSIR": "TOBA",
    # nama pada GADM 4.1 yang berbeda dari nomenklatur terkini
    "PAKPAKBARAT": "PAKPAKBHARAT", "TANJUNGJABUNGB": "TANJUNGJABUNGBARAT",
    "TANJUNGJABUNGT": "TANJUNGJABUNGTIMUR", "PONTIANAK": "MEMPAWAH",
}


def norm(s):
    s = str(s).upper().strip().replace("KEPULAUAN", "KEP").replace("KABUPATEN", "")
    s = re.sub(r"[^A-Z]", "", s)
    return ALIAS.get(s, s)


print("=" * 70)
print("06 - ANALISIS AUTOKORELASI SPASIAL DAN PEMETAAN")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
df["key"] = df.kabupaten_kota.map(norm)

# ── 1. Muat geometri ─────────────────────────────────────────────────────────
print("\n[1] Memuat batas administrasi GADM level 2 …")
with open(GEO_PATH, encoding="utf-8") as f:
    features = json.load(f)["features"]


def rings(geometry):
    """Mengembalikan daftar cincin luar sebagai array Nx2 (bujur, lintang)."""
    t, c = geometry["type"], geometry["coordinates"]
    if t == "Polygon":
        return [np.asarray(c[0], float)]
    if t == "MultiPolygon":
        return [np.asarray(poly[0], float) for poly in c]
    return []


def ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def centroid(rs):
    """Sentroid cincin terluas; mewakili pusat daratan utama sebuah wilayah."""
    big = max(rs, key=ring_area)
    x, y = big[:, 0], big[:, 1]
    a = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if abs(a) < 1e-12:
        return big.mean(axis=0)
    cx = np.sum((x + np.roll(x, -1)) * (x * np.roll(y, -1) - np.roll(x, -1) * y)) / (6 * a)
    cy = np.sum((y + np.roll(y, -1)) * (x * np.roll(y, -1) - np.roll(x, -1) * y)) / (6 * a)
    return np.array([cx, cy])


geo = {}
bentrok = []
kunci_dataset = set(df.key)
for feat in features:
    p = feat["properties"]
    if str(p.get("TYPE_2")) == "WaterBody":
        continue
    base = norm(p["NAME_2"])
    is_city = "Kota" in str(p.get("TYPE_2")) or "City" in str(p.get("ENGTYPE_2"))
    # GADM tidak konsisten menyertakan awalan "Kota" pada NAME_2, sehingga kedua
    # bentuk kunci dicoba dan yang cocok dengan dataset yang dipakai.
    kandidat = (["KOTA" + base, base] if is_city else [base, "KOTA" + base])
    key = next((c for c in kandidat if c in kunci_dataset), kandidat[0])
    rs = rings(feat["geometry"])
    if not rs:
        continue
    if key in geo:
        bentrok.append((key, p["NAME_2"], p["NAME_1"]))
        continue
    geo[key] = rs

if bentrok:
    print(f"  Peringatan: {len(bentrok)} geometri berbagi kunci yang sama, "
          f"yang pertama dipakai")

df["has_geom"] = df.key.isin(geo)
g = df[df.has_geom].reset_index(drop=True).copy()
hilang = sorted(df.loc[~df.has_geom, "kabupaten_kota"])
print(f"  Terpadankan: {len(g)} dari {len(df)} kabupaten/kota")
print(f"  Tanpa geometri ({len(hilang)}): sebagian besar daerah otonom baru "
      f"yang belum tercakup GADM 4.1")
for nm in hilang:
    print(f"    - {nm}")

coords = np.array([centroid(geo[k]) for k in g.key])
g["lon"], g["lat"] = coords[:, 0], coords[:, 1]

# ── 2. Bobot spasial k-tetangga terdekat ─────────────────────────────────────
print(f"\n[2] Membangun bobot spasial k-tetangga terdekat (k = {K_NEIGHBOURS}) …")
lat0 = np.radians(g.lat.mean())
xy = np.column_stack([g.lon * np.cos(lat0), g.lat]) * 111.32   # perkiraan kilometer

d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)
np.fill_diagonal(d2, np.inf)
nn = np.argsort(d2, axis=1)[:, :K_NEIGHBOURS]

n = len(g)
W = np.zeros((n, n))
rowsidx = np.repeat(np.arange(n), K_NEIGHBOURS)
W[rowsidx, nn.ravel()] = 1.0
W /= W.sum(axis=1, keepdims=True)
print(f"  Matriks bobot {n} x {n}, rata-rata jarak tetangga "
      f"{np.sqrt(d2[rowsidx, nn.ravel()]).mean():.1f} km")


# ── 3. Moran's I ─────────────────────────────────────────────────────────────
def morans_i(y, w):
    z = np.asarray(y, float) - np.mean(y)
    return (len(z) / w.sum()) * (z @ (w @ z)) / (z @ z)


def morans_test(y, w, n_perm=N_PERM):
    obs = morans_i(y, w)
    y = np.asarray(y, float)
    perm = np.array([morans_i(rng.permutation(y), w) for _ in range(n_perm)])
    p = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (n_perm + 1)
    expected = -1 / (len(y) - 1)
    z = (obs - perm.mean()) / perm.std(ddof=1)
    return obs, expected, z, p


print(f"\n[3] Menghitung Moran's I global ({N_PERM} permutasi) …")

# Residual Ridge out-of-fold dengan provinsi ditahan utuh pada outer dan inner CV.
FEATURES = ["pilar_infrastruktur_2024", "pilar_keterampilan_2024",
            "pilar_pemberdayaan_2024", "pilar_pekerjaan_2024",
            "umur_harapan_hidup_2024", "rata_rata_lama_sekolah_2025",
            "persentase_penduduk_miskin_2025", "pengeluaran_riil_per_kapita_2025",
            "is_kota", "is_jawa_bali", "status_3t"]
for p_ in ("infrastruktur", "keterampilan", "pemberdayaan", "pekerjaan"):
    g[f"delta_pilar_{p_}"] = g[f"pilar_{p_}_2024"] - g[f"pilar_{p_}_2023"]
    FEATURES.append(f"delta_pilar_{p_}")

X_spatial = g[FEATURES]
y_spatial = g.imdi_2025.to_numpy()
province_groups = g.provinsi.to_numpy()
outer_spatial = GroupKFold(n_splits=5)
oof = np.full(len(g), np.nan)
for train_idx, test_idx in outer_spatial.split(
        X_spatial, y_spatial, province_groups):
    train_groups = province_groups[train_idx]
    inner_spatial = GroupKFold(n_splits=min(3, len(np.unique(train_groups))))
    ridge_search = GridSearchCV(
        Pipeline([("sc", StandardScaler()), ("m", Ridge())]),
        {"m__alpha": np.logspace(-3, 3, 25)},
        cv=inner_spatial, scoring="neg_root_mean_squared_error", n_jobs=1)
    ridge_search.fit(X_spatial.iloc[train_idx], y_spatial[train_idx],
                     groups=train_groups)
    oof[test_idx] = ridge_search.predict(X_spatial.iloc[test_idx])
assert np.isfinite(oof).all()
g["residual"] = y_spatial - oof

targets = [(f"IMDI {y}", f"imdi_{y}") for y in (2022, 2023, 2024, 2025)]
targets += [("Pilar Infrastruktur 2025", "pilar_infrastruktur_2025"),
            ("Pilar Keterampilan 2025", "pilar_keterampilan_2025"),
            ("Pilar Pemberdayaan 2025", "pilar_pemberdayaan_2025"),
            ("Pilar Pekerjaan 2025", "pilar_pekerjaan_2025"),
            ("Sisaan Ridge (nested CV antarprovinsi)", "residual")]

rows = []
for label, col in targets:
    obs, exp, z, p = morans_test(g[col].values, W)
    rows.append({"Variabel": label, "Moran_I": obs, "E_I": exp,
                 "z_score": z, "p_value": p,
                 "Interpretasi": ("mengelompok kuat" if obs > 0.3 else
                                  "mengelompok sedang" if obs > 0.15 else
                                  "mengelompok lemah" if obs > 0.05 else "acak")})
    print(f"  {label:26s} I = {obs:+.4f}  z = {z:6.2f}  p = {p:.4f}")

df_moran = pd.DataFrame(rows).round(4)
df_moran.to_csv(os.path.join(TAB_DIR, "table7_spatial_autocorrelation.csv"),
                index=False, encoding="utf-8-sig")


# ── 4. Moran's I lokal (LISA) ────────────────────────────────────────────────
def local_moran(y, w, n_perm=N_PERM):
    z = np.asarray(y, float) - np.mean(y)
    m2 = (z @ z) / len(z)
    ii = z * (w @ z) / m2
    perm = np.empty((n_perm, len(z)))
    for b in range(n_perm):
        zp = rng.permutation(z)
        perm[b] = z * (w @ zp) / m2
    p = (np.sum(np.abs(perm) >= np.abs(ii), axis=0) + 1) / (n_perm + 1)
    return ii, p, z, (w @ z)


print("\n[4] Menghitung LISA untuk IMDI 2025 …")
ii, p_loc, z_val, wz = local_moran(g.imdi_2025.values, W)
sig = p_loc < 0.05
label = np.where(~sig, "Tidak signifikan",
                 np.where((z_val > 0) & (wz > 0), "Tinggi-Tinggi",
                          np.where((z_val < 0) & (wz < 0), "Rendah-Rendah",
                                   np.where((z_val > 0) & (wz < 0), "Tinggi-Rendah",
                                            "Rendah-Tinggi"))))
g["lisa"] = label
g["lisa_p"] = p_loc

ringkas = (g.groupby("lisa")
           .agg(Jumlah=("lisa", "size"), Rata_IMDI=("imdi_2025", "mean"))
           .round(2).reset_index().sort_values("Jumlah", ascending=False))
print(ringkas.to_string(index=False))

g[["kode_bps", "provinsi", "kabupaten_kota", "imdi_2025", "lisa", "lisa_p",
   "residual", "lon", "lat"]].round(4).to_csv(
    os.path.join(TAB_DIR, "table7b_lisa_clusters.csv"), index=False, encoding="utf-8-sig")

for kategori in ("Tinggi-Tinggi", "Rendah-Rendah"):
    sub = g[g.lisa == kategori].nlargest(5, "imdi_2025") if kategori == "Tinggi-Tinggi" \
        else g[g.lisa == kategori].nsmallest(5, "imdi_2025")
    print(f"\n  Contoh klaster {kategori}:")
    for _, r in sub.iterrows():
        print(f"    {r.kabupaten_kota:28s} {r.provinsi:22s} {r.imdi_2025:.2f}")


# ── 5. Pemetaan ──────────────────────────────────────────────────────────────
def draw_map(ax, values=None, cmap=None, norm_obj=None, colors=None,
             edge="0.4", lw=0.12):
    patches, vals = [], []
    for i, key in enumerate(g.key):
        for r in geo[key]:
            patches.append(MplPolygon(r, closed=True))
            vals.append(values[i] if values is not None else 0)
    coll = PatchCollection(patches, edgecolor=edge, linewidths=lw)
    if colors is not None:
        expand = []
        for i, key in enumerate(g.key):
            expand.extend([colors[i]] * len(geo[key]))
        coll.set_facecolor(expand)
    else:
        coll.set_cmap(cmap)
        coll.set_norm(norm_obj)
        coll.set_array(np.array(vals))
    ax.add_collection(coll)
    ax.set_xlim(94.5, 141.5)
    ax.set_ylim(-11.5, 6.5)
    ax.set_aspect(1 / np.cos(np.radians(2)))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.75")
    return coll


print("\n[5] Membuat peta …")

fig, axes = plt.subplots(2, 1, figsize=(15, 10))
for ax, col, title, cmap in [
    (axes[0], "imdi_2025", "IMDI score, 2025", "RdYlBu"),
    (axes[1], "pilar_infrastruktur_2025", "Infrastructure pillar score, 2025", "YlGnBu"),
]:
    v = g[col].values
    coll = draw_map(ax, values=v, cmap=cmap,
                    norm_obj=Normalize(np.percentile(v, 2), np.percentile(v, 98)))
    ax.set_title(title, fontweight="bold", loc="left")
    cb = fig.colorbar(coll, ax=ax, fraction=0.018, pad=0.01)
    cb.set_label("IMDI points" if col == "imdi_2025" else "Pillar score", fontsize=8)
    cb.ax.tick_params(labelsize=8)
fig.suptitle("Spatial distribution of digital attainment across Indonesian districts/cities, 2025",
             fontsize=13, fontweight="bold")
axes[1].text(0.005, -0.06,
             f"Boundary source: GADM 4.1. {len(hilang)} districts without a boundary match "
             f"are not mapped.",
             transform=axes[1].transAxes, fontsize=7.5, style="italic", color="0.4")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig10_choropleth.png"), bbox_inches="tight")
plt.close(fig)

LISA_COLOR = {"Tinggi-Tinggi": "#b2182b", "Rendah-Rendah": "#2166ac",
              "Tinggi-Rendah": "#ef8a62", "Rendah-Tinggi": "#67a9cf",
              "Tidak signifikan": "#f0f0f0"}
LISA_LABEL_EN = {"Tinggi-Tinggi": "High–High", "Rendah-Rendah": "Low–Low",
                 "Tinggi-Rendah": "High–Low", "Rendah-Tinggi": "Low–High",
                 "Tidak signifikan": "Not significant"}

fig, axes = plt.subplots(2, 1, figsize=(15, 10))

ax = axes[0]
draw_map(ax, colors=[LISA_COLOR[x] for x in g.lisa])
ax.set_title(f"Local Moran's I clusters, IMDI 2025 (k = {K_NEIGHBOURS}, p < 0.05)",
             fontweight="bold", loc="left")
counts = g.lisa.value_counts()
ax.legend(handles=[Patch(facecolor=LISA_COLOR[k], edgecolor="0.4",
                 label=f"{LISA_LABEL_EN[k]} ({counts.get(k, 0)})")
                   for k in LISA_COLOR if counts.get(k, 0) > 0],
          loc="lower left", fontsize=8, frameon=False, ncol=2)

ax = axes[1]
res = g.residual.values
lim = np.percentile(np.abs(res), 97)
coll = draw_map(ax, values=res, cmap="PuOr", norm_obj=Normalize(-lim, lim))
ax.set_title("Nested province-blocked Ridge residuals (observed − out-of-fold predicted)",
             fontweight="bold", loc="left")
cb = fig.colorbar(coll, ax=ax, fraction=0.018, pad=0.01)
cb.ax.tick_params(labelsize=8)
cb.set_label("Residual (IMDI points)", fontsize=8)
mo = df_moran[df_moran.Variabel == "Sisaan Ridge (nested CV antarprovinsi)"].iloc[0]
ax.text(0.005, -0.06,
    f"Residual Moran's I = {mo.Moran_I:+.3f} (p = {mo.p_value:.3f}). "
    f"Purple: underprediction; orange: overprediction. "
    f"{len(hilang)} districts without GADM 4.1 matches are not mapped.",
        transform=ax.transAxes, fontsize=7.5, style="italic", color="0.4")

fig.suptitle("Spatial clusters and model residuals", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig11_spatial_clusters.png"), bbox_inches="tight")
plt.close(fig)
print(f"  Peta tersimpan di {FIG_DIR}")

print("\n" + "=" * 70)
print("RINGKASAN ANALISIS SPASIAL")
print("=" * 70)
m25 = df_moran[df_moran.Variabel == "IMDI 2025"].iloc[0]
print(f"  Wilayah dianalisis     : {len(g)} dari {len(df)}")
print(f"  Moran's I IMDI 2025    : {m25.Moran_I:+.4f} (p = {m25.p_value:.4f}) "
      f"\u2192 {m25.Interpretasi}")
print(f"  Moran's I sisaan Ridge nested antarprovinsi : {mo.Moran_I:+.4f} "
    f"(p = {mo.p_value:.4f}) "
      f"\u2192 {mo.Interpretasi}")
print(f"  Klaster Tinggi-Tinggi  : {counts.get('Tinggi-Tinggi', 0)} daerah")
print(f"  Klaster Rendah-Rendah  : {counts.get('Rendah-Rendah', 0)} daerah")
print("\nSelesai.")
