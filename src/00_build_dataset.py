"""
00_build_dataset.py
Membangun dataset analitik kabupaten/kota yang terkoreksi dari sumber mentah.

Memperbaiki empat cacat pada Dataset_Master_KabKota_Indonesia.csv:
  (1) Kunci join rusak. File IMDI Komdigi memakai kode kabupaten/kota yang tidak
      membedakan kabupaten dan kota (Kota Bogor dan Kabupaten Bogor sama-sama
      berkode 32-01), sehingga kode_wilayah pada master hanya 489 unik untuk 514
      baris dan 50 baris berpotensi menerima nilai BPS milik daerah lain.
      Solusi: join berbasis nama wilayah yang dinormalisasi + kode BPS resmi.
  (2) Kolom salah label. "harapan_lama_sekolah" pada file BPS berisi nilai
      55,7-78,3 yang merupakan Umur Harapan Hidup, bukan HLS (3-17 tahun).
      Solusi: kolom dinamai umur_harapan_hidup.
  (3) Tahun referensi tidak konsisten (IPM/UHH 2024; RLS, kemiskinan,
      pengeluaran 2025; target IMDI 2024). Solusi: target dipindah ke IMDI 2025
      sehingga seluruh prediktor berada pada t atau t-1.
  (4) Kode provinsi pada file IMDI 2025 tidak mengikuti standar BPS
      (11 = LAMPUNG, 82 = DKI JAKARTA). Solusi: penggabungan panel memakai nama.

Output:
  - Dataset/Dataset_Analisis_KabKota.csv
  - output/tables/table0_data_dictionary.csv
  - output/tables/table0_data_quality_log.csv
"""

import os
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("JNEST_ANALYSIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "Dataset")
TAB_DIR = os.path.join(BASE_DIR, "output", "tables")
os.makedirs(TAB_DIR, exist_ok=True)

YEARS = (2022, 2023, 2024, 2025)
IMDI_COLS = ["tahun", "kode_provinsi_imdi", "provinsi", "kode_kabkota_imdi",
             "kabupaten_kota", "imdi", "pilar_infrastruktur", "pilar_keterampilan",
             "pilar_pemberdayaan", "pilar_pekerjaan"]

JAWA_BALI = {"DKIJAKARTA", "JAWABARAT", "JAWATENGAH", "DIYOGYAKARTA",
             "JAWATIMUR", "BANTEN", "BALI"}

# Varian ejaan dan nama lama yang tidak terselesaikan oleh penghapusan spasi saja.
ALIAS = {
    "KOTAMAKASAR": "KOTAMAKASSAR",
    "KOTAPADANGSIDEMPUAN": "KOTAPADANGSIDIMPUAN",
    "PAHUWATO": "POHUWATO",
    "KEPSIAUTAGULANDANGBIARO": "SIAUTAGULANDANGBIARO",
    # nama lama -> nama resmi terkini
    "MALUKUTENGGARABARAT": "KEPTANIMBAR",
    "MALUKUTENGGARABARATKEPTANIMBAR": "KEPTANIMBAR",
    "MAMUJUUTARA": "PASANGKAYU",
    "MAMUJUUTARAPASANGKAYU": "PASANGKAYU",
    "TOBASAMOSIR": "TOBA",
    "TOBASAMOSIRTOBA": "TOBA",
}

quality_log = []


def log(step, detail):
    quality_log.append({"langkah": step, "keterangan": detail})
    print(f"  · {detail}")


def norm(s):
    """Normalisasi nama wilayah: kapital, tanpa spasi/tanda baca, alias disamakan."""
    s = str(s).upper().strip()
    s = s.replace("KEPULAUAN", "KEP").replace("KABUPATEN", "")
    s = re.sub(r"[^A-Z]", "", s)
    return ALIAS.get(s, s)


def load_imdi(year):
    f = os.path.join(DATA_DIR, f"Data Indeks Masyarakat Digital Indonesia Kab_Kota {year}.xlsx")
    x = pd.ExcelFile(f)
    d = x.parse(x.sheet_names[0], header=None, skiprows=2).iloc[:, :10]
    d.columns = IMDI_COLS
    for c in IMDI_COLS[5:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["key"] = d.provinsi.map(norm) + "|" + d.kabupaten_kota.map(norm)
    return d


print("=" * 70)
print("00 - PEMBENTUKAN DATASET ANALITIK TERKOREKSI")
print("=" * 70)

# ── 1. Panel IMDI 2022-2025 ──────────────────────────────────────────────────
print("\n[1] Memuat panel IMDI 2022-2025 …")
imdi = {y: load_imdi(y) for y in YEARS}

for y, d in imdi.items():
    dup = d.key.duplicated().sum()
    if dup:
        raise ValueError(f"Kunci nama tidak unik pada IMDI {y}: {dup} duplikat")
log("panel IMDI", f"4 berkas dimuat, masing-masing {len(imdi[2024])} kab/kota, kunci nama unik")

# Bukti kunci kode Komdigi rusak (dasar keputusan memakai nama).
kw = imdi[2024].kode_provinsi_imdi * 100 + imdi[2024].kode_kabkota_imdi
log("diagnosis kunci",
    f"kode Komdigi (prov*100+kabkota) hanya {kw.nunique()} unik untuk {len(kw)} baris "
    f"-> {len(kw) - kw.nunique()} tabrakan kabupaten vs kota; join dialihkan ke nama wilayah")

base = imdi[2024][["key", "provinsi", "kabupaten_kota"]].copy()
for y in YEARS:
    cols = ["key", "imdi", "pilar_infrastruktur", "pilar_keterampilan",
            "pilar_pemberdayaan", "pilar_pekerjaan"]
    ren = {c: f"{c}_{y}" for c in cols if c != "key"}
    base = base.merge(imdi[y][cols].rename(columns=ren), on="key", how="left")

miss = base[[f"imdi_{y}" for y in YEARS]].isna().sum().to_dict()
log("penggabungan panel", f"IMDI tidak terpetakan per tahun: {miss}")

# ── 2. Indikator sosial-ekonomi BPS ──────────────────────────────────────────
print("\n[2] Memuat indikator BPS …")
BPS_FILES = {
    "ipm_2024": ("BPS_IPM_2024_KabKota.csv", "ipm"),
    "umur_harapan_hidup_2024": ("BPS_HLS_KabKota.csv", "harapan_lama_sekolah"),
    "rata_rata_lama_sekolah_2025": ("BPS_RLS_KabKota.csv", "rata_rata_lama_sekolah"),
    "persentase_penduduk_miskin_2025": ("BPS_Kemiskinan_KabKota.csv", "persentase_penduduk_miskin"),
    "pengeluaran_riil_per_kapita_2025": ("BPS_Pengeluaran_KabKota.csv", "pengeluaran_riil_per_kapita"),
}

prov_map = imdi[2024].groupby("kode_provinsi_imdi").provinsi.first().to_dict()

kode_bps = None
for target, (fname, src_col) in BPS_FILES.items():
    b = pd.read_csv(os.path.join(DATA_DIR, fname))
    n_awal = len(b)
    b = b[b.kode_provinsi != 99]  # baris agregat nasional "INDONESIA"
    b["provinsi_nm"] = b.kode_provinsi.map(prov_map)
    b["key"] = b.provinsi_nm.map(norm) + "|" + b.nama_kabupaten_kota.map(norm)
    b = b.drop_duplicates("key")

    if kode_bps is None:
        kode_bps = b[["key", "kode_wilayah", "kode_provinsi"]].rename(
            columns={"kode_wilayah": "kode_bps", "kode_provinsi": "kode_provinsi_bps"})

    base = base.merge(b[["key", src_col]].rename(columns={src_col: target}), on="key", how="left")
    n_miss = base[target].isna().sum()
    log(f"BPS {target}", f"{fname}: {n_awal} baris -> {len(b)} setelah buang agregat; "
                         f"tidak terpetakan = {n_miss}")

base = base.merge(kode_bps, on="key", how="left")

rng = base.umur_harapan_hidup_2024
log("koreksi label",
    f"kolom BPS 'harapan_lama_sekolah' bernilai {rng.min():.2f}-{rng.max():.2f} "
    f"(mustahil untuk HLS 3-17 tahun) -> dinamai ulang umur_harapan_hidup_2024")

# ── 3. Atribut geografis ─────────────────────────────────────────────────────
print("\n[3] Menyusun atribut geografis …")
base["is_kota"] = base.kabupaten_kota.str.upper().str.strip().str.startswith("KOTA").astype(int)
base["is_jawa_bali"] = base.provinsi.map(norm).isin(JAWA_BALI).astype(int)

t3 = pd.read_csv(os.path.join(DATA_DIR, "BPS_Bappenas_Daerah_3T.csv"))
t3["nm"] = t3.nama_kabupaten.map(norm)
base["nm"] = base.kabupaten_kota.map(norm)

hit = base.nm.isin(set(t3.nm))
ambigu = base[hit].nm.duplicated(keep=False).sum()
base["status_3t"] = hit.astype(int)
tak_ketemu = sorted(set(t3.nm) - set(base.nm))
base = base.drop(columns="nm")

log("daftar 3T",
    f"{len(t3)} daerah 3T (Perpres 63/2020) dipadankan; {int(hit.sum())} kab/kota tertandai, "
    f"{len(tak_ketemu)} nama tidak ditemukan, {ambigu} nama ambigu. "
    f"Daftar 3T memakai provinsi lama sehingga pemekaran Papua dipadankan lewat nama kabupaten.")
log("perbandingan 3T",
    f"master lama menandai 82 kab/kota tanpa dasar tertelusur; versi ini {int(hit.sum())} "
    f"sesuai lampiran Perpres 63/2020")

# ── 4. Fitur turunan ─────────────────────────────────────────────────────────
print("\n[4] Menghitung fitur turunan …")
base["imdi_delta_2022_2024"] = base.imdi_2024 - base.imdi_2022
base["imdi_delta_2023_2024"] = base.imdi_2024 - base.imdi_2023
for y in YEARS:
    base[f"rank_imdi_{y}"] = base[f"imdi_{y}"].rank(ascending=False, method="min").astype(int)

# ── 5. Validasi akhir ────────────────────────────────────────────────────────
print("\n[5] Validasi akhir …")
na = base.isna().sum()
na = na[na > 0]
if len(na):
    print(base[base.isna().any(axis=1)][["provinsi", "kabupaten_kota"]].to_string(index=False))
    log("nilai hilang", f"kolom dengan NA: {na.to_dict()}")
else:
    log("nilai hilang", "tidak ada nilai hilang pada dataset akhir")

assert base.key.is_unique, "kunci tidak unik"
assert base.kode_bps.notna().all(), "kode BPS tidak lengkap"
log("validasi", f"{len(base)} kab/kota, kode BPS unik = {base.kode_bps.nunique()}")

ORDER = (["kode_bps", "kode_provinsi_bps", "provinsi", "kabupaten_kota",
          "is_kota", "is_jawa_bali", "status_3t"]
         + [f"imdi_{y}" for y in YEARS]
         + [f"rank_imdi_{y}" for y in YEARS]
         + [f"pilar_{p}_{y}" for y in YEARS
            for p in ("infrastruktur", "keterampilan", "pemberdayaan", "pekerjaan")]
         + ["imdi_delta_2022_2024", "imdi_delta_2023_2024",
            "ipm_2024", "umur_harapan_hidup_2024", "rata_rata_lama_sekolah_2025",
            "persentase_penduduk_miskin_2025", "pengeluaran_riil_per_kapita_2025"])
out = base[ORDER].sort_values("kode_bps").reset_index(drop=True)

out_path = os.path.join(DATA_DIR, "Dataset_Analisis_KabKota.csv")
out.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"\n[OK] Dataset analitik: {out_path}  ({out.shape[0]} baris x {out.shape[1]} kolom)")

# ── 6. Kamus data & log kualitas ─────────────────────────────────────────────
DESC = {
    "kode_bps": ("Kode wilayah BPS 4 digit", "BPS"),
    "kode_provinsi_bps": ("Kode provinsi BPS", "BPS"),
    "provinsi": ("Nama provinsi", "Komdigi"),
    "kabupaten_kota": ("Nama kabupaten/kota", "Komdigi"),
    "is_kota": ("1 = kota, 0 = kabupaten", "Turunan nama wilayah"),
    "is_jawa_bali": ("1 = wilayah Jawa-Bali", "Turunan provinsi"),
    "status_3t": ("1 = daerah tertinggal (Perpres 63/2020)", "Bappenas/KPDT"),
    "imdi_delta_2022_2024": ("Perubahan skor IMDI 2022-2024", "Turunan"),
    "imdi_delta_2023_2024": ("Perubahan skor IMDI 2023-2024", "Turunan"),
    "ipm_2024": ("Indeks Pembangunan Manusia 2024", "BPS"),
    "umur_harapan_hidup_2024": ("Umur harapan hidup saat lahir, tahun, 2024 (koreksi label)", "BPS"),
    "rata_rata_lama_sekolah_2025": ("Rata-rata lama sekolah penduduk 25+, tahun, 2025", "BPS"),
    "persentase_penduduk_miskin_2025": ("Persentase penduduk miskin 2025", "BPS"),
    "pengeluaran_riil_per_kapita_2025": ("Pengeluaran riil per kapita disesuaikan, ribu Rp/tahun, 2025", "BPS"),
}
for y in YEARS:
    DESC[f"imdi_{y}"] = (f"Indeks Masyarakat Digital Indonesia {y} (0-100)", "Komdigi")
    DESC[f"rank_imdi_{y}"] = (f"Peringkat nasional IMDI {y}", "Turunan")
    for p in ("infrastruktur", "keterampilan", "pemberdayaan", "pekerjaan"):
        DESC[f"pilar_{p}_{y}"] = (f"Skor pilar {p} IMDI {y} (0-100)", "Komdigi")

dic = pd.DataFrame([
    {"variabel": c,
     "deskripsi": DESC[c][0],
     "sumber": DESC[c][1],
     "tipe": str(out[c].dtype),
     "mean": round(out[c].mean(), 3) if pd.api.types.is_numeric_dtype(out[c]) else "",
     "sd": round(out[c].std(), 3) if pd.api.types.is_numeric_dtype(out[c]) else "",
     "min": round(out[c].min(), 3) if pd.api.types.is_numeric_dtype(out[c]) else "",
     "max": round(out[c].max(), 3) if pd.api.types.is_numeric_dtype(out[c]) else ""}
    for c in out.columns])
dic.to_csv(os.path.join(TAB_DIR, "table0_data_dictionary.csv"), index=False, encoding="utf-8-sig")

pd.DataFrame(quality_log).to_csv(
    os.path.join(TAB_DIR, "table0_data_quality_log.csv"), index=False, encoding="utf-8-sig")

print(f"[OK] Kamus data & log kualitas -> {TAB_DIR}")
print("\nRingkasan IMDI per tahun:")
print(out[[f"imdi_{y}" for y in YEARS]].describe().T[["mean", "std", "min", "max"]].round(3).to_string())
