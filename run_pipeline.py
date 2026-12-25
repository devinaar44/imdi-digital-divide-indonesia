"""
run_pipeline.py
Menjalankan seluruh alur penelitian secara berurutan dan memverifikasi keluarannya.

Pemakaian:
    python run_pipeline.py              menjalankan seluruh tahap
    python run_pipeline.py --from 2     mulai dari tahap 2
    python run_pipeline.py --only 3     hanya menjalankan tahap 3
    python run_pipeline.py --skip-spatial  lewati pemetaan jika GADM belum tersedia
"""

import argparse
import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE_DIR, "src")
TAB = os.path.join(BASE_DIR, "output", "tables")
FIG = os.path.join(BASE_DIR, "output", "figures")

STAGES = [
    {
        "no": 1,
        "nama": "Integrasi dan koreksi data",
        "skrip": "00_build_dataset.py",
        "butuh": [
            os.path.join(BASE_DIR, "Dataset", "Data Indeks Masyarakat Digital Indonesia Kab_Kota 2025.xlsx"),
            os.path.join(BASE_DIR, "Dataset", "BPS_IPM_2024_KabKota.csv"),
            os.path.join(BASE_DIR, "Dataset", "BPS_Bappenas_Daerah_3T.csv"),
        ],
        "hasil": [
            os.path.join(BASE_DIR, "Dataset", "Dataset_Analisis_KabKota.csv"),
            os.path.join(TAB, "table0_data_dictionary.csv"),
            os.path.join(TAB, "table0_data_quality_log.csv"),
        ],
    },
    {
        "no": 2,
        "nama": "Analisis disparitas dan pemerataan",
        "skrip": "01_inequality_analysis.py",
        "butuh": [os.path.join(BASE_DIR, "Dataset", "Dataset_Analisis_KabKota.csv")],
        "hasil": [
            os.path.join(TAB, "table1_disparity_metrics.csv"),
            os.path.join(TAB, "table1d_theil_decomposition.csv"),
            os.path.join(FIG, "fig1_disparity_boxplot.png"),
            os.path.join(FIG, "fig4_rank_dynamics.png"),
        ],
    },
    {
        "no": 3,
        "nama": "Pemodelan prediktif, SHAP, dan simulasi",
        "skrip": "02_modeling_shap.py",
        "butuh": [os.path.join(BASE_DIR, "Dataset", "Dataset_Analisis_KabKota.csv")],
        "hasil": [
            os.path.join(TAB, "table2_vif.csv"),
            os.path.join(TAB, "table3_model_performance.csv"),
            os.path.join(TAB, "table4_shap_importance.csv"),
            os.path.join(TAB, "table6_policy_simulation.csv"),
            os.path.join(FIG, "fig6_shap_summary.png"),
            os.path.join(FIG, "fig9_policy_simulation.png"),
        ],
        "lama": True,
    },
    {
        "no": 4,
        "nama": "Autokorelasi spasial dan pemetaan",
        "skrip": "06_spatial_analysis.py",
        "butuh": [
            os.path.join(BASE_DIR, "Dataset", "Dataset_Analisis_KabKota.csv"),
            os.path.join(BASE_DIR, "Dataset", "GeoJSON", "gadm41_IDN_2.json"),
        ],
        "hasil": [
            os.path.join(TAB, "table7_spatial_autocorrelation.csv"),
            os.path.join(TAB, "table7b_lisa_clusters.csv"),
            os.path.join(FIG, "fig10_choropleth.png"),
            os.path.join(FIG, "fig11_spatial_clusters.png"),
        ],
    },

]


def rel(path):
    return os.path.relpath(path, BASE_DIR)


def run_stage(stage):
    print("\n" + "=" * 72)
    print(f"TAHAP {stage['no']} \u2014 {stage['nama']}")
    print(f"Skrip  : src/{stage['skrip']}")
    print("=" * 72)

    hilang = [p for p in stage["butuh"] if not os.path.exists(p)]
    if hilang:
        print("GAGAL: berkas masukan tidak ditemukan")
        for p in hilang:
            print(f"  - {rel(p)}")
        return False, 0.0

    if stage.get("lama"):
        print("Catatan: tahap ini memerlukan waktu beberapa menit "
              "(penyetelan hiperparameter berjalan serial).\n")

    mulai = time.perf_counter()
    env = dict(os.environ, JNEST_ANALYSIS_ROOT=BASE_DIR, PYTHONUTF8="1")
    proc = subprocess.run([sys.executable, os.path.join(SRC, stage["skrip"])],
                          cwd=BASE_DIR, env=env)
    durasi = time.perf_counter() - mulai

    if proc.returncode != 0:
        print(f"\nGAGAL: skrip berhenti dengan kode {proc.returncode}")
        return False, durasi

    belum = [p for p in stage["hasil"] if not os.path.exists(p)]
    if belum:
        print("\nGAGAL: keluaran yang diharapkan tidak terbentuk")
        for p in belum:
            print(f"  - {rel(p)}")
        return False, durasi

    print(f"\nTAHAP {stage['no']} selesai dalam {durasi:.1f} detik. "
          f"{len(stage['hasil'])} keluaran terverifikasi.")
    return True, durasi


def main():
    ap = argparse.ArgumentParser(description="Menjalankan alur penelitian jurnal kesenjangan digital.")
    ap.add_argument("--from", dest="mulai", type=int, default=1, help="mulai dari tahap ke-N")
    ap.add_argument("--only", type=int, help="jalankan hanya tahap ke-N")
    ap.add_argument("--skip-spatial", action="store_true", help="lewati analisis spasial")
    args = ap.parse_args()

    if args.only:
        dipilih = [s for s in STAGES if s["no"] == args.only]
    else:
        dipilih = [s for s in STAGES if s["no"] >= args.mulai]
    if args.skip_spatial:
        dipilih = [s for s in dipilih if s["no"] != 4]

    if not dipilih:
        print("Tidak ada tahap yang cocok dengan pilihan tersebut.")
        return 1

    print("=" * 72)
    print("ALUR PENELITIAN \u2014 KESENJANGAN DIGITAL KABUPATEN/KOTA INDONESIA")
    print("=" * 72)
    print(f"Direktori kerja : {BASE_DIR}")
    print(f"Interpreter     : {sys.version.split()[0]}")
    print(f"Tahap dijalankan: {', '.join(str(s['no']) for s in dipilih)}")

    ringkasan = []
    total = time.perf_counter()
    for stage in dipilih:
        ok, durasi = run_stage(stage)
        ringkasan.append((stage, ok, durasi))
        if not ok:
            break
    total = time.perf_counter() - total

    print("\n" + "=" * 72)
    print("RINGKASAN EKSEKUSI")
    print("=" * 72)
    print(f"{'Tahap':<6}{'Nama':<42}{'Status':<10}{'Detik':>8}")
    print("-" * 72)
    for stage, ok, durasi in ringkasan:
        print(f"{stage['no']:<6}{stage['nama'][:40]:<42}{'BERHASIL' if ok else 'GAGAL':<10}{durasi:>8.1f}")
    print("-" * 72)
    print(f"{'':<48}{'TOTAL':<10}{total:>8.1f}")

    gagal = [s for s, ok, _ in ringkasan if not ok]
    if gagal:
        print(f"\nAlur berhenti pada tahap {gagal[0]['no']}. Perbaiki kesalahan lalu jalankan ulang dengan:")
        print(f"  python run_pipeline.py --from {gagal[0]['no']}")
        return 1

    print("\nSeluruh tahap selesai. Keluaran tersedia di output/tables dan output/figures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
