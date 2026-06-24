"""
Fase 4 — Entry point eksperimen.

Jalankan dari root folder proyek:
    python main.py

Output:
    results/data/results.csv   <- semua hasil metrik
"""

import os
import sys
import pandas as pd

sys.path.insert(0, 'src')

from experiment import run_experiment

# ── Konfigurasi ───────────────────────────────────────────────────────────────

PREPROCESSED_DIR = os.path.join('data', 'preprocessed')
RESULTS_DIR      = os.path.join('results', 'data')
RESULTS_CSV      = os.path.join(RESULTS_DIR, 'results.csv')

# Mapping prefix nama file ke kategori
CATEGORY_MAP = {
    'natural': 'natural',
    'mri':     'mri',
    'doc':     'graphic',
    'graphic': 'graphic',
}


def get_category(filename):
    """Tentukan kategori dari nama file."""
    name = filename.lower()
    for prefix, cat in CATEGORY_MAP.items():
        if name.startswith(prefix):
            return cat
    return 'unknown'


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Kumpulkan semua file preprocessed
    if not os.path.isdir(PREPROCESSED_DIR):
        print(f"[ERROR] Folder '{PREPROCESSED_DIR}' tidak ditemukan.")
        print("        Jalankan preprocess.py terlebih dahulu.")
        sys.exit(1)

    files = sorted([
        f for f in os.listdir(PREPROCESSED_DIR)
        if f.lower().endswith('.png')
    ])

    if not files:
        print(f"[ERROR] Tidak ada file PNG di '{PREPROCESSED_DIR}'.")
        sys.exit(1)

    print("=" * 60)
    print("EKSPERIMEN KOMPRESI CITRA")
    print(f"Total citra  : {len(files)}")
    print(f"Kondisi/citra: 11  (6 wavelet + 5 JPEG)")
    print(f"Total runs   : {len(files) * 11}")
    print(f"Output       : {RESULTS_CSV}")
    print("=" * 60)

    all_results = []

    for idx, fname in enumerate(files, start=1):
        category = get_category(fname)
        fpath    = os.path.join(PREPROCESSED_DIR, fname)

        print(f"\n[{idx:2d}/{len(files)}] {fname}  [{category}]")

        rows = run_experiment(fpath, fname, category)
        all_results.extend(rows)

    # Simpan ke CSV
    df = pd.DataFrame(all_results, columns=[
        'image_name', 'category', 'method', 'parameter',
        'cr', 'psnr', 'mse',
        'compression_time', 'decompression_time'
    ])
    df.to_csv(RESULTS_CSV, index=False, float_format='%.6f')

    # Ringkasan
    print("\n" + "=" * 60)
    print(f"Selesai. {len(all_results)} hasil disimpan ke {RESULTS_CSV}")
    print()
    print(df.groupby(['method', 'parameter'])[['cr', 'psnr']].mean().round(3).to_string())
    print("=" * 60)


if __name__ == '__main__':
    main()