"""
Fase 4 — Menjalankan semua kombinasi eksperimen kompresi dan mengumpulkan metrik.

Kombinasi per citra (11 total):
  Wavelet: Haar + Db4, masing-masing percentile 70 / 80 / 90  -> 6 kondisi
  JPEG   : quality 10 / 30 / 50 / 70 / 90                     -> 5 kondisi

Total: 12 citra x 11 kondisi = 132 eksperimen

Fungsi utama:
  run_experiment(image_path, image_name, category) -> list of dict
"""

import os
import sys
import time
import numpy as np
from PIL import Image

# Pastikan src/ ada di path
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from pipeline import (
    compress_wavelet, save_compressed,
    load_compressed, decompress_wavelet,
    compress_jpeg, ORIGINAL_SIZE_BYTES
)
from metrics import calculate_metrics

# ── Konfigurasi eksperimen ────────────────────────────────────────────────────

WAVELET_TYPES  = ['haar', 'db4']
PERCENTILES    = [70, 80, 90]
JPEG_QUALITIES = [10, 30, 50, 70, 90]
DWT_LEVEL      = 3

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'output')


# ── Run satu eksperimen ───────────────────────────────────────────────────────

def _run_wavelet(image_rgb, image_name, category,
                 wavelet_type, percentile):
    """Jalankan satu kondisi wavelet, return dict hasil."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fname_base = os.path.join(
        OUTPUT_DIR,
        f"{os.path.splitext(image_name)[0]}_{wavelet_type}_p{percentile}"
    )

    # ── Kompresi ──
    t0 = time.perf_counter()
    compressed = compress_wavelet(image_rgb, wavelet_type, percentile, level=DWT_LEVEL)
    comp_size  = save_compressed(compressed, fname_base)
    t_comp     = time.perf_counter() - t0

    # ── Dekompresi ──
    t0 = time.perf_counter()
    loaded = load_compressed(fname_base)
    rec    = decompress_wavelet(loaded, level=DWT_LEVEL)
    t_decomp = time.perf_counter() - t0

    metrics = calculate_metrics(image_rgb, rec, comp_size, t_comp, t_decomp)

    return {
        'image_name':          image_name,
        'category':            category,
        'method':              f'wavelet_{wavelet_type}',
        'parameter':           f'p{percentile}',
        **metrics
    }


def _run_jpeg(image_rgb, image_name, category, quality):
    """Jalankan satu kondisi JPEG, return dict hasil."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fpath = os.path.join(
        OUTPUT_DIR,
        f"{os.path.splitext(image_name)[0]}_jpeg_q{quality}.jpg"
    )

    # ── Kompresi + Dekompresi (JPEG load-back sekaligus) ──
    t0 = time.perf_counter()
    rec, comp_size = compress_jpeg(image_rgb, quality, fpath)
    t_comp = time.perf_counter() - t0

    # Untuk JPEG, dekompresi sudah terjadi saat load-back di compress_jpeg.
    # Kita ukur ulang waktu load saja sebagai decompression time.
    t0 = time.perf_counter()
    _ = np.array(Image.open(fpath))
    t_decomp = time.perf_counter() - t0

    metrics = calculate_metrics(image_rgb, rec, comp_size, t_comp, t_decomp)

    return {
        'image_name':          image_name,
        'category':            category,
        'method':              'jpeg',
        'parameter':           f'q{quality}',
        **metrics
    }


# ── Run semua kondisi untuk satu citra ───────────────────────────────────────

def run_experiment(image_path, image_name, category):
    """
    Jalankan semua 11 kondisi eksperimen untuk satu citra.

    Parameter:
        image_path : str  — path ke file PNG di data/preprocessed/
        image_name : str  — nama file (misal: 'natural_01.png')
        category   : str  — 'natural', 'mri', atau 'graphic'

    Return:
        results : list of dict, satu dict per kondisi
    """
    image_rgb = np.array(Image.open(image_path).convert('RGB'))
    assert image_rgb.shape == (512, 512, 3), \
        f"Citra {image_name} bukan 512x512x3: {image_rgb.shape}"

    results = []
    total   = len(WAVELET_TYPES) * len(PERCENTILES) + len(JPEG_QUALITIES)
    done    = 0

    # ── Wavelet ──
    for wtype in WAVELET_TYPES:
        for pct in PERCENTILES:
            done += 1
            label = f"{wtype.upper()} p{pct}"
            print(f"    [{done:2d}/{total}] {label:<15}", end=' ', flush=True)

            try:
                row = _run_wavelet(image_rgb, image_name, category, wtype, pct)
                results.append(row)
                print(f"CR={row['cr']:5.2f}  PSNR={row['psnr']:6.2f} dB  "
                      f"t={row['compression_time']:.2f}s")
            except Exception as e:
                print(f"ERROR: {e}")

    # ── JPEG ──
    for q in JPEG_QUALITIES:
        done += 1
        label = f"JPEG q{q}"
        print(f"    [{done:2d}/{total}] {label:<15}", end=' ', flush=True)

        try:
            row = _run_jpeg(image_rgb, image_name, category, q)
            results.append(row)
            print(f"CR={row['cr']:5.2f}  PSNR={row['psnr']:6.2f} dB  "
                  f"t={row['compression_time']:.2f}s")
        except Exception as e:
            print(f"ERROR: {e}")

    return results