"""
Fase 2 — Pipeline kompresi dan dekompresi untuk Wavelet (Haar & Db4) dan JPEG.

Fungsi yang tersedia:
  apply_threshold(subbands, percentile)                        -> subbands
  compress_wavelet(image_rgb, wavelet_type, percentile, level) -> compressed_subbands
  save_compressed(compressed_subbands, filepath)               -> file_size_bytes
  decompress_wavelet(compressed_subbands, wavelet_type, level) -> image_rgb
  compress_jpeg(image_rgb, quality, output_path)               -> (reconstructed, file_size_bytes)
"""

import numpy as np
import os
from PIL import Image

from haar_dwt import dwt2d_haar, idwt2d_haar
from db4_dwt  import dwt2d_db4,  idwt2d_db4

# Ukuran asli citra setelah preprocessing (512 x 512 x 3 x 1 byte)
# Digunakan sebagai pembilang CR — konstanta agar konsisten antar metode
ORIGINAL_SIZE_BYTES = 512 * 512 * 3  # = 786_432


# ── Thresholding ─────────────────────────────────────────────────────────────

def apply_threshold(subbands, percentile):
    """
    Terapkan hard thresholding pada semua subband DETAIL.
    Subband LL tidak di-threshold (menyimpan informasi approximation global).

    Nilai threshold dihitung dari persentil ke-{percentile} dari distribusi
    nilai absolut semua koefisien detail di semua level dan semua channel.

    Parameter:
        subbands   : dict — hasil dari compress_wavelet (sebelum threshold),
                     berisi kunci '{band}{level}_R/G/B' untuk detail,
                     dan 'LL{level}_R/G/B' untuk approximation
        percentile : float — persentil untuk menentukan threshold (misal: 80.0)

    Return:
        subbands   : dict yang sama, dengan koefisien detail yang sudah di-threshold
                     (modifikasi in-place pada copy)
    """
    subbands = {k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in subbands.items()}

    level = subbands['_meta']['level']
    channels = ['R', 'G', 'B']
    detail_bands = ['LH', 'HL', 'HH']

    # Kumpulkan semua koefisien detail dari semua channel dan semua level
    all_detail = []
    for ch in channels:
        for lv in range(1, level + 1):
            for band in detail_bands:
                key = f'{band}{lv}_{ch}'
                all_detail.append(subbands[key].ravel())

    all_detail = np.concatenate(all_detail)

    # Hitung threshold dari persentil
    threshold = np.percentile(np.abs(all_detail), percentile)

    # Terapkan hard thresholding pada setiap subband detail
    for ch in channels:
        for lv in range(1, level + 1):
            for band in detail_bands:
                key = f'{band}{lv}_{ch}'
                arr = subbands[key]
                arr[np.abs(arr) < threshold] = 0.0

    subbands['_meta']['threshold'] = float(threshold)
    subbands['_meta']['percentile'] = float(percentile)

    return subbands


# ── Kompresi Wavelet ──────────────────────────────────────────────────────────

def compress_wavelet(image_rgb, wavelet_type, percentile, level=3):
    """
    Kompres citra RGB menggunakan DWT (Haar atau Db4) dengan hard thresholding.

    Alur:
      1. Pisah citra ke channel R, G, B
      2. Terapkan DWT 2D per channel
      3. Terapkan hard thresholding pada subband detail
      4. Return subbands terkompresi (belum disimpan ke disk)

    Parameter:
        image_rgb    : np.ndarray shape (512, 512, 3), dtype uint8
        wavelet_type : str — 'haar' atau 'db4'
        percentile   : float — persentil threshold (misal: 80.0)
        level        : int — jumlah level dekomposisi (default 3)

    Return:
        compressed_subbands : dict berisi subband per channel + metadata
    """
    assert wavelet_type in ('haar', 'db4'), \
        f"wavelet_type harus 'haar' atau 'db4', bukan '{wavelet_type}'"
    assert image_rgb.shape == (512, 512, 3), \
        f"Shape citra harus (512, 512, 3), bukan {image_rgb.shape}"

    image_rgb = np.asarray(image_rgb, dtype=float)

    # Pilih fungsi DWT sesuai tipe
    if wavelet_type == 'haar':
        dwt_fn = lambda img: dwt2d_haar(img, level=level)
    else:
        dwt_fn = lambda img: dwt2d_db4(img, level=level)

    channel_names = ['R', 'G', 'B']
    compressed = {}

    for i, ch in enumerate(channel_names):
        channel = image_rgb[:, :, i]
        subbands_ch = dwt_fn(channel)

        # Simpan setiap subband dengan suffix channel
        for key, val in subbands_ch.items():
            if key == '_shapes':
                # Untuk Db4: simpan shapes per channel
                compressed[f'_shapes_{ch}'] = val
            else:
                compressed[f'{key}_{ch}'] = val

    # Metadata
    compressed['_meta'] = {
        'wavelet_type': wavelet_type,
        'level': level,
        'percentile': None,
        'threshold': None,
    }

    # Terapkan thresholding
    compressed = apply_threshold(compressed, percentile)

    return compressed


# ── Simpan & Muat ─────────────────────────────────────────────────────────────

def save_compressed(compressed_subbands, filepath):
    """
    Simpan subbands terkompresi ke file .npz (numpy compressed format).
    Ukuran file ini digunakan sebagai ukuran terkompresi aktual untuk CR.

    Parameter:
        compressed_subbands : dict hasil compress_wavelet
        filepath            : str — path tanpa ekstensi (akan ditambah .npz)

    Return:
        file_size_bytes : int — ukuran file .npz yang tersimpan
    """
    # Pisahkan array numpy dari metadata (dict tidak bisa disimpan langsung)
    arrays = {k: v for k, v in compressed_subbands.items()
              if isinstance(v, np.ndarray)}

    # Simpan metadata sebagai array terpisah
    meta = compressed_subbands['_meta']
    arrays['_meta_wavelet'] = np.array([meta['wavelet_type']], dtype='U10')
    arrays['_meta_level']   = np.array([meta['level']])
    arrays['_meta_thresh']  = np.array([meta['threshold'] or 0.0])
    arrays['_meta_pct']     = np.array([meta['percentile'] or 0.0])

    # Simpan _shapes untuk Db4 jika ada (disimpan sebagai list of tuples)
    for ch in ['R', 'G', 'B']:
        shapes_key = f'_shapes_{ch}'
        if shapes_key in compressed_subbands:
            shapes = compressed_subbands[shapes_key]
            # Konversi list of tuples ke array 2D
            arrays[shapes_key] = np.array(shapes)

    np.savez_compressed(filepath, **arrays)

    # np.savez_compressed menambahkan .npz otomatis
    actual_path = filepath if filepath.endswith('.npz') else filepath + '.npz'
    return os.path.getsize(actual_path)


def load_compressed(filepath):
    """
    Muat kembali subbands dari file .npz.

    Parameter:
        filepath : str — path ke file .npz (dengan atau tanpa ekstensi)

    Return:
        compressed_subbands : dict, format sama dengan output compress_wavelet
    """
    actual_path = filepath if filepath.endswith('.npz') else filepath + '.npz'
    data = np.load(actual_path, allow_pickle=False)

    result = {}
    meta = {
        'wavelet_type': str(data['_meta_wavelet'][0]),
        'level':        int(data['_meta_level'][0]),
        'threshold':    float(data['_meta_thresh'][0]),
        'percentile':   float(data['_meta_pct'][0]),
    }
    result['_meta'] = meta

    skip_keys = {'_meta_wavelet', '_meta_level', '_meta_thresh', '_meta_pct'}

    for key in data.files:
        if key in skip_keys:
            continue
        if key.startswith('_shapes_'):
            # Kembalikan sebagai list of tuples
            result[key] = [tuple(row) for row in data[key]]
        else:
            result[key] = data[key]

    return result


# ── Dekompresi Wavelet ────────────────────────────────────────────────────────

def decompress_wavelet(compressed_subbands, level=3):
    """
    Rekonstruksi citra RGB dari subbands terkompresi.

    Parameter:
        compressed_subbands : dict hasil compress_wavelet (atau load_compressed)
        level               : int — jumlah level dekomposisi

    Return:
        image_rgb : np.ndarray shape (512, 512, 3), dtype uint8
    """
    meta = compressed_subbands['_meta']
    wavelet_type = meta['wavelet_type']

    if wavelet_type == 'haar':
        idwt_fn = lambda sb: idwt2d_haar(sb, level=level)
    else:
        idwt_fn = lambda sb: idwt2d_db4(sb, level=level)

    channel_names = ['R', 'G', 'B']
    channels_out = []

    for ch in channel_names:
        # Rekonstruksi subbands untuk channel ini
        subbands_ch = {}
        for key, val in compressed_subbands.items():
            if isinstance(val, np.ndarray) and key.endswith(f'_{ch}'):
                # Hapus suffix channel untuk mendapatkan kunci asli DWT
                original_key = key[:-2]  # hapus '_R', '_G', atau '_B'
                subbands_ch[original_key] = val

        # Tambahkan _shapes untuk Db4
        shapes_key = f'_shapes_{ch}'
        if shapes_key in compressed_subbands:
            subbands_ch['_shapes'] = compressed_subbands[shapes_key]

        channel_rec = idwt_fn(subbands_ch)

        # Clip ke [0, 255] dan konversi ke uint8
        channel_rec = np.clip(channel_rec, 0, 255).astype(np.uint8)
        channels_out.append(channel_rec)

    image_rgb = np.stack(channels_out, axis=2)  # (512, 512, 3)
    return image_rgb


# ── Kompresi JPEG ─────────────────────────────────────────────────────────────

def compress_jpeg(image_rgb, quality, output_path):
    """
    Kompres citra RGB menggunakan JPEG standar via Pillow.

    Parameter:
        image_rgb   : np.ndarray shape (512, 512, 3), dtype uint8
        quality     : int — kualitas JPEG 1-95 (makin kecil = makin lossy)
        output_path : str — path untuk menyimpan file .jpg

    Return:
        reconstructed    : np.ndarray shape (512, 512, 3), dtype uint8
                           (citra yang dimuat kembali dari file JPEG)
        file_size_bytes  : int — ukuran file .jpg yang tersimpan
    """
    img = Image.fromarray(image_rgb.astype(np.uint8))
    img.save(output_path, format='JPEG', quality=quality, subsampling=0)

    reconstructed = np.array(Image.open(output_path))
    file_size_bytes = os.path.getsize(output_path)

    return reconstructed, file_size_bytes


# ── Smoke Test ────────────────────────────────────────────────────────────────

def run_smoke_test():
    """
    Smoke test: pastikan pipeline end-to-end berjalan tanpa error.
    Menggunakan citra sintetis 512x512.
    """
    print("=" * 55)
    print("SMOKE TEST: Pipeline Kompresi")
    print("=" * 55)

    np.random.seed(0)
    dummy = (np.random.rand(512, 512, 3) * 255).astype(np.uint8)

    os.makedirs("data/output", exist_ok=True)

    for wtype in ['haar', 'db4']:
        for pct in [70, 80, 90]:
            print(f"\n[{wtype.upper()} | percentile={pct}%]")

            # Compress
            compressed = compress_wavelet(dummy, wtype, pct, level=3)
            print(f"  Threshold value : {compressed['_meta']['threshold']:.4f}")

            # Save
            fpath = f"data/output/smoke_{wtype}_p{pct}"
            fsize = save_compressed(compressed, fpath)
            cr = ORIGINAL_SIZE_BYTES / fsize
            print(f"  File size       : {fsize:,} bytes")
            print(f"  CR              : {cr:.2f}:1")

            # Load & decompress
            loaded = load_compressed(fpath)
            rec = decompress_wavelet(loaded, level=3)

            assert rec.shape == (512, 512, 3), f"Shape salah: {rec.shape}"
            assert rec.dtype == np.uint8,       f"dtype salah: {rec.dtype}"
            print(f"  Output shape    : {rec.shape}  dtype={rec.dtype}  -> OK")

    # JPEG
    print(f"\n[JPEG]")
    for q in [10, 30, 50, 70, 90]:
        fpath = f"data/output/smoke_jpeg_q{q}.jpg"
        rec_jpg, fsize = compress_jpeg(dummy, q, fpath)
        cr = ORIGINAL_SIZE_BYTES / fsize
        print(f"  quality={q:2d} | size={fsize:>7,} bytes | CR={cr:6.2f}:1 | shape={rec_jpg.shape}")

    print("\n" + "=" * 55)
    print("Smoke test LULUS. Pipeline siap digunakan.")
    print("Lanjut ke Fase 3: metrics.py")
    print("=" * 55)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, 'src')
    run_smoke_test()