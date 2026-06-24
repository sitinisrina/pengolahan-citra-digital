"""
Fase 3 — Implementasi metrik evaluasi kompresi citra.

Fungsi yang tersedia:
  calculate_mse(original, reconstructed)                          -> float
  calculate_psnr(mse)                                             -> float
  calculate_cr(compressed_size_bytes)                             -> float
  calculate_metrics(original, reconstructed,
                    compressed_size, comp_time, decomp_time)      -> dict
"""

import numpy as np

# Konstanta ukuran citra asli: 512 x 512 x 3 channel x 1 byte/pixel
# Digunakan sebagai pembilang CR — sama untuk semua metode agar adil
ORIGINAL_SIZE_BYTES = 512 * 512 * 3  # = 786_432


# ── MSE ───────────────────────────────────────────────────────────────────────

def calculate_mse(original, reconstructed):
    """
    Hitung Mean Squared Error antara citra asli dan rekonstruksi.

    Formula:
        MSE = (1 / M*N*C) * sum_i sum_j sum_c [f(i,j,c) - f*(i,j,c)]^2

    Dihitung langsung pada array 3D (semua channel sekaligus), lalu
    dirata-ratakan atas semua piksel dan channel.

    Parameter:
        original      : np.ndarray shape (H, W, C), dtype uint8 atau float
        reconstructed : np.ndarray shape (H, W, C), dtype uint8 atau float

    Return:
        mse : float
    """
    original      = np.asarray(original,      dtype=float)
    reconstructed = np.asarray(reconstructed, dtype=float)

    assert original.shape == reconstructed.shape, (
        f"Shape tidak sama: {original.shape} vs {reconstructed.shape}"
    )

    mse = np.mean((original - reconstructed) ** 2)
    return float(mse)


# ── PSNR ──────────────────────────────────────────────────────────────────────

def calculate_psnr(mse):
    """
    Hitung Peak Signal-to-Noise Ratio dari nilai MSE.

    Formula:
        PSNR = 20 * log10(255 / sqrt(MSE))

    Nilai PSNR tipikal: 30–50 dB (makin tinggi = makin baik).
    Nilai di bawah 20 dB biasanya tidak dapat diterima secara visual.

    Parameter:
        mse : float — nilai MSE dari calculate_mse()

    Return:
        psnr : float — nilai dalam dB, atau float('inf') jika MSE = 0
    """
    if mse <= 0:
        return float('inf')

    psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    return float(psnr)


# ── CR ────────────────────────────────────────────────────────────────────────

def calculate_cr(compressed_size_bytes):
    """
    Hitung Compression Ratio.

    Formula:
        CR = original_size_bytes / compressed_size_bytes

    Pembilang selalu menggunakan ORIGINAL_SIZE_BYTES (786,432 bytes) —
    bukan ukuran file PNG asli — agar perbandingan antar metode adil.

    Parameter:
        compressed_size_bytes : int atau float — ukuran file terkompresi aktual

    Return:
        cr : float — contoh: 5.0 berarti 5:1
    """
    if compressed_size_bytes <= 0:
        raise ValueError(f"compressed_size_bytes harus > 0, bukan {compressed_size_bytes}")

    return float(ORIGINAL_SIZE_BYTES) / float(compressed_size_bytes)


# ── Wrapper utama ─────────────────────────────────────────────────────────────

def calculate_metrics(original, reconstructed,
                      compressed_size_bytes, comp_time, decomp_time):
    """
    Hitung semua metrik evaluasi kompresi dan return sebagai dictionary.

    Parameter:
        original              : np.ndarray shape (512, 512, 3), dtype uint8
        reconstructed         : np.ndarray shape (512, 512, 3), dtype uint8
        compressed_size_bytes : int — ukuran file terkompresi (dari save_compressed / os.path.getsize)
        comp_time             : float — waktu kompresi dalam detik (dari time.perf_counter)
        decomp_time           : float — waktu dekompresi dalam detik (dari time.perf_counter)

    Return:
        metrics : dict dengan kunci:
            'mse'                : float
            'psnr'               : float  (dB)
            'cr'                 : float
            'compression_time'   : float  (detik)
            'decompression_time' : float  (detik)
    """
    mse  = calculate_mse(original, reconstructed)
    psnr = calculate_psnr(mse)
    cr   = calculate_cr(compressed_size_bytes)

    return {
        'mse':                float(mse),
        'psnr':               float(psnr),
        'cr':                 float(cr),
        'compression_time':   float(comp_time),
        'decompression_time': float(decomp_time),
    }


# ── Unit Test ─────────────────────────────────────────────────────────────────

def run_tests():
    print("=" * 50)
    print("UNIT TEST: Metrics")
    print("=" * 50)

    # Test 1: MSE = 0 pada citra identik
    print("\n[Test 1] MSE = 0 pada citra identik...")
    img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    mse = calculate_mse(img, img)
    assert mse == 0.0, f"MSE seharusnya 0, bukan {mse}"
    print(f"  MSE  : {mse}  -> LULUS")

    # Test 2: PSNR = inf jika MSE = 0
    print("\n[Test 2] PSNR = inf jika MSE = 0...")
    psnr = calculate_psnr(0.0)
    assert psnr == float('inf'), f"PSNR seharusnya inf, bukan {psnr}"
    print(f"  PSNR : {psnr}  -> LULUS")

    # Test 3: PSNR masuk akal pada noise kecil
    print("\n[Test 3] PSNR pada noise terukur...")
    original = np.full((512, 512, 3), 128, dtype=np.uint8)
    noisy    = np.full((512, 512, 3), 130, dtype=np.uint8)  # noise = 2
    mse_n    = calculate_mse(original, noisy)
    psnr_n   = calculate_psnr(mse_n)
    expected_mse  = 4.0   # (130-128)^2 = 4
    expected_psnr = 20 * np.log10(255 / 2)  # ≈ 42.11 dB
    assert abs(mse_n - expected_mse)  < 1e-8, f"MSE salah: {mse_n}"
    assert abs(psnr_n - expected_psnr) < 1e-5, f"PSNR salah: {psnr_n}"
    print(f"  MSE  : {mse_n:.4f}  (expected {expected_mse:.4f})  -> LULUS")
    print(f"  PSNR : {psnr_n:.4f} dB  (expected {expected_psnr:.4f} dB)  -> LULUS")

    # Test 4: CR dihitung dengan benar
    print("\n[Test 4] CR = ORIGINAL_SIZE / compressed_size...")
    cr = calculate_cr(ORIGINAL_SIZE_BYTES / 5.0)  # compressed = 1/5 original (float)
    assert abs(cr - 5.0) < 1e-8, f"CR seharusnya 5.0, bukan {cr}"
    print(f"  CR   : {cr:.4f}  (expected 5.0)  -> LULUS")

    # Test 5: calculate_metrics mengembalikan semua kunci yang diperlukan
    print("\n[Test 5] calculate_metrics mengembalikan semua kunci...")
    metrics = calculate_metrics(original, noisy, ORIGINAL_SIZE_BYTES // 3,
                                comp_time=0.12, decomp_time=0.08)
    required_keys = {'mse', 'psnr', 'cr', 'compression_time', 'decompression_time'}
    assert set(metrics.keys()) == required_keys, \
        f"Kunci tidak lengkap: {set(metrics.keys())}"
    print(f"  Kunci    : {sorted(metrics.keys())}  -> LULUS")
    print(f"  MSE      : {metrics['mse']:.4f}")
    print(f"  PSNR     : {metrics['psnr']:.4f} dB")
    print(f"  CR       : {metrics['cr']:.4f}")
    print(f"  Comp t   : {metrics['compression_time']:.4f} s")
    print(f"  Decomp t : {metrics['decompression_time']:.4f} s")

    print("\n" + "=" * 50)
    print("Semua unit test Metrics LULUS.")
    print("Fase 3 selesai. Lanjut ke Fase 4: experiment.py")
    print("=" * 50)


if __name__ == "__main__":
    run_tests()