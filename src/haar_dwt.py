"""
Fase 1A — Implementasi DWT Haar 1D dan 2D dari nol menggunakan NumPy.

Tidak menggunakan library DWT apapun (pywavelets, scipy.signal.wavelet, dll).
Konvolusi dilakukan manual dengan np.convolve.

Fungsi yang tersedia:
  dwt1d_haar(signal)            -> (cA, cD)
  idwt1d_haar(cA, cD)           -> signal
  dwt2d_haar(image_2d, level)   -> subbands dict
  idwt2d_haar(subbands, level)  -> image_2d
"""

import numpy as np

# ── Filter Haar ───────────────────────────────────────────────────────────────
# Definisi eksplisit dari koefisien matematis, bukan dari library
HAAR_LO = np.array([1 / np.sqrt(2),  1 / np.sqrt(2)])  # low-pass decomposition
HAAR_HI = np.array([1 / np.sqrt(2), -1 / np.sqrt(2)])  # high-pass decomposition

# Filter rekonstruksi (QMF relation)
HAAR_LO_R = np.array([1 / np.sqrt(2),  1 / np.sqrt(2)])  # low-pass reconstruction
HAAR_HI_R = np.array([-1 / np.sqrt(2), 1 / np.sqrt(2)])  # high-pass reconstruction


# ── DWT 1D ───────────────────────────────────────────────────────────────────

def dwt1d_haar(signal):
    """
    Forward DWT Haar 1D, satu level.

    Parameter:
        signal : np.ndarray, 1D, dtype float

    Return:
        cA : np.ndarray — koefisien approximation (low-pass)
        cD : np.ndarray — koefisien detail (high-pass)
    """
    signal = np.asarray(signal, dtype=float)

    # Padding jika panjang ganjil (zero-padding satu elemen di akhir)
    if len(signal) % 2 != 0:
        signal = np.append(signal, 0.0)

    # Konvolusi + downsampling (ambil elemen genap, index 1, 3, 5, ...)
    # mode='same' agar panjang output sama dengan input sebelum downsampling
    cA = np.convolve(signal, HAAR_LO, mode='full')[1::2]
    cD = np.convolve(signal, HAAR_HI, mode='full')[1::2]

    # Trim ke panjang yang tepat
    n = len(signal) // 2
    return cA[:n], cD[:n]


def idwt1d_haar(cA, cD):
    """
    Inverse DWT Haar 1D, satu level.

    Parameter:
        cA : np.ndarray — koefisien approximation
        cD : np.ndarray — koefisien detail

    Return:
        signal : np.ndarray — rekonstruksi signal
    """
    cA = np.asarray(cA, dtype=float)
    cD = np.asarray(cD, dtype=float)

    n = len(cA)

    # Upsample: letakkan nilai di index genap, nol di index ganjil
    cA_up = np.zeros(2 * n)
    cD_up = np.zeros(2 * n)
    cA_up[0::2] = cA
    cD_up[0::2] = cD

    # Konvolusi dengan filter rekonstruksi
    rec_A = np.convolve(cA_up, HAAR_LO_R, mode='full')
    rec_D = np.convolve(cD_up, HAAR_HI_R, mode='full')

    # Jumlahkan dan trim ke panjang yang benar
    reconstructed = rec_A + rec_D
    return reconstructed[:2 * n]


# ── DWT 2D ───────────────────────────────────────────────────────────────────

def _dwt2d_single_level(image_2d):
    """
    Forward DWT Haar 2D, satu level.
    Menghasilkan 4 subband: LL, LH, HL, HH.

    Parameter:
        image_2d : np.ndarray shape (H, W), dtype float

    Return:
        LL, LH, HL, HH : masing-masing np.ndarray shape (H//2, W//2)
    """
    rows, cols = image_2d.shape

    # Step 1: terapkan DWT 1D pada setiap BARIS
    # Hasil: (cA_rows, cD_rows) masing-masing shape (H, W//2)
    half_cols = cols // 2 if cols % 2 == 0 else (cols + 1) // 2
    cA_rows = np.zeros((rows, half_cols))
    cD_rows = np.zeros((rows, half_cols))

    for i in range(rows):
        cA_rows[i, :], cD_rows[i, :] = dwt1d_haar(image_2d[i, :])

    # Step 2: terapkan DWT 1D pada setiap KOLOM dari cA_rows dan cD_rows
    # Hasil: LL, LH, HL, HH masing-masing shape (H//2, W//2)
    half_rows = rows // 2 if rows % 2 == 0 else (rows + 1) // 2
    LL = np.zeros((half_rows, half_cols))
    LH = np.zeros((half_rows, half_cols))
    HL = np.zeros((half_rows, half_cols))
    HH = np.zeros((half_rows, half_cols))

    for j in range(half_cols):
        LL[:, j], LH[:, j] = dwt1d_haar(cA_rows[:, j])
        HL[:, j], HH[:, j] = dwt1d_haar(cD_rows[:, j])

    return LL, LH, HL, HH


def _idwt2d_single_level(LL, LH, HL, HH):
    """
    Inverse DWT Haar 2D, satu level.

    Parameter:
        LL, LH, HL, HH : np.ndarray shape (H//2, W//2)

    Return:
        image_2d : np.ndarray shape (H, W)
    """
    half_rows, half_cols = LL.shape

    # Step 1: inverse DWT pada setiap KOLOM
    cA_rows = np.zeros((half_rows * 2, half_cols))
    cD_rows = np.zeros((half_rows * 2, half_cols))

    for j in range(half_cols):
        cA_rows[:, j] = idwt1d_haar(LL[:, j], LH[:, j])
        cD_rows[:, j] = idwt1d_haar(HL[:, j], HH[:, j])

    # Step 2: inverse DWT pada setiap BARIS
    full_rows = half_rows * 2
    full_cols = half_cols * 2
    image_2d = np.zeros((full_rows, full_cols))

    for i in range(full_rows):
        image_2d[i, :] = idwt1d_haar(cA_rows[i, :], cD_rows[i, :])

    return image_2d


def dwt2d_haar(image_2d, level=3):
    """
    Forward DWT Haar 2D, multi-level.

    Parameter:
        image_2d : np.ndarray shape (H, W), dtype float atau uint8
        level    : int, jumlah level dekomposisi (default 3)

    Return:
        subbands : dict dengan kunci:
            'LL{level}', 'LH{level}', 'HL{level}', 'HH{level}',
            ..., 'LH1', 'HL1', 'HH1'
    """
    image_2d = np.asarray(image_2d, dtype=float)
    subbands = {}
    current = image_2d

    for lv in range(1, level + 1):
        LL, LH, HL, HH = _dwt2d_single_level(current)
        subbands[f'LH{lv}'] = LH
        subbands[f'HL{lv}'] = HL
        subbands[f'HH{lv}'] = HH
        current = LL  # dekomposisi berlanjut dari LL

    # Simpan subband LL terkecil (level terakhir)
    subbands[f'LL{level}'] = current

    return subbands


def idwt2d_haar(subbands, level=3):
    """
    Inverse DWT Haar 2D, multi-level.

    Parameter:
        subbands : dict hasil dari dwt2d_haar()
        level    : int, jumlah level dekomposisi (harus sama dengan saat forward)

    Return:
        image_2d : np.ndarray shape (H, W), rekonstruksi citra
    """
    # Mulai dari subband LL terkecil
    current = subbands[f'LL{level}'].copy()

    # Rekonstruksi dari level terdalam ke level 1
    for lv in range(level, 0, -1):
        LH = subbands[f'LH{lv}']
        HL = subbands[f'HL{lv}']
        HH = subbands[f'HH{lv}']
        current = _idwt2d_single_level(current, LH, HL, HH)

    return current


# ── Unit Test ─────────────────────────────────────────────────────────────────

def run_tests():
    """
    Validasi perfect reconstruction untuk DWT Haar 1D dan 2D.
    Harus lulus sebelum melanjutkan ke Fase 2.
    """
    print("=" * 50)
    print("UNIT TEST: Haar DWT")
    print("=" * 50)

    # Test 1: Perfect reconstruction 1D
    print("\n[Test 1] Perfect reconstruction 1D...")
    signal = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
    cA, cD = dwt1d_haar(signal)
    rec = idwt1d_haar(cA, cD)
    mse_1d = np.mean((signal - rec[:len(signal)]) ** 2)
    status = "LULUS" if mse_1d < 1e-10 else "GAGAL"
    print(f"  MSE rekonstruksi 1D : {mse_1d:.2e}  ->  {status}")
    assert mse_1d < 1e-10, f"Haar 1D tidak perfect reconstruction (MSE={mse_1d})"

    # Test 2: Perfect reconstruction 1D dengan panjang ganjil
    print("\n[Test 2] Perfect reconstruction 1D (panjang ganjil)...")
    signal_odd = np.array([1, 2, 3, 4, 5], dtype=float)
    cA, cD = dwt1d_haar(signal_odd)
    rec = idwt1d_haar(cA, cD)
    mse_odd = np.mean((signal_odd - rec[:len(signal_odd)]) ** 2)
    status = "LULUS" if mse_odd < 1e-10 else "GAGAL"
    print(f"  MSE rekonstruksi 1D ganjil : {mse_odd:.2e}  ->  {status}")
    assert mse_odd < 1e-10, f"Haar 1D ganjil tidak perfect reconstruction (MSE={mse_odd})"

    # Test 3: Perfect reconstruction 2D
    print("\n[Test 3] Perfect reconstruction 2D (512x512)...")
    np.random.seed(42)
    image_2d = np.random.rand(512, 512) * 255
    subbands = dwt2d_haar(image_2d, level=3)
    rec_2d = idwt2d_haar(subbands, level=3)
    mse_2d = np.mean((image_2d - rec_2d) ** 2)
    status = "LULUS" if mse_2d < 1e-10 else "GAGAL"
    print(f"  MSE rekonstruksi 2D : {mse_2d:.2e}  ->  {status}")
    assert mse_2d < 1e-10, f"Haar 2D tidak perfect reconstruction (MSE={mse_2d})"

    # Test 4: Verifikasi struktur subbands
    print("\n[Test 4] Verifikasi struktur subbands...")
    expected_keys = {'LL3', 'LH3', 'HL3', 'HH3',
                           'LH2', 'HL2', 'HH2',
                           'LH1', 'HL1', 'HH1'}
    assert set(subbands.keys()) == expected_keys, \
        f"Kunci subbands tidak sesuai: {set(subbands.keys())}"
    print(f"  Kunci subbands : {sorted(subbands.keys())}")
    print(f"  Shape LL3      : {subbands['LL3'].shape}  (seharusnya 64x64)")
    print(f"  Shape LH1      : {subbands['LH1'].shape}  (seharusnya 256x256)")
    print("  -> LULUS")

    print("\n" + "=" * 50)
    print("Semua unit test Haar LULUS.")
    print("Fase 1A selesai. Lanjut ke Fase 1B atau Fase 2.")
    print("=" * 50)


if __name__ == "__main__":
    run_tests()