"""
Fase 1B — Implementasi DWT Daubechies-4 1D dan 2D dari nol menggunakan NumPy.

Tidak menggunakan library DWT apapun (pywavelets, scipy.signal.wavelet, dll).
Koefisien filter ditulis eksplisit dari definisi matematis Daubechies-4.
Boundary handling menggunakan periodic extension (circular).

Formula yang digunakan:
  Forward: cA[n] = sum_{k=0}^{3} lo_d[k] * x[(2n + 2 - k) mod N]
  Inverse: x[(2n - 1 + k) mod N] += cA[n]*lo_r[k] + cD[n]*hi_r[k]

Fungsi yang tersedia:
  dwt1d_db4(signal)            -> (cA, cD)
  idwt1d_db4(cA, cD)           -> signal
  dwt2d_db4(image_2d, level)   -> subbands dict
  idwt2d_db4(subbands, level)  -> image_2d
"""

import numpy as np

# ── Filter Daubechies-4 ───────────────────────────────────────────────────────
# Koefisien ditulis eksplisit dari definisi matematis.
# Urutan: [h0, h1, h2, h3] dengan vanishing moments = 2, filter length = 4.

DB4_LO_D = np.array([
    -0.12940952255126037,   # h0
     0.22414386804201340,   # h1
     0.83651630373780790,   # h2
     0.48296291314453416,   # h3
])  # low-pass decomposition filter

DB4_HI_D = np.array([
    -0.48296291314453416,   # g0
     0.83651630373780790,   # g1
    -0.22414386804201340,   # g2
    -0.12940952255126037,   # g3
])  # high-pass decomposition filter (QMF dari DB4_LO_D)

DB4_LO_R = np.array([
     0.48296291314453416,   # reconstruction lo
     0.83651630373780790,
     0.22414386804201340,
    -0.12940952255126037,
])  # low-pass reconstruction filter

DB4_HI_R = np.array([
    -0.12940952255126037,   # reconstruction hi
    -0.22414386804201340,
     0.83651630373780790,
    -0.48296291314453416,
])  # high-pass reconstruction filter

_L = len(DB4_LO_D)  # panjang filter = 4
_K = np.arange(_L)  # array [0, 1, 2, 3] untuk vektorisasi


# ── DWT 1D ───────────────────────────────────────────────────────────────────

def dwt1d_db4(signal):
    """
    Forward DWT Daubechies-4 1D, satu level.
    Menggunakan periodic extension sebagai boundary condition.

    Formula: cA[n] = sum_{k=0}^{3} lo_d[k] * x[(2n + 2 - k) mod N]

    Parameter:
        signal : np.ndarray, 1D, dtype float

    Return:
        cA : np.ndarray — koefisien approximation (low-pass)
        cD : np.ndarray — koefisien detail (high-pass)
    """
    signal = np.asarray(signal, dtype=float)
    N = len(signal)

    # Padding jika panjang ganjil: replikasi elemen terakhir
    if N % 2 != 0:
        signal = np.append(signal, signal[-1])
        N += 1

    M = N // 2  # panjang output

    # Bangun index matrix (M x L) secara vektorisasi
    # idx[n, k] = (2n + 2 - k) mod N
    n_idx = np.arange(M) * 2          # shape (M,): [0, 2, 4, ..., N-2]
    idx_mat = (n_idx[:, None] + 2 - _K[None, :]) % N  # shape (M, L)

    # Ambil elemen signal sesuai index, kalikan dengan filter
    x_mat = signal[idx_mat]  # shape (M, L)
    cA = x_mat @ DB4_LO_D   # shape (M,)
    cD = x_mat @ DB4_HI_D   # shape (M,)

    return cA, cD


def idwt1d_db4(cA, cD, original_length=None):
    """
    Inverse DWT Daubechies-4 1D, satu level.
    Menggunakan periodic extension sebagai boundary condition.

    Formula: x[(2n - 1 + k) mod N] += cA[n]*lo_r[k] + cD[n]*hi_r[k]

    Parameter:
        cA              : np.ndarray — koefisien approximation
        cD              : np.ndarray — koefisien detail
        original_length : int atau None — panjang signal asli sebelum forward DWT

    Return:
        signal : np.ndarray — rekonstruksi signal
    """
    cA = np.asarray(cA, dtype=float)
    cD = np.asarray(cD, dtype=float)
    M = len(cA)
    N = 2 * M

    if original_length is None:
        original_length = N

    # Bangun index matrix (M x L)
    # idx[n, k] = (2n - 1 + k) mod N
    n_idx = np.arange(M) * 2          # shape (M,)
    idx_mat = (n_idx[:, None] - 1 + _K[None, :]) % N  # shape (M, L)

    # Hitung kontribusi setiap (n, k): shape (M, L)
    contrib = (cA[:, None] * DB4_LO_R[None, :]
             + cD[:, None] * DB4_HI_R[None, :])

    # Akumulasi ke array rekonstruksi
    rec = np.zeros(N)
    np.add.at(rec, idx_mat, contrib)

    return rec[:original_length]


# ── DWT 2D ───────────────────────────────────────────────────────────────────

def _dwt2d_single_level(image_2d):
    """
    Forward DWT Db4 2D, satu level.

    Parameter:
        image_2d : np.ndarray shape (H, W), dtype float

    Return:
        LL, LH, HL, HH : masing-masing np.ndarray shape (H//2, W//2)
    """
    rows, cols = image_2d.shape

    half_cols = cols // 2 if cols % 2 == 0 else (cols + 1) // 2
    half_rows = rows // 2 if rows % 2 == 0 else (rows + 1) // 2

    # Step 1: DWT 1D pada setiap BARIS -> (cA_rows, cD_rows)
    cA_rows = np.zeros((rows, half_cols))
    cD_rows = np.zeros((rows, half_cols))
    for i in range(rows):
        cA_rows[i, :], cD_rows[i, :] = dwt1d_db4(image_2d[i, :])

    # Step 2: DWT 1D pada setiap KOLOM dari cA_rows dan cD_rows
    LL = np.zeros((half_rows, half_cols))
    LH = np.zeros((half_rows, half_cols))
    HL = np.zeros((half_rows, half_cols))
    HH = np.zeros((half_rows, half_cols))
    for j in range(half_cols):
        LL[:, j], LH[:, j] = dwt1d_db4(cA_rows[:, j])
        HL[:, j], HH[:, j] = dwt1d_db4(cD_rows[:, j])

    return LL, LH, HL, HH


def _idwt2d_single_level(LL, LH, HL, HH, orig_rows, orig_cols):
    """
    Inverse DWT Db4 2D, satu level.

    Parameter:
        LL, LH, HL, HH : np.ndarray shape (H//2, W//2)
        orig_rows       : int — tinggi citra sebelum forward DWT level ini
        orig_cols       : int — lebar citra sebelum forward DWT level ini

    Return:
        image_2d : np.ndarray shape (orig_rows, orig_cols)
    """
    half_rows, half_cols = LL.shape

    # Step 1: inverse DWT pada setiap KOLOM
    cA_rows = np.zeros((orig_rows, half_cols))
    cD_rows = np.zeros((orig_rows, half_cols))
    for j in range(half_cols):
        cA_rows[:, j] = idwt1d_db4(LL[:, j], LH[:, j], orig_rows)
        cD_rows[:, j] = idwt1d_db4(HL[:, j], HH[:, j], orig_rows)

    # Step 2: inverse DWT pada setiap BARIS
    image_2d = np.zeros((orig_rows, orig_cols))
    for i in range(orig_rows):
        image_2d[i, :] = idwt1d_db4(cA_rows[i, :], cD_rows[i, :], orig_cols)

    return image_2d


def dwt2d_db4(image_2d, level=3):
    """
    Forward DWT Daubechies-4 2D, multi-level.

    Parameter:
        image_2d : np.ndarray shape (H, W), dtype float atau uint8
        level    : int, jumlah level dekomposisi (default 3)

    Return:
        subbands : dict dengan kunci:
            'LL{level}', 'LH{level}', 'HL{level}', 'HH{level}',
            ..., 'LH1', 'HL1', 'HH1', '_shapes'
    """
    image_2d = np.asarray(image_2d, dtype=float)
    subbands = {}
    shapes = []   # simpan shape sebelum tiap dekomposisi untuk inverse
    current = image_2d

    for lv in range(1, level + 1):
        shapes.append(current.shape)
        LL, LH, HL, HH = _dwt2d_single_level(current)
        subbands[f'LH{lv}'] = LH
        subbands[f'HL{lv}'] = HL
        subbands[f'HH{lv}'] = HH
        current = LL

    subbands[f'LL{level}'] = current
    subbands['_shapes'] = shapes  # metadata untuk rekonstruksi

    return subbands


def idwt2d_db4(subbands, level=3):
    """
    Inverse DWT Daubechies-4 2D, multi-level.

    Parameter:
        subbands : dict hasil dari dwt2d_db4()
        level    : int, jumlah level dekomposisi

    Return:
        image_2d : np.ndarray shape (H, W), rekonstruksi citra
    """
    shapes = subbands['_shapes']
    current = subbands[f'LL{level}'].copy()

    for lv in range(level, 0, -1):
        LH = subbands[f'LH{lv}']
        HL = subbands[f'HL{lv}']
        HH = subbands[f'HH{lv}']
        orig_rows, orig_cols = shapes[lv - 1]
        current = _idwt2d_single_level(current, LH, HL, HH, orig_rows, orig_cols)

    return current


# ── Unit Test ─────────────────────────────────────────────────────────────────

def run_tests():
    """
    Validasi perfect reconstruction untuk DWT Db4 1D dan 2D.
    Harus lulus sebelum melanjutkan ke Fase 2.
    """
    print("=" * 50)
    print("UNIT TEST: Daubechies-4 DWT")
    print("=" * 50)

    # Test 1: Perfect reconstruction 1D
    print("\n[Test 1] Perfect reconstruction 1D...")
    signal = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
    cA, cD = dwt1d_db4(signal)
    rec = idwt1d_db4(cA, cD, original_length=len(signal))
    mse_1d = np.mean((signal - rec) ** 2)
    status = "LULUS" if mse_1d < 1e-8 else "GAGAL"
    print(f"  MSE rekonstruksi 1D : {mse_1d:.2e}  ->  {status}")
    assert mse_1d < 1e-8, f"Db4 1D tidak perfect reconstruction (MSE={mse_1d})"

    # Test 2: Perfect reconstruction 1D panjang ganjil
    print("\n[Test 2] Perfect reconstruction 1D (panjang ganjil)...")
    signal_odd = np.array([3, 1, 4, 1, 5, 9, 2], dtype=float)
    cA, cD = dwt1d_db4(signal_odd)
    rec = idwt1d_db4(cA, cD, original_length=len(signal_odd))
    mse_odd = np.mean((signal_odd - rec) ** 2)
    status = "LULUS" if mse_odd < 1e-8 else "GAGAL"
    print(f"  MSE rekonstruksi 1D ganjil : {mse_odd:.2e}  ->  {status}")
    assert mse_odd < 1e-8, f"Db4 1D ganjil tidak perfect reconstruction (MSE={mse_odd})"

    # Test 3: Perfect reconstruction 2D
    print("\n[Test 3] Perfect reconstruction 2D (512x512)...")
    np.random.seed(42)
    image_2d = np.random.rand(512, 512) * 255
    subbands = dwt2d_db4(image_2d, level=3)
    rec_2d = idwt2d_db4(subbands, level=3)
    mse_2d = np.mean((image_2d - rec_2d) ** 2)
    status = "LULUS" if mse_2d < 1e-8 else "GAGAL"
    print(f"  MSE rekonstruksi 2D : {mse_2d:.2e}  ->  {status}")
    assert mse_2d < 1e-8, f"Db4 2D tidak perfect reconstruction (MSE={mse_2d})"

    # Test 4: Verifikasi struktur subbands
    print("\n[Test 4] Verifikasi struktur subbands...")
    expected_keys = {'LL3', 'LH3', 'HL3', 'HH3',
                           'LH2', 'HL2', 'HH2',
                           'LH1', 'HL1', 'HH1', '_shapes'}
    assert set(subbands.keys()) == expected_keys, \
        f"Kunci subbands tidak sesuai: {set(subbands.keys())}"
    visible = [k for k in sorted(subbands.keys()) if k != '_shapes']
    print(f"  Kunci subbands : {visible}")
    print(f"  Shape LL3      : {subbands['LL3'].shape}  (seharusnya 64x64)")
    print(f"  Shape LH1      : {subbands['LH1'].shape}  (seharusnya 256x256)")
    print("  -> LULUS")

    # Test 5: Properti orthonormality filter
    print("\n[Test 5] Verifikasi properti filter Db4...")
    norm_lo = np.sum(DB4_LO_D ** 2)
    norm_hi = np.sum(DB4_HI_D ** 2)
    assert abs(norm_lo - 1.0) < 1e-10, f"Norm DB4_LO_D tidak 1: {norm_lo}"
    assert abs(norm_hi - 1.0) < 1e-10, f"Norm DB4_HI_D tidak 1: {norm_hi}"
    print(f"  Norm DB4_LO_D : {norm_lo:.10f}  (seharusnya 1.0)  -> LULUS")
    print(f"  Norm DB4_HI_D : {norm_hi:.10f}  (seharusnya 1.0)  -> LULUS")

    print("\n" + "=" * 50)
    print("Semua unit test Db4 LULUS.")
    print("Fase 1B selesai. Lanjut ke Fase 2.")
    print("=" * 50)


if __name__ == "__main__":
    run_tests()