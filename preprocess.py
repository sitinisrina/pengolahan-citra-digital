"""
Yang dilakukan:
  1. Load setiap citra dari data/raw/ (mendukung PNG dan TIFF)
  2. Konversi ke mode RGB
  3. Resize ke 512x512 menggunakan filter LANCZOS
  4. Simpan ke data/preprocessed/ sebagai PNG (lossless ground truth)
  5. Verifikasi shape dan dtype setiap output
"""

from PIL import Image
import numpy as np
import os
import sys

# ── Konfigurasi ───────────────────────────────────────────────────────────────
INPUT_DIR  = "data/raw/"
OUTPUT_DIR = "data/preprocessed/"
TARGET_SIZE = (512, 512)

# Ekstensi yang didukung
SUPPORTED_EXT = {".png", ".tiff", ".tif"}

# ── Validasi folder ───────────────────────────────────────────────────────────
if not os.path.isdir(INPUT_DIR):
    print(f"[ERROR] Folder '{INPUT_DIR}' tidak ditemukan.")
    print("        Pastikan kamu menjalankan script ini dari root folder proyek.")
    sys.exit(1)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Proses setiap citra ───────────────────────────────────────────────────────
files = sorted([
    f for f in os.listdir(INPUT_DIR)
    if os.path.splitext(f)[1].lower() in SUPPORTED_EXT
])

if not files:
    print(f"[ERROR] Tidak ada file PNG/TIFF di '{INPUT_DIR}'.")
    sys.exit(1)

print(f"Ditemukan {len(files)} citra. Memulai preprocessing...\n")
print(f"{'No.':<5} {'File Input':<30} {'Output':<30} {'Shape':<15} {'dtype'}")
print("-" * 85)

errors = []

for i, fname in enumerate(files, start=1):
    input_path = os.path.join(INPUT_DIR, fname)
    out_name   = os.path.splitext(fname)[0] + ".png"
    output_path = os.path.join(OUTPUT_DIR, out_name)

    try:
        # Load dan konversi ke RGB
        img = Image.open(input_path)

        original_mode = img.mode
        img = img.convert("RGB")

        # Resize ke 512x512
        img = img.resize(TARGET_SIZE, Image.LANCZOS)

        # Simpan sebagai PNG lossless
        img.save(output_path, format="PNG")

        # Verifikasi
        arr = np.array(img)
        shape_str = str(arr.shape)
        dtype_str = str(arr.dtype)

        # Flag jika ada yang tidak sesuai ekspektasi
        flag = ""
        if arr.shape != (512, 512, 3):
            flag = "  <- [PERIKSA] shape tidak sesuai!"
        if arr.dtype != np.uint8:
            flag = "  <- [PERIKSA] dtype tidak uint8!"

        print(f"{i:<5} {fname:<30} {out_name:<30} {shape_str:<15} {dtype_str}{flag}")

    except Exception as e:
        print(f"{i:<5} {fname:<30} {'GAGAL':<30} --              --")
        errors.append((fname, str(e)))

# ── Ringkasan ─────────────────────────────────────────────────────────────────
print("-" * 85)
print(f"\nSelesai: {len(files) - len(errors)} berhasil, {len(errors)} gagal.")

if errors:
    print("\n[DAFTAR ERROR]")
    for fname, msg in errors:
        print(f"  {fname}: {msg}")
    sys.exit(1)
else:
    print(f"Semua citra tersimpan di '{OUTPUT_DIR}'.")
    print("Preprocessing selesai. Lanjut ke Fase 1.")