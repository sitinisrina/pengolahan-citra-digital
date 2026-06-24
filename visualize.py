"""
Fase 5 — Visualisasi dan analisis hasil eksperimen dari results.csv.

Plot yang dihasilkan:
  [5.1] PSNR vs CR per kategori          -> results/figures/psnr_vs_cr.png
  [5.3] MSE vs CR per kategori           -> results/figures/mse_vs_cr.png
  [5.4] Waktu kompresi per metode        -> results/figures/compression_time.png
  [5.5] Tabel ringkasan rata-rata        -> results/figures/summary_table.png
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

# ── Path ──────────────────────────────────────────────────────────────────────
RESULTS_CSV  = os.path.join('results', 'data', 'results.csv')
FIGURES_DIR  = os.path.join('results', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(RESULTS_CSV)

# Label rapi untuk setiap metode + parameter
def make_label(row):
    if row['method'] == 'jpeg':
        return f"JPEG q{row['parameter'][1:]}"
    wtype = 'Haar' if 'haar' in row['method'] else 'Db4'
    return f"{wtype} {row['parameter']}"

df['label'] = df.apply(make_label, axis=1)

# ── Palet warna per metode ────────────────────────────────────────────────────
# Haar: biru (3 shade), Db4: hijau (3 shade), JPEG: merah-oranye (5 shade)
COLORS = {
    'wavelet_haar_p70': '#1565C0',
    'wavelet_haar_p80': '#1E88E5',
    'wavelet_haar_p90': '#90CAF9',
    'wavelet_db4_p70':  '#2E7D32',
    'wavelet_db4_p80':  '#43A047',
    'wavelet_db4_p90':  '#A5D6A7',
    'jpeg_q10':         '#B71C1C',
    'jpeg_q30':         '#E53935',
    'jpeg_q50':         '#FB8C00',
    'jpeg_q70':         '#FDD835',
    'jpeg_q90':         '#F9A825',
}
MARKERS = {
    'wavelet_haar': 'o',
    'wavelet_db4':  's',
    'jpeg':         '^',
}

def get_color(method, parameter):
    return COLORS.get(f'{method}_{parameter}', '#888888')

def get_marker(method):
    return MARKERS.get(method, 'o')

CATEGORY_LABELS = {
    'natural': 'Foto Alami',
    'mri':     'MRI Otak',
    'graphic': 'Citra Grafis / Dokumen',
}

# ── [5.1] PSNR vs CR ─────────────────────────────────────────────────────────

def plot_psnr_vs_cr():
    categories = ['natural', 'mri', 'graphic']
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    fig.suptitle('PSNR vs Compression Ratio per Kategori Citra',
                 fontsize=14, fontweight='bold', y=1.01)

    for ax, cat in zip(axes, categories):
        sub = df[df['category'] == cat].copy()
        sub = sub[sub['psnr'] < 200]  # filter inf

        for method in ['wavelet_haar', 'wavelet_db4', 'jpeg']:
            for param in sub[sub['method'] == method]['parameter'].unique():
                pts = sub[(sub['method'] == method) & (sub['parameter'] == param)]
                if pts.empty:
                    continue
                # Rata-rata per titik (beberapa citra per kategori)
                mean_cr   = pts['cr'].mean()
                mean_psnr = pts['psnr'].mean()
                color  = get_color(method, param)
                marker = get_marker(method)
                wtype  = 'Haar' if 'haar' in method else ('Db4' if 'db4' in method else 'JPEG')
                lbl    = f"{wtype} {param}" if method != 'jpeg' else f"JPEG {param}"
                ax.scatter(mean_cr, mean_psnr, color=color, marker=marker,
                           s=90, zorder=5, label=lbl, edgecolors='white', linewidths=0.5)

        ax.set_title(CATEGORY_LABELS[cat], fontsize=11, fontweight='bold')
        ax.set_xlabel('Compression Ratio (CR)', fontsize=10)
        ax.set_ylabel('PSNR (dB)', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.tick_params(labelsize=9)

    # Legend bersama di luar
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1565C0', markersize=8, label='Haar p70'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1E88E5', markersize=8, label='Haar p80'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#90CAF9', markersize=8, label='Haar p90'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#2E7D32', markersize=8, label='Db4 p70'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#43A047', markersize=8, label='Db4 p80'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#A5D6A7', markersize=8, label='Db4 p90'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#B71C1C', markersize=8, label='JPEG q10'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#E53935', markersize=8, label='JPEG q30'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#FB8C00', markersize=8, label='JPEG q50'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#FDD835', markersize=8, label='JPEG q70'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#F9A825', markersize=8, label='JPEG q90'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=6,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.12), frameon=True)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'psnr_vs_cr.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ── [5.3] MSE vs CR ──────────────────────────────────────────────────────────

def plot_mse_vs_cr():
    categories = ['natural', 'mri', 'graphic']
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    fig.suptitle('MSE vs Compression Ratio per Kategori Citra',
                 fontsize=14, fontweight='bold', y=1.01)

    for ax, cat in zip(axes, categories):
        sub = df[df['category'] == cat].copy()

        for method in ['wavelet_haar', 'wavelet_db4', 'jpeg']:
            for param in sub[sub['method'] == method]['parameter'].unique():
                pts = sub[(sub['method'] == method) & (sub['parameter'] == param)]
                if pts.empty:
                    continue
                mean_cr  = pts['cr'].mean()
                mean_mse = pts['mse'].mean()
                color  = get_color(method, param)
                marker = get_marker(method)
                ax.scatter(mean_cr, mean_mse, color=color, marker=marker,
                           s=90, zorder=5, edgecolors='white', linewidths=0.5)

        ax.set_title(CATEGORY_LABELS[cat], fontsize=11, fontweight='bold')
        ax.set_xlabel('Compression Ratio (CR)', fontsize=10)
        ax.set_ylabel('MSE', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.tick_params(labelsize=9)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#1E88E5', markersize=8, label='Haar'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#43A047', markersize=8, label='Db4'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='#E53935', markersize=8, label='JPEG'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
               fontsize=9, bbox_to_anchor=(0.5, -0.08), frameon=True)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'mse_vs_cr.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ── [5.4] Waktu kompresi per metode ──────────────────────────────────────────

def plot_compression_time():
    # Rata-rata waktu per method+parameter
    grp = df.groupby(['method', 'parameter'])['compression_time'].mean().reset_index()
    grp['label'] = grp.apply(
        lambda r: f"JPEG q{r['parameter'][1:]}" if r['method'] == 'jpeg'
                  else f"{'Haar' if 'haar' in r['method'] else 'Db4'} {r['parameter']}",
        axis=1
    )
    grp = grp.sort_values(['method', 'parameter'])

    colors_bar = [get_color(r['method'], r['parameter']) for _, r in grp.iterrows()]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(grp)), grp['compression_time'] * 1000,
                  color=colors_bar, edgecolor='white', linewidth=0.8, width=0.65)

    # Label nilai di atas bar
    for bar, val in zip(bars, grp['compression_time'] * 1000):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8.5)

    ax.set_xticks(range(len(grp)))
    ax.set_xticklabels(grp['label'], rotation=35, ha='right', fontsize=9)
    ax.set_ylabel('Waktu Kompresi Rata-rata (ms)', fontsize=11)
    ax.set_title('Perbandingan Waktu Kompresi per Metode', fontsize=13, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.set_ylim(0, grp['compression_time'].max() * 1200)

    # Anotasi grup — ikuti urutan sort aktual (jpeg, wavelet_db4, wavelet_haar)
    methods_sorted = grp['method'].tolist()
    group_ranges = {}
    for i, m in enumerate(methods_sorted):
        group_ranges.setdefault(m, []).append(i)

    group_meta = {
        'jpeg':         ('JPEG', '#B71C1C'),
        'wavelet_db4':  ('Db4',  '#2E7D32'),
        'wavelet_haar': ('Haar', '#1565C0'),
    }
    bg_colors = {'jpeg': '#E53935', 'wavelet_db4': '#2E7D32', 'wavelet_haar': '#1565C0'}

    for method, indices in group_ranges.items():
        lo = min(indices) - 0.5
        hi = max(indices) + 0.5
        label, color = group_meta[method]
        ax.axvspan(lo, hi, alpha=0.05, color=bg_colors[method])
        mid = (lo + hi) / 2
        ax.text(mid, ax.get_ylim()[1] * 0.94, label,
                ha='center', fontsize=9, color=color, fontweight='bold')

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'compression_time.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ── [5.5] Tabel ringkasan ─────────────────────────────────────────────────────

def plot_summary_table():
    # Rata-rata per method + parameter + category
    grp = df[df['psnr'] < 200].groupby(
        ['category', 'method', 'parameter']
    )[['cr', 'psnr', 'mse', 'compression_time']].mean().round(3).reset_index()

    grp['Metode'] = grp.apply(
        lambda r: f"JPEG q{r['parameter'][1:]}" if r['method'] == 'jpeg'
                  else f"{'Haar' if 'haar' in r['method'] else 'Db4'} {r['parameter']}",
        axis=1
    )
    grp['comp_ms'] = (grp['compression_time'] * 1000).round(1)

    categories = ['natural', 'mri', 'graphic']
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle('Ringkasan Rata-rata Metrik per Kategori Citra',
                 fontsize=14, fontweight='bold', y=1.01)

    for ax, cat in zip(axes, categories):
        sub = grp[grp['category'] == cat][['Metode', 'cr', 'psnr', 'mse', 'comp_ms']]
        sub = sub.sort_values('method' if 'method' in sub.columns else 'Metode')
        sub.columns = ['Metode', 'CR', 'PSNR (dB)', 'MSE', 't_comp (ms)']

        ax.axis('off')
        tbl = ax.table(
            cellText=sub.values,
            colLabels=sub.columns,
            loc='center',
            cellLoc='center'
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.5)
        tbl.scale(1, 1.55)

        # Warna header
        for j in range(len(sub.columns)):
            tbl[0, j].set_facecolor('#1A237E')
            tbl[0, j].set_text_props(color='white', fontweight='bold')

        # Warna baris alternating
        for i in range(1, len(sub) + 1):
            for j in range(len(sub.columns)):
                if i % 2 == 0:
                    tbl[i, j].set_facecolor('#EEF2FF')

        ax.set_title(CATEGORY_LABELS[cat], fontsize=11, fontweight='bold', pad=12)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'summary_table.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ── [BONUS] PSNR vs CR dengan garis per kategori ─────────────────────────────
# Plot tambahan: semua kategori dalam 1 figure, wavelet vs JPEG secara jelas

def plot_psnr_vs_cr_combined():
    """Plot PSNR vs CR dengan semua kategori dijadikan 1 panel per metode besar."""
    method_groups = {
        'Haar Wavelet':  [('wavelet_haar', p) for p in ['p70', 'p80', 'p90']],
        'Db4 Wavelet':   [('wavelet_db4',  p) for p in ['p70', 'p80', 'p90']],
        'JPEG':          [('jpeg',          q) for q in ['q10', 'q30', 'q50', 'q70', 'q90']],
    }
    cat_colors = {'natural': '#1976D2', 'mri': '#388E3C', 'graphic': '#F57C00'}
    cat_markers = {'natural': 'o', 'mri': 's', 'graphic': '^'}

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), sharey=False)
    fig.suptitle('PSNR vs CR: Wavelet Haar / Db4 / JPEG per Kategori',
                 fontsize=13, fontweight='bold', y=1.01)

    for ax, (grp_name, conditions) in zip(axes, method_groups.items()):
        for cat in ['natural', 'mri', 'graphic']:
            xs, ys = [], []
            for method, param in conditions:
                pts = df[(df['category'] == cat) &
                         (df['method'] == method) &
                         (df['parameter'] == param) &
                         (df['psnr'] < 200)]
                if pts.empty:
                    continue
                xs.append(pts['cr'].mean())
                ys.append(pts['psnr'].mean())
            if xs:
                ax.plot(xs, ys,
                        color=cat_colors[cat],
                        marker=cat_markers[cat],
                        markersize=7, linewidth=1.6,
                        label=CATEGORY_LABELS[cat])

        ax.set_title(grp_name, fontsize=11, fontweight='bold')
        ax.set_xlabel('Compression Ratio (CR)', fontsize=10)
        ax.set_ylabel('PSNR (dB)', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.tick_params(labelsize=9)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, 'psnr_vs_cr_combined.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 50)
    print("FASE 5 — Visualisasi Hasil Eksperimen")
    print("=" * 50)
    print(f"\nData loaded: {len(df)} baris dari {RESULTS_CSV}")
    print(f"Kategori   : {df['category'].unique().tolist()}")
    print(f"Metode     : {df['method'].unique().tolist()}")
    print()

    print("[5.1] Plot PSNR vs CR per kategori...")
    plot_psnr_vs_cr()

    print("[5.3] Plot MSE vs CR per kategori...")
    plot_mse_vs_cr()

    print("[5.4] Plot waktu kompresi...")
    plot_compression_time()

    print("[5.5] Tabel ringkasan...")
    plot_summary_table()

    print("[+]   Plot PSNR vs CR combined (bonus)...")
    plot_psnr_vs_cr_combined()

    print()
    print("=" * 50)
    print(f"Semua plot tersimpan di: {FIGURES_DIR}/")
    print("Fase 5 selesai.")
    print("=" * 50)