#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output"

PRODUCTS = {
    "elastic": DATA_DIR / "elastic_event_nll_p99.5_bin1_m30_p30_matrix.csv",
    "falcon": DATA_DIR / "falcon_event_nll_p99.5_bin1_m30_p30_matrix.csv",
    "kaspersky": DATA_DIR / "kaspersky_event_nll_p99.5_bin1_m30_p30_matrix.csv",
}

FONT_SIZE = 12
LABEL_SIZE = FONT_SIZE + 2

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": FONT_SIZE,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
    }
)


def load_matrix(path: Path) -> tuple[list[float], np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    xs = [float(v) for v in rows[0][1:]]
    values = []
    for row in rows[1:]:
        values.append([math.nan if cell == "" else float(cell) for cell in row[1:]])
    return xs, np.array(values, dtype=float)


def main() -> int:
    matrices = {}
    finite_values: list[float] = []
    for product, path in PRODUCTS.items():
        xs, matrix = load_matrix(path)
        keep = [idx for idx, x in enumerate(xs) if -20 <= x <= 20]
        clipped_xs = [xs[idx] for idx in keep]
        clipped_matrix = matrix[:, keep]
        matrices[product] = (clipped_xs, clipped_matrix)
        finite_values.extend(clipped_matrix[np.isfinite(clipped_matrix)].tolist())

    vmin = min(finite_values)
    vmax = float(np.percentile(finite_values, 98))
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#F3F4F6")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for product, (xs, matrix) in matrices.items():
        sample_count = matrix.shape[0]
        fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=300)
        image = ax.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            origin="lower",
            extent=[min(xs) - 0.5, max(xs) + 0.5, 0.5, sample_count + 0.5],
        )
        ax.set_xlim(-20, 20)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xlabel("Relative time to attack end (s)", fontsize=LABEL_SIZE, fontweight="bold")
        ax.set_ylabel("Sample index", fontsize=LABEL_SIZE, fontweight="bold")
        sample_numbers = [1] + list(range(5, sample_count + 1, 5))
        if sample_numbers[-1] != sample_count:
            sample_numbers.append(sample_count)
        ax.set_yticks(sample_numbers)
        ax.set_yticklabels([str(n) for n in sample_numbers], fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", labelsize=FONT_SIZE, width=1.2)
        ax.tick_params(axis="y", labelsize=10, width=1.2)
        ax.yaxis.grid(False)
        ax.xaxis.grid(False)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(1.4)

        cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("p99.5 event NLL per 1s bin", fontsize=LABEL_SIZE, fontweight="bold")
        cbar.ax.tick_params(labelsize=10, width=1.2)
        for label in cbar.ax.get_yticklabels():
            label.set_fontweight("bold")

        plt.tight_layout()
        fig.savefig(OUT_DIR / f"{product}_event_p995_heatmap_m20_p20_v7.png", dpi=300)
        fig.savefig(OUT_DIR / f"{product}_event_p995_heatmap_m20_p20_v7.pdf", dpi=300)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
