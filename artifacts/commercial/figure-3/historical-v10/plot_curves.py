#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data"
OUT_DIR = ROOT / "redrawn"

FONT_SIZE = 16
LABEL_SIZE = FONT_SIZE + 2
TICK_SIZE = FONT_SIZE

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

PRODUCTS = {
    "Elastic": {
        "summary": BASE / "elastic_event_nll_p99.5_bin1_m30_p30_summary.csv",
        "color": "#1F77B4",
        "threshold": 6.936941208839,
        "marker": "s",
    },
    "Falcon": {
        "summary": BASE / "falcon_event_nll_p99.5_bin1_m30_p30_summary.csv",
        "color": "#D95F02",
        "threshold": 4.924742305279,
        "marker": "^",
    },
    "Kaspersky": {
        "summary": BASE / "kaspersky_event_nll_p99.5_bin1_m30_p30_summary.csv",
        "color": "#1B9E77",
        "threshold": 8.214155449867,
        "marker": "o",
    },
}


def load_summary(path: Path) -> tuple[list[float], list[float], list[float], list[float]]:
    xs: list[float] = []
    meds: list[float] = []
    q1s: list[float] = []
    q3s: list[float] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["median"] == "":
                continue
            xs.append(float(row["relative_time_bin"]))
            meds.append(float(row["median"]))
            q1s.append(float(row["q1"]))
            q3s.append(float(row["q3"]))
    return xs, meds, q1s, q3s


def add_group(ax, handles, names: list[str], x: float, y: float) -> None:
    legend = ax.legend(
        handles=[handles[name] for name in names],
        loc="upper left",
        bbox_to_anchor=(x, y),
        frameon=False,
        fontsize=15,
        handlelength=2.35,
        borderaxespad=0.0,
        labelspacing=0.42,
    )
    ax.add_artist(legend)


def main() -> int:
    fig, ax = plt.subplots(figsize=(16.5, 6.5), dpi=300)
    handles = {}

    for product, meta in PRODUCTS.items():
        xs, meds, q1s, q3s = load_summary(meta["summary"])
        (line,) = ax.plot(
            xs,
            meds,
            color=meta["color"],
            linewidth=2.45,
            marker=meta["marker"],
            markersize=7.2,
            markevery=2,
            markerfacecolor=meta["color"],
            markeredgecolor=meta["color"],
            markeredgewidth=0.8,
            label=f"{product} median",
        )
        ax.fill_between(xs, q1s, q3s, color=meta["color"], alpha=0.10, linewidth=0)
        threshold = ax.axhline(
            meta["threshold"],
            color=meta["color"],
            linestyle="--",
            linewidth=1.7,
            alpha=0.95,
            label=f"{product} threshold ({meta['threshold']:.2f})",
        )
        handles[f"{product} median"] = line
        handles[f"{product} threshold ({meta['threshold']:.2f})"] = threshold

    handles["Attack end"] = ax.axvline(
        0,
        color="#222222",
        linestyle=":",
        linewidth=1.8,
        label="Attack end",
    )
    handles["IQR"] = Patch(facecolor="#94A3B8", alpha=0.18, edgecolor="none", label="IQR")

    ax.set_xlim(-30, 30)
    ax.set_ylim(bottom=2)
    ax.set_xlabel("Time relative to attack end (s)", fontsize=LABEL_SIZE, fontweight="bold")
    ax.set_ylabel("p99.5 Event NLL per 1-s Bin", fontsize=LABEL_SIZE, fontweight="bold")
    ax.tick_params(axis="both", labelsize=TICK_SIZE, width=1.2)
    ax.yaxis.grid(True, linestyle="--", linewidth=1.0, color="gray", alpha=0.6)
    ax.xaxis.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.8)
        spine.set_color("black")

    # Keep the first two v4b groups in place.
    add_group(ax, handles, ["Elastic median", "Falcon median"], 0.105, 0.985)
    add_group(ax, handles, ["Kaspersky median", "IQR"], 0.285, 0.985)

    # Move only the two red-marked v4b groups into the yellow target areas.
    add_group(ax, handles, ["Elastic threshold (6.94)", "Falcon threshold (4.92)"], 0.565, 0.975)
    add_group(ax, handles, ["Kaspersky threshold (8.21)", "Attack end"], 0.775, 0.975)

    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            OUT_DIR / f"combined_three_edr_event_p995_median_lines_detailed_sample_style_v10_axis_renamed_from_v9.{suffix}",
            bbox_inches="tight",
        )
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
