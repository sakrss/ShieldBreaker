#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parent

DEFAULT_INPUTS = {
    "Elastic": ROOT / "data/elastic.csv",
    "Falcon": ROOT / "data/falcon.csv",
    "Kaspersky": ROOT / "data/kaspersky.csv",
}

DEFAULT_OUTPUTS = {
    "Elastic": "figure_elastic_colorhunt_top10_window_max_nll.png",
    "Falcon": "figure_falcon_colorhunt_top10_window_max_nll.png",
    "Kaspersky": "figure_kaspersky_colorhunt_top10_window_max_nll.png",
}

CONDITIONS = ["Baseline", "Benign", "Malicious"]
PALETTE = {
    "Baseline": "#FFF9D2",
    "Benign": "#FFEBCC",
    "Malicious": "#BFDDF0",
}
EDGE = "#2F3A4A"
GRID = "#D7DDE5"
VALUE_FIELD = "top10_mean_window_max_event_nll"


def setup_font(font_family: str) -> None:
    if font_family == "times":
        plt.rcParams["font.family"] = "Times New Roman"
        plt.rcParams["mathtext.fontset"] = "stix"
        plt.rcParams["axes.unicode_minus"] = False
        return
    for font_path in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ):
        path = Path(font_path)
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def read_values(path: Path) -> dict[str, list[float]]:
    values = {condition: [] for condition in CONDITIONS}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            condition = row.get("condition", "")
            if condition not in values:
                continue
            raw_value = row.get(VALUE_FIELD, "")
            if raw_value == "":
                continue
            values[condition].append(float(raw_value))
    return values


def draw_boxplot(
    product: str,
    input_path: Path,
    output_path: Path,
    dpi: int,
    palette: dict[str, str],
    box_width: float,
    label_style: str,
    paper_style: str,
    label_offset: float,
    x_margin: float,
    output_formats: list[str],
    y_min: float,
    y_max: float,
    label_profile: str,
) -> None:
    values_by_condition = read_values(input_path)
    data = [values_by_condition[condition] for condition in CONDITIONS]
    if any(not values for values in data):
        missing = [condition for condition, values in zip(CONDITIONS, data) if not values]
        raise RuntimeError(f"{product} missing condition data: {', '.join(missing)}")

    fig, ax = plt.subplots(figsize=(6.8, 6.8), dpi=dpi)
    box = ax.boxplot(
        data,
        tick_labels=CONDITIONS,
        widths=box_width,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": EDGE, "linewidth": 2.2 if paper_style != "light" else 2.0},
        boxprops={"edgecolor": EDGE, "linewidth": 1.7 if paper_style != "light" else 1.45},
        whiskerprops={"color": EDGE, "linewidth": 1.6 if paper_style != "light" else 1.35},
        capprops={"color": EDGE, "linewidth": 1.6 if paper_style != "light" else 1.35},
    )
    for patch, condition in zip(box["boxes"], CONDITIONS):
        patch.set_facecolor(palette[condition])
        patch.set_alpha(1.0)

    ax.set_xlim(1 - x_margin, len(CONDITIONS) + x_margin)
    ax.set_ylim(y_min, y_max)
    ax.set_yticks(list(range(int(y_min), int(y_max) + 1)))
    ax.set_xlabel("")
    ax.set_ylabel("")
    tick_size = 15 if paper_style != "compact" else 14
    ax.tick_params(axis="both", labelsize=tick_size, width=1.5, length=5)
    grid_width = 1.0 if paper_style != "light" else 0.8
    grid_alpha = 1.0 if paper_style != "light" else 0.8
    ax.grid(axis="y", color=GRID, linewidth=grid_width, linestyle="--", alpha=grid_alpha)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#111111")
        spine.set_linewidth(1.8 if paper_style != "light" else 1.55)

    ax.set_box_aspect(1)
    for index, med in enumerate([median(values) for values in data], start=1):
        adaptive_direction = "upper"
        upper_candidate = med + label_offset
        lower_candidate = med - label_offset
        nearest_upper_tick = round(upper_candidate)
        nearest_lower_tick = round(lower_candidate)
        upper_near_grid = abs(upper_candidate - nearest_upper_tick) < 0.12
        lower_near_grid = abs(lower_candidate - nearest_lower_tick) < 0.12
        if upper_candidate > y_max - 0.18 or upper_near_grid:
            adaptive_direction = "lower"
        if adaptive_direction == "lower" and (lower_candidate < y_min + 0.18 or lower_near_grid):
            adaptive_direction = "upper"
        manual_offset = label_offset
        if label_profile == "v3_manual":
            if product == "Elastic" and index == 2:
                adaptive_direction = "lower"
            elif product == "Falcon" and index == 1:
                adaptive_direction = "upper"
            elif product == "Kaspersky" and index == 2:
                adaptive_direction = "lower"
        elif label_profile == "v4_manual":
            if product == "Elastic" and index == 2:
                adaptive_direction = "lower"
            elif product == "Falcon" and index == 1:
                adaptive_direction = "upper"
                manual_offset = 0.24
            elif product == "Falcon" and index == 3:
                adaptive_direction = "lower"
                manual_offset = 0.18
            elif product == "Kaspersky" and index == 2:
                adaptive_direction = "lower"

        if label_style == "center":
            ax.text(
                index,
                med,
                f"{med:.2f}",
                va="center",
                ha="center",
                fontsize=13.5 if paper_style != "compact" else 12.5,
                color="#111111",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.6},
            )
        elif label_style == "upper" or (label_style == "adaptive" and adaptive_direction == "upper"):
            ax.text(
                index,
                med + manual_offset,
                f"{med:.2f}",
                va="bottom",
                ha="center",
                fontsize=13.5 if paper_style != "compact" else 12.5,
                color="#111111",
            )
        else:
            ax.text(
                index,
                med - manual_offset,
                f"{med:.2f}",
                va="top",
                ha="center",
                fontsize=13.5 if paper_style != "compact" else 12.5,
                color="#111111",
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in output_formats:
        target = output_path.with_suffix(f".{suffix}")
        fig.savefig(target, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Redraw Top-10 window max event NLL boxplots for Elastic, Falcon, and Kaspersky."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "redrawn",
    )
    parser.add_argument("--dpi", type=int, default=260)
    parser.add_argument("--baseline-color", default=PALETTE["Baseline"])
    parser.add_argument("--benign-color", default=PALETTE["Benign"])
    parser.add_argument("--malicious-color", default=PALETTE["Malicious"])
    parser.add_argument("--box-width", type=float, default=0.38)
    parser.add_argument("--font-family", choices=["times", "cjk"], default="times")
    parser.add_argument("--label-style", choices=["center", "upper", "lower", "adaptive"], default="center")
    parser.add_argument("--paper-style", choices=["balanced", "light", "compact"], default="balanced")
    parser.add_argument("--label-offset", type=float, default=0.18)
    parser.add_argument("--x-margin", type=float, default=0.55)
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png"],
        choices=["png", "pdf", "svg"],
    )
    parser.add_argument("--y-min", type=float, default=9)
    parser.add_argument("--y-max", type=float, default=15)
    parser.add_argument("--label-profile", choices=["default", "v3_manual", "v4_manual"], default="default")
    args = parser.parse_args()

    setup_font(args.font_family)
    palette = {
        "Baseline": args.baseline_color,
        "Benign": args.benign_color,
        "Malicious": args.malicious_color,
    }
    for product, input_path in DEFAULT_INPUTS.items():
        output_path = args.out_dir / DEFAULT_OUTPUTS[product]
        draw_boxplot(
            product,
            input_path,
            output_path,
            args.dpi,
            palette,
            args.box_width,
            args.label_style,
            args.paper_style,
            args.label_offset,
            args.x_margin,
            args.formats,
            args.y_min,
            args.y_max,
            args.label_profile,
        )
        print(f"{product}: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
