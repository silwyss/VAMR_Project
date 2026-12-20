import csv
import json
import math
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = Path("outputs/WP4/summary.csv")
FIG_DIR = Path("outputs/WP4/figures")

METHODS = {  
    "wp2_e2vid": ("WP2 E2VID", "#257de0", "o"),
    "wp3_events": ("WP3 EI-Nexus", "#f47230", "^"),
}
REALISTIC = {"wp2_e2vid": "netvlad", "wp3_events": "einexus"}
WINDOW_AXES = {"time": "window length [ms]", "count": "window size [k events]"}
ALLOWED_ARGS = {"mode", "window-ms", "window-events", "e2vid-steps", "retrieval", "map"}


def load_summary(path):
    """summary.csv -> list of dicts; numbers converted to float (empty -> nan)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    text_cols = {"name", "method", "retrieval", "window_type", "query_dataset", "tags", "args"}
    for r in rows:
        for k, v in r.items():
            if k not in text_cols:
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    r[k] = math.nan
    return rows


def window_values(rows, window_type):
    return sorted({r["window_value"] for r in rows if r["window_type"] == window_type})


def is_window_only(row):
    a = json.loads(row["args"])
    return (set(a) <= ALLOWED_ARGS and a.get("e2vid-steps", 4) == 4 and a.get("map", "sp") == "sp"
            and row["query_dataset"] == "Dataset")


def style_axis(ax, xlabel, ylabel):
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c")
    ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(colors="#555555")


def set_window_ticks(ax, values):
    ax.set_xticks(values)
    ax.set_xticklabels([f"{v:g}" for v in values])
    ax.minorticks_off()


def lines(ax, rows, ycol, window_type, retrievals=("oracle", "realistic")):
    for method, (label, color, marker) in METHODS.items():
        for mode in retrievals:
            ret = "oracle" if mode == "oracle" else REALISTIC[method]
            d = sorted((r for r in rows if r["method"] == method and r["retrieval"] == ret
                        and r["window_type"] == window_type and not math.isnan(r.get(ycol, math.nan))),
                       key=lambda r: r["window_value"])
            if not d:
                continue
            ax.plot([r["window_value"] for r in d], [r[ycol] for r in d], color=color, marker=marker,
                    markersize=7, linewidth=2, linestyle="-" if mode == "oracle" else "--",
                    markerfacecolor=color if mode == "oracle" else "white",
                    label=f"{label}, {'oracle' if mode == 'oracle' else ret} retrieval")


def main():
    rows = [r for r in load_summary(SUMMARY) if r["method"] in METHODS and is_window_only(r)]
    if not rows:
        raise SystemExit("No window-length runs in the summary yet.")
    err_rows = [r for r in rows if math.isfinite(float(r["median_pos_cm"]))]
    undefined = [r["name"] for r in rows if not math.isfinite(float(r["median_pos_cm"]))]
    if undefined:
        print("Median error undefined (more than half the queries have no pose), left out of the error plot:", undefined)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    columns = list(rows[0].keys())
    main_col = [c for c in columns if c.startswith("recall_") and "speed" not in c][1]  # recall_5cm
    window_types = [t for t in ("time", "count") if any(r["window_type"] == t for r in rows)]

    # 1) recall@5cm vs window length
    fig, axes = plt.subplots(1, len(window_types), figsize=(5 * len(window_types), 3.8), squeeze=False)
    for ax, wt in zip(axes[0], window_types):
        lines(ax, rows, main_col, wt)
        style_axis(ax, WINDOW_AXES[wt], "recall @ 5 cm / 5°")
        set_window_ticks(ax, window_values(rows, wt))
        ax.set_ylim(0, 1.03)
        ax.set_title("Fixed-time windows" if wt == "time" else "Fixed-count windows")
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "step3_recall_vs_window.png", dpi=200)

    # 2) the same, split by speed bin (oracle retrieval only)
    prefix = f"{main_col}_speed_"
    bins = [c[len(prefix):] for c in columns if c.startswith(prefix)]
    if bins:
        fig, axes = plt.subplots(len(window_types), len(bins), figsize=(3.2 * len(bins), 3.0 * len(window_types)),
                                 squeeze=False, sharey=True)
        for r_i, wt in enumerate(window_types):
            for c_i, b in enumerate(bins):
                ax = axes[r_i][c_i]
                lines(ax, rows, f"{prefix}{b}", wt, retrievals=("oracle",))
                style_axis(ax, WINDOW_AXES[wt], "recall @ 5 cm / 5°" if c_i == 0 else "")
                set_window_ticks(ax, window_values(rows, wt))
                ax.set_ylim(0, 1.03)
                ns = [r[f"n_speed_{b}"] for r in rows if not math.isnan(r.get(f"n_speed_{b}", math.nan))]
                ax.set_title(f"{b} °/s  (n = {int(ns[0]) if ns else 0})")
        axes[0][0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "step3_recall_vs_window_by_speed.png", dpi=200)

    # 3) median position error vs window length
    max_err = max((r["median_pos_cm"] for r in err_rows), default=5)
    fig, axes = plt.subplots(1, len(window_types), figsize=(5 * len(window_types), 3.8), squeeze=False)
    for ax, wt in zip(axes[0], window_types):
        lines(ax, err_rows, "median_pos_cm", wt)
        style_axis(ax, WINDOW_AXES[wt], "median position error [cm]")
        set_window_ticks(ax, window_values(rows, wt))
        ax.set_ylim(0, max(6, max_err * 1.1))
        ax.axhline(5, color="#9c9c9c", linewidth=1, linestyle=":")
        ax.text(ax.get_xlim()[0], 5, " 5 cm threshold", va="bottom", ha="left", fontsize=8, color="#555555")
        ax.set_title("Fixed-time windows" if wt == "time" else "Fixed-count windows")
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "step3_error_vs_window.png", dpi=200)

    print(f"Figures written to {FIG_DIR}/step3_*.png")


if __name__ == "__main__":
    main()
