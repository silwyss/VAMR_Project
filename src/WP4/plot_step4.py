import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUMMARY = Path("outputs/WP4/summary.csv")
FIG_DIR = Path("outputs/WP4/figures")

WINDOWS = [40.0, 5.0]
PANELS = {
    "wp2_e2vid": ("WP2 E2VID: recurrent steps", "#519ced", "#1757ac",
                  ["E2VID, 1 steps", "E2VID, 2 steps", "E2VID, 4 steps", "E2VID, 8 steps"]),
    "wp3_events": ("WP3 EI-Nexus: variant and time binning", "#f7924f", "#b8480f",
                   ["MVSEC_SP_LG", "MVSEC_SP_MNN", "EC_SP_MNN", "MVSEC_SP_LG + rank-time"]),
}
REFERENCE = {"E2VID, 4 steps", "MVSEC_SP_LG"}
NICE = {"E2VID, 1 steps": "1 step", "E2VID, 2 steps": "2 steps", "E2VID, 4 steps": "4 steps",
        "E2VID, 8 steps": "8 steps", "MVSEC_SP_LG": "MVSEC, LG", "MVSEC_SP_MNN": "MVSEC, MNN",
        "EC_SP_MNN": "EC, MNN", "MVSEC_SP_LG + rank-time": "MVSEC, LG\n+ rank-time"}
ALLOWED_ARGS = {"mode", "window-ms", "e2vid-steps", "variant", "rank-time", "retrieval", "map"}
TEXT_COLS = {"name", "method", "representation", "e2vid_steps", "variant", "rank_time",
             "retrieval", "window_type", "query_dataset", "tags", "args"}


def load_summary(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in TEXT_COLS:
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    r[k] = math.nan
    return rows


def is_step4_run(r):
    a = json.loads(r["args"])
    return (r["method"] in PANELS and r["retrieval"] == "oracle" and r["window_type"] == "time"
            and r["window_value"] in WINDOWS and r["query_dataset"] == "Dataset"
            and set(a) <= ALLOWED_ARGS and a.get("map", "sp") == "sp")


def bar_panel(ax, rows, method, ycol, ylabel, ylim=None):
    title, light, dark, order = PANELS[method]
    reps = [rep for rep in order if any(r["representation"] == rep for r in rows if r["method"] == method)]
    width = 0.38
    for j, (win, color) in enumerate(zip(WINDOWS, (light, dark))):
        for i, rep in enumerate(reps):
            match = [r for r in rows if r["method"] == method and r["representation"] == rep
                     and r["window_value"] == win]
            if not match:
                continue
            v = match[0][ycol]
            x = i + (j - 0.5) * width
            if math.isfinite(v):
                ax.bar(x, v, width * 0.92, color=color, edgecolor="white", linewidth=0.8,
                       hatch="///" if j == 1 else None, label=f"{win:g} ms" if i == 0 else None)
                ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#444444")
            else:
                ax.text(x, (ylim or ax.get_ylim())[1] * 0.02, "n/a", ha="center", va="bottom",
                        fontsize=7.5, color="#444444")
    ax.set_xticks(range(len(reps)))
    ax.set_xticklabels([NICE.get(r, r) + ("\n(reference)" if r in REFERENCE else "") for r in reps], fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    if ylim and ylim[1] > 1.2 and ylim[1] < 1.5:
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c")
    ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(colors="#555555")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2, title="window", title_fontsize=8)


def main():
    rows = [r for r in load_summary(SUMMARY) if is_step4_run(r)]
    if not rows:
        raise SystemExit("No Step 4 runs in the summary yet (run summarize first).")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    recall_col = [c for c in rows[0] if c.startswith("recall_") and "speed" not in c][1]  # recall_5cm

    finite_err = [r["median_pos_cm"] for r in rows if math.isfinite(r["median_pos_cm"])]
    err_top = max(finite_err + [2.0]) * 1.45

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for c, method in enumerate(PANELS):
        bar_panel(axes[0][c], rows, method, recall_col, "recall @ 5 cm / 5°", ylim=(0, 1.3))
        bar_panel(axes[1][c], rows, method, "median_pos_cm", "median position error [cm]", ylim=(0, err_top))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "step4_representation.png", dpi=200)
    print(f"Figure written to {FIG_DIR / 'step4_representation.png'}")


if __name__ == "__main__":
    main()
