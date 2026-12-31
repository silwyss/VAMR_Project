"""Compact single-column figures for the report, from outputs/WP4/summary.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.WP3.events import EventReader
from src.WP4.plot_failure_examples import Renderer, run_rows, show

SUMMARY = Path("outputs/WP4/summary.csv")
FIG_DIR = Path("report/figures")
E2VID, EIN = "#257de0", "#f47230"

DURATIONS = ["2.5", "5", "10", "20", "40", "80", "160"]
COUNTS = ["25", "50", "100", "200", "400", "800"]
LINES = [
    ("E2VID, oracle", E2VID, "o", "-", "wp2_e2vid_{}ms_s4_oracle_spmap", "wp2_e2vid_{}kev_s4_oracle_spmap"),
    ("E2VID, NetVLAD", E2VID, "o", "--", "wp2_e2vid_{}ms_s4_netvlad_spmap", None),
    ("EI-Nexus, oracle", EIN, "^", "-", "E1_events_{}ms_MVSEC_SP_LG_spmap", "E1_events_40ms_MVSEC_SP_LG_spmap_{}kev"),
    ("EI-Nexus, voting", EIN, "^", "--", "E1_events_{}ms_MVSEC_SP_LG_spmap_einexus", None)
]


def window_figure(recall):
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.9), sharey=True)
    panels = [(axes[0], DURATIONS, 4, "window duration [ms]"), (axes[1], COUNTS, 5, "window events [$10^3$]")]
    for ax, values, pattern, xlabel in panels:
        for line in LINES:
            label, color, marker, style = line[:4]
            if line[pattern] is None:
                continue
            ax.plot([float(v) for v in values], [100 * recall[line[pattern].format(v)] for v in values], color=color, marker=marker, ls=style, lw=1.1, ms=3, label=label, markerfacecolor="white" if style == "--" else color)
        ax.set_xscale("log")
        ax.set_xticks([float(v) for v in values], values, rotation=45)
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 103)
    axes[0].set_ylabel("recall 5 cm / 5° [%]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=0.6)
    fig.savefig(FIG_DIR / "wp4_window.pdf")
    plt.close(fig)


def fast_figure(bin_ms=20, min_gap_ms=5):
    with open("outputs/WP4/runs/light300_wp2_rgb_oracle_spmap.csv", newline="", encoding="utf-8") as f:
        q = list(csv.DictReader(f))
    t_q = np.array([float(r["t_s"]) for r in q]) * 1e6
    speed = np.array([float(r["speed_deg_s"]) for r in q])
    t0 = int(np.loadtxt("Dataset/times.txt", usecols=1).min() * 1e6)
    with EventReader(Path("Dataset/events.h5")) as reader:
        edges = np.arange(t0, int(t_q.max()), bin_ms * 1000, dtype=np.int64)
        idx = np.array([reader.index_of(int(t)) for t in edges])
        rate = np.diff(idx) / (bin_ms * 1e-3) / 1e6
        gaps = []
        for lo, hi in zip(idx[:-1:50], np.r_[idx[50:-1:50], idx[-1]]):
            t = np.asarray(reader.slice(int(lo), int(hi) + 1).t, dtype=np.int64)
            for k in np.flatnonzero(np.diff(t) > min_gap_ms * 1000):
                gaps.append((t[k], t[k + 1]))
    print("pauses [s, ms]:", [(round(float(a - t0) / 1e6, 2), round(float(b - a) / 1e3, 1)) for a, b in gaps])
    print(f"peak rate {rate.max():.1f} M/s, median {np.median(rate):.1f} M/s")

    fig, ax = plt.subplots(figsize=(3.3, 1.5))
    ax.plot((edges[:-1] - t0) / 1e6, rate, color="#444444", lw=0.8, label="event rate")
    for a, b in gaps:
        ax.axvspan((a - t0) / 1e6, (b - t0) / 1e6, color="#e0245e", alpha=0.45, lw=0)
    ax.axvspan(np.nan, np.nan, color="#e0245e", alpha=0.45, lw=0, label="no events")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("events [$10^6$/s]")
    ax.spines["top"].set_visible(False)
    right = ax.twinx()
    right.plot((t_q - t0) / 1e6, speed, color=E2VID, lw=0.8, label="angular speed")
    right.set_ylabel("speed [°/s]", color=E2VID)
    right.spines["top"].set_visible(False)
    handles = ax.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "wp4_fast.pdf")
    plt.close(fig)


def failure_figure():
    with open("outputs/WP4/failure_examples.csv", newline="", encoding="utf-8") as f:
        examples = {(e["condition"], e["category"]): e for e in csv.DictReader(f)}
    rgb = run_rows("dark300_wp2_rgb_oracle_spmap")
    e2 = run_rows("dark300_wp2_e2vid_40ms_s4_oracle_spmap")

    def ok(r):
        return float(r["pos_err_m"]) <= 0.05 and float(r["rot_err_deg"]) <= 5

    wins = sorted((float(r["pos_err_m"]), q) for q, r in e2.items() if ok(r) and not ok(rgb[q]))
    c, d = examples[("light", "C")], examples[("dark", "D")]
    rows = [("(a) Retrieval", "light", c["run"], c["query"]), ("(b) No pose", "dark", d["run"], d["query"]), ("(c) Only E2VID", "dark", "dark300_wp2_e2vid_40ms_s4_oracle_spmap", wins[len(wins) // 2][1])]

    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(rows), 4, figsize=(6.9, 4.0))
    renderer = Renderer()
    titles = ["RGB query", "events (40 ms)", "E2VID reconstruction", "map keyframe"]
    for i, (label, cond, run, query) in enumerate(rows):
        info = run_rows(run)[query]
        rgb_img, events, recon, kf, _ = renderer.panels(cond, query, float(info["t_s"]), {"duration_ms": 40.0}, info["keyframes"].split()[0])
        for j, img in enumerate((rgb_img, events, recon, kf)):
            show(axes[i, j], img, titles[j] if i == 0 else "")
        axes[i, 0].text(-0.04, 0.5, label, rotation=90, va="center", ha="right", transform=axes[i, 0].transAxes)
        print(label, cond, query)
    renderer.close()
    fig.subplots_adjust(left=0.03, right=0.999, top=0.95, bottom=0.005, wspace=0.03, hspace=0.04)
    fig.savefig(FIG_DIR / "wp4_failures.pdf", dpi=220)
    plt.close(fig)


def main():
    with open(SUMMARY, newline="", encoding="utf-8") as f:
        recall = {r["name"]: float(r["recall_5cm"]) for r in csv.DictReader(f)}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    window_figure(recall)
    fast_figure()
    failure_figure()
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
