import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

CONFIG = Path(__file__).with_name("runs.yaml")
RUNS_DIR = Path("outputs/WP4/runs")
FIG_DIR = Path("outputs/WP4/figures")
MAX_GAP_CM, MAX_GAP_DEG = 5.0, 5.0 
FAST_DEG_S = 60.0

POS_CANDIDATES = [("pos_err_cm", 1), ("err_pos_cm", 1), ("t_err_cm", 1), ("pos_err_m", 100),
                  ("err_pos_m", 100), ("t_err_m", 100), ("err_t_m", 100)]
ROT_CANDIDATES = ["rot_err_deg", "err_rot_deg", "r_err_deg", "err_r_deg"]


METHODS = { 
    "RGB frames": ("#6b6b6b", "s", {"oracle": "light300_wp2_rgb_oracle_spmap",
                                    "realistic": "light300_wp2_rgb_netvlad_spmap"}),
    "WP2 E2VID": ("#257de0", "o", {"oracle": "light300_wp2_e2vid_40ms_s4_oracle_spmap",
                                   "realistic": "light300_wp2_e2vid_40ms_s4_netvlad_spmap"}),
    "WP3 EI-Nexus": ("#f47230", "^", {"oracle": "light300_E1_events_40ms_MVSEC_SP_LG_spmap",
                                      "realistic": "light300_E1_events_40ms_MVSEC_SP_LG_spmap_einexus"}),
}
WINDOW_RUNS = {
    "time": {t: {"WP2 E2VID": f"light300_wp2_e2vid_{t}ms_s4_oracle_spmap",
                 "WP3 EI-Nexus": f"light300_E1_events_{t}ms_MVSEC_SP_LG_spmap"} for t in (5, 10, 40, 160)},
    "count": {k: {"WP2 E2VID": f"light300_wp2_e2vid_{k}kev_s4_oracle_spmap",
                  "WP3 EI-Nexus": f"light300_E1_events_40ms_MVSEC_SP_LG_spmap_{k}kev"} for k in (50, 200, 800)},
}

def load_run(name, col_cfg):
    """Per-query table of one run -> dict of numpy arrays (pos_cm, rot_deg, speed, gap_cm, gap_deg)."""
    path = RUNS_DIR / f"{name}.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    cols = rows[0].keys()

    def arr(col, scale=1.0):
        out = []
        for r in rows:
            try:
                out.append(float(r[col]) * scale)
            except (TypeError, ValueError, KeyError):
                out.append(np.nan)
        return np.array(out)

    pos, scale = col_cfg.get("pos_err"), col_cfg.get("pos_err_to_cm", 1)
    if pos is None:
        pos, scale = next(((c, s) for c, s in POS_CANDIDATES if c in cols), (None, 1))
    rot = col_cfg.get("rot_err") or next((c for c in ROT_CANDIDATES if c in cols), None)
    if pos is None or rot is None:
        raise SystemExit(f"Pose-error columns not found in {path}. Columns: {list(cols)}")
    n = len(rows)
    return {
        "pos_cm": np.nan_to_num(arr(pos, scale), nan=np.inf),
        "rot_deg": np.nan_to_num(arr(rot), nan=np.inf),
        "speed": arr("speed_deg_s") if "speed_deg_s" in cols else np.full(n, np.nan),
        "gap_cm": arr("map_gap_cm") if "map_gap_cm" in cols else np.full(n, np.nan),
        "gap_deg": arr("map_gap_deg") if "map_gap_deg" in cols else np.full(n, np.nan),
    }


def ok(d, cm=5.0, deg=5.0):
    return (d["pos_cm"] <= cm) & (d["rot_deg"] <= deg)


def bin_labels(edges):
    return [f"{lo:g}-{hi:g}" if math.isfinite(hi) else f">={lo:g}" for lo, hi in zip(edges[:-1], edges[1:])]


def per_bin(d, edges, mask=None, stat="recall"):
    vals, ns = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d["speed"] >= lo) & (d["speed"] < hi)
        if mask is not None:
            m &= mask
        ns.append(int(m.sum()))
        if not m.any():
            vals.append(np.nan)
        elif stat == "recall":
            vals.append(float(ok(d)[m].mean()))
        else:
            med = float(np.median(d["pos_cm"][m]))
            vals.append(med if math.isfinite(med) else np.nan)
    return np.array(vals), ns

def style(ax):
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c")
    ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(colors="#555555")


def speed_panel(ax, curves, labels, title, ylabel, ylim=None):
    x = np.arange(len(labels))
    n_text = None
    for label, (color, marker), vals, ns, dashed in curves:
        ax.plot(x, vals, color=color, marker=marker, markersize=7, linewidth=2,
                linestyle="--" if dashed else "-", markerfacecolor="white" if dashed else color, label=label)
        n_text = n_text or ns
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\nn={n}" for l, n in zip(labels, n_text or [0] * len(labels))], fontsize=8)
    ax.set_xlabel("angular speed [°/s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    style(ax)


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    col_cfg = cfg.get("columns") or {}
    edges = [float(e) for e in cfg.get("speed_bins_step5_deg_s", cfg["speed_bins_deg_s"])]
    labels = bin_labels(edges)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})

    data = {}
    for label, (color, marker, modes) in METHODS.items():
        for mode, run in modes.items():
            d = load_run(run, col_cfg)
            if d is None:
                print(f"missing: {run}")
                continue
            data[(label, mode)] = d
            print(f"{label:13s} {mode:9s} {len(d['pos_cm']):4d} queries from {run}")
    if not data:
        raise SystemExit("No Step 5 runs found in outputs/WP4/runs/. Run summarize first.")

    # 1) the data: speed and map-gap distributions (from the RGB oracle runs)
    light = load_run("light300_wp2_rgb_oracle_spmap", col_cfg)
    running = load_run("run08_wp2_rgb_oracle_spmap", col_cfg)
    if light is not None and running is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, key, xlabel in ((axes[0], "speed", "angular speed [°/s]"), (axes[1], "gap_cm", "map gap [cm]")):
            both = np.concatenate([light[key], running[key]])
            both = both[np.isfinite(both)]
            if both.size == 0:
                ax.set_title(f"no '{key}' column"); continue
            bins = np.linspace(0, np.percentile(both, 99), 30)
            ax.hist(light[key][np.isfinite(light[key])], bins=bins, color="#257de0", alpha=0.6, label="peanuts_light")
            ax.hist(running[key][np.isfinite(running[key])], bins=bins, color="#f47230", alpha=0.6,
                    label="peanuts_running (gate run)")
            ax.set_xlabel(xlabel); ax.set_ylabel("queries"); style(ax)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(FIG_DIR / "step5_data.png", dpi=200); plt.close(fig)

    # 2) recall vs speed: oracle / oracle with small map gap / realistic retrieval
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    panels = [("oracle retrieval", "oracle", False),
              ("realistic retrieval", "realistic", False)]
    for ax, (title, mode, gap_only) in zip(axes, panels):
        curves = []
        for label, (color, marker, _) in METHODS.items():
            d = data.get((label, mode))
            if d is None:
                continue
            mask = None
            if gap_only:
                if np.isnan(d["gap_cm"]).all():
                    ax.set_title("no map_gap columns in results"); continue
                mask = (d["gap_cm"] < MAX_GAP_CM) & (d["gap_deg"] < MAX_GAP_DEG)
            vals, ns = per_bin(d, edges, mask)
            curves.append((label, (color, marker), vals, ns, mode == "realistic"))
        if curves:
            speed_panel(ax, curves, labels, title, "recall @ 5 cm / 5°" if ax is axes[0] else "", (0, 1.03))
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step5_recall_vs_speed.png", dpi=200); plt.close(fig)

    # 3) median position error vs speed (oracle)
    fig, ax = plt.subplots(figsize=(6, 4))
    curves = []
    for label, (color, marker, _) in METHODS.items():
        d = data.get((label, "oracle"))
        if d is not None:
            vals, ns = per_bin(d, edges, stat="median")
            curves.append((label, (color, marker), vals, ns, False))
    speed_panel(ax, curves, labels, "median position error (oracle retrieval)", "median position error [cm]")
    ax.set_ylim(bottom=0)
    ax.axhline(5, color="#9c9c9c", linewidth=1, linestyle=":")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "step5_error_vs_speed.png", dpi=200); plt.close(fig)

    # 4) fast queries only: recall vs window length (time and count)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, wt, xlabel in ((axes[0], "time", "window length [ms]"), (axes[1], "count", "window size [k events]")):
        for label in ("WP2 E2VID", "WP3 EI-Nexus"):
            color, marker, _ = METHODS[label]
            xs, ys, ns = [], [], []
            for value, runs in WINDOW_RUNS[wt].items():
                d = load_run(runs[label], col_cfg)
                if d is None:
                    continue
                fast = d["speed"] >= FAST_DEG_S
                if fast.any():
                    xs.append(value); ys.append(float(ok(d)[fast].mean())); ns.append(int(fast.sum()))
            if xs:
                ax.plot(xs, ys, color=color, marker=marker, markersize=7, linewidth=2,
                        label=f"{label} (n = {ns[0]} fast queries)")
        ax.set_xscale("log")
        ticks = sorted(WINDOW_RUNS[wt])
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
        ax.set_xlabel(xlabel); ax.set_ylim(0, 1.03); style(ax)
        ax.set_title(f"queries >= {FAST_DEG_S:g} °/s, oracle retrieval")
    axes[0].set_ylabel("recall @ 5 cm / 5°")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step5_fast_window.png", dpi=200); plt.close(fig)

    print(f"Figures written to {FIG_DIR}/step5_*.png")


if __name__ == "__main__":
    main()
