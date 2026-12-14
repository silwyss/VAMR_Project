"""Step 6 plots: day map, night query (peanuts_light map, peanuts_dark queries).

    python -m src.WP4.summarize      (first: copies per-query results to outputs/WP4/runs/)
    python -m src.WP4.plot_step6

Writes outputs/WP4/figures/:
    step6_data.png            speed, map gap and events per 40 ms window: light vs dark queries
    step6_light_vs_dark.png   recall per method, light vs dark (oracle | realistic retrieval)
    step6_gap.png             recall vs viewpoint gap (distance/5 cm + angle/5 deg): dark queries vs light
                              queries on a thinned map (separates "it is dark" from "it is far from the map")
    step6_flicker_window.png  flicker filters (none / comb / gate) and window length, dark vs light
"""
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
# viewpoint gap score, as used by the oracle: distance / 5 cm + angle / 5 deg  (1 = "5 cm or 5 deg away")
GAP_EDGES = [0, 1, 2, 4, 8, np.inf]

POS_CANDIDATES = [("pos_err_cm", 1), ("err_pos_cm", 1), ("t_err_cm", 1), ("pos_err_m", 100),
                  ("err_pos_m", 100), ("t_err_m", 100), ("err_t_m", 100)]
ROT_CANDIDATES = ["rot_err_deg", "err_rot_deg", "r_err_deg", "err_r_deg"]
COLORS = {"RGB": ("#b0b0b0", "#6b6b6b"), "E2VID": ("#7fb5f0", "#1757ac"), "EI-Nexus": ("#f7a978", "#b8480f")}
MARKERS = {"RGB": "s", "E2VID": "o", "EI-Nexus": "^"}

# bar groups: label, family, {mode: run suffix}; run name = "light300_" / "dark300_" + suffix
GROUPS = [
    ("RGB frames", "RGB", {"oracle": "wp2_rgb_oracle_spmap", "realistic": "wp2_rgb_netvlad_spmap"}),
    ("E2VID\n40 ms", "E2VID", {"oracle": "wp2_e2vid_40ms_s4_oracle_spmap",
                               "realistic": "wp2_e2vid_40ms_s4_netvlad_spmap"}),
    ("E2VID\n800k ev", "E2VID", {"oracle": "wp2_e2vid_800kev_s4_oracle_spmap",
                                 "realistic": "wp2_e2vid_800kev_s4_netvlad_spmap"}),
    ("EI-Nexus\nLG", "EI-Nexus", {"oracle": "E1_events_40ms_MVSEC_SP_LG_spmap",
                                  "realistic": "E1_events_40ms_MVSEC_SP_LG_spmap_einexus"}),
    ("EI-Nexus\nMNN", "EI-Nexus", {"oracle": "E1_events_40ms_MVSEC_SP_MNN_spmap",
                                   "realistic": "E1_events_40ms_MVSEC_SP_MNN_spmap_einexus"}),
]
GAP_RUNS = {  # family -> (light runs with map stride 1, 4, 16; dark run)
    "RGB": (["light300_wp2_rgb_oracle_spmap", "light300_wp2_rgb_oracle_spmap_stride4",
             "light300_wp2_rgb_oracle_spmap_stride16"], "dark300_wp2_rgb_oracle_spmap"),
    "E2VID": (["light300_wp2_e2vid_40ms_s4_oracle_spmap", "light300_wp2_e2vid_40ms_s4_oracle_spmap_stride4",
               "light300_wp2_e2vid_40ms_s4_oracle_spmap_stride16"], "dark300_wp2_e2vid_40ms_s4_oracle_spmap"),
    "EI-Nexus": (["light300_E1_events_40ms_MVSEC_SP_LG_spmap", "light300_E1_events_40ms_MVSEC_SP_LG_spmap_stride4",
                  "light300_E1_events_40ms_MVSEC_SP_LG_spmap_stride16"], "dark300_E1_events_40ms_MVSEC_SP_LG_spmap"),
}
FLICKER_RUNS = {"E2VID": "dark300_wp2_e2vid_40ms_s4_oracle_spmap", "EI-Nexus": "dark300_E1_events_40ms_MVSEC_SP_LG_spmap"}
WINDOW_RUNS = {"E2VID": "wp2_e2vid_{t}ms_s4_oracle_spmap", "EI-Nexus": "E1_events_{t}ms_MVSEC_SP_LG_spmap"}


# ---------- reading ----------
def load_run(name, col_cfg):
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
    get = lambda c: arr(c) if c in cols else np.full(n, np.nan)
    return {"pos_cm": np.nan_to_num(arr(pos, scale), nan=np.inf), "rot_deg": np.nan_to_num(arr(rot), nan=np.inf),
            "speed": get("speed_deg_s"), "gap_cm": get("map_gap_cm"), "gap_deg": get("map_gap_deg"),
            "gap_score": get("map_gap_cm") / 5 + get("map_gap_deg") / 5, "events": get("num_events")}


def recall(d, mask=None):
    ok = (d["pos_cm"] <= 5) & (d["rot_deg"] <= 5)
    if mask is not None:
        ok = ok[mask]
    return float(ok.mean()) if ok.size else np.nan


def concat(parts):
    parts = [p for p in parts if p is not None]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else None


# ---------- plotting helpers ----------
def style(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c")
    ax.spines["bottom"].set_color("#9c9c9c")
    ax.tick_params(colors="#555555")


def bar_label(ax, x, v):
    if math.isfinite(v):
        ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#444444")
    else:
        ax.text(x, 0.02, "n/a", ha="center", va="bottom", fontsize=7.5, color="#444444")


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    col_cfg = cfg.get("columns") or {}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    runs = {}

    def get(name):
        if name not in runs:
            runs[name] = load_run(name, col_cfg)
            if runs[name] is None:
                print(f"missing: {name}")
        return runs[name]

    # 1) the data: light vs dark queries
    light, dark = get("light300_wp2_e2vid_40ms_s4_oracle_spmap"), get("dark300_wp2_e2vid_40ms_s4_oracle_spmap")
    if light is not None and dark is not None:
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for ax, key, xlabel, scale in ((axes[0], "speed", "angular speed [°/s]", 1),
                                       (axes[1], "gap_cm", "map gap [cm]", 1),
                                       (axes[2], "events", "events per 40 ms window [k]", 1e-3)):
            a, b = light[key] * scale, dark[key] * scale
            both = np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]])
            if both.size == 0:
                ax.set_title(f"no '{key}' column"); continue
            bins = np.linspace(0, np.percentile(both, 99), 30)
            ax.hist(a[np.isfinite(a)], bins=bins, color="#257de0", alpha=0.6, label="peanuts_light")
            ax.hist(b[np.isfinite(b)], bins=bins, color="#1b1b4a", alpha=0.6, label="peanuts_dark")
            ax.set_xlabel(xlabel); ax.set_ylabel("queries"); style(ax)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(FIG_DIR / "step6_data.png", dpi=200); plt.close(fig)

    # 2) recall per method, light vs dark
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    width = 0.38
    for ax, mode, title in ((axes[0], "oracle", "oracle retrieval"), (axes[1], "realistic", "realistic retrieval")):
        for i, (label, fam, suffixes) in enumerate(GROUPS):
            for j, prefix in enumerate(("light300_", "dark300_")):
                d = get(prefix + suffixes[mode])
                v = recall(d) if d is not None else np.nan
                x = i + (j - 0.5) * width
                ax.bar(x, v if math.isfinite(v) else 0, width * 0.92, color=COLORS[fam][j], edgecolor="white",
                       linewidth=0.8, hatch="///" if j == 1 else None)
                bar_label(ax, x, v)
        ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([g[0] for g in GROUPS], fontsize=8.5)
        ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_title(title); style(ax)
    axes[0].set_ylabel("recall @ 5 cm / 5°")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(facecolor="#b0b0b0", label="light queries"),
                            Patch(facecolor="#6b6b6b", hatch="///", edgecolor="white", label="dark queries")],
                   frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout(); fig.savefig(FIG_DIR / "step6_light_vs_dark.png", dpi=200); plt.close(fig)

    # 3) recall vs map gap: dark vs light with thinned maps
    labels = [f"{lo:g}-{hi:g}" if math.isfinite(hi) else f">={lo:g}" for lo, hi in zip(GAP_EDGES[:-1], GAP_EDGES[1:])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (fam, (light_names, dark_name)) in zip(axes, GAP_RUNS.items()):
        x = np.arange(len(labels))
        ns = {}
        for which, d, dashed in (("light", concat([get(n) for n in light_names]), False),
                                 ("dark", get(dark_name), True)):
            if d is None or np.isnan(d["gap_score"]).all():
                continue
            vals, n = [], []
            for lo, hi in zip(GAP_EDGES[:-1], GAP_EDGES[1:]):
                m = (d["gap_score"] >= lo) & (d["gap_score"] < hi)
                n.append(int(m.sum()))
                vals.append(recall(d, m) if m.sum() >= 3 else np.nan)   # bins with < 3 queries are not drawn
            ns[which] = n
            color = COLORS[fam][1] if which == "dark" else COLORS[fam][0]
            ax.plot(x, vals, color=color, marker=MARKERS[fam], markersize=7, linewidth=2,
                    linestyle="--" if dashed else "-", markerfacecolor="white" if dashed else color,
                    label=f"{which} queries" + (" (map stride 1/4/16)" if which == "light" else ""))
        ticks = [f"{l}\nL={ns.get('light', [0]*len(labels))[i]} D={ns.get('dark', [0]*len(labels))[i]}"
                 for i, l in enumerate(labels)]
        ax.set_xticks(x); ax.set_xticklabels(ticks, fontsize=7.5)
        ax.set_xlabel("viewpoint gap to nearest map image  (cm/5 + deg/5)"); ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_title(fam); style(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_ylabel("recall @ 5 cm / 5°  (oracle)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step6_gap.png", dpi=200); plt.close(fig)

    # 4) flicker filters and window length
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    filters = ["none", "comb", "gate"]
    for i, fam in enumerate(("E2VID", "EI-Nexus")):
        for j, flt in enumerate(filters):
            name = FLICKER_RUNS[fam] + ("" if flt == "none" else f"_{flt}")
            d = get(name)
            v = recall(d) if d is not None else np.nan
            x = i * (len(filters) + 1) + j
            ax.bar(x, v if math.isfinite(v) else 0, 0.85, color=COLORS[fam][1], edgecolor="white",
                   hatch=[None, "..", "///"][j])
            bar_label(ax, x, v)
            if d is not None and np.isfinite(d["events"]).any():
                ax.text(x, -0.08, f"{np.nanmedian(d['events']) / 1e3:.0f}k ev", ha="center", fontsize=7, color="#555555")
    ax.set_xticks([i * (len(filters) + 1) + j for i in range(2) for j in range(len(filters))])
    ax.set_xticklabels([f"{fam}\n{flt}" for fam in ("E2VID", "EI-Nexus") for flt in filters], fontsize=8)
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(0, 1.12); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylabel("recall @ 5 cm / 5°  (oracle)")
    ax.set_title("dark queries, 40 ms: flicker filter (median events below)"); style(ax)

    ax = axes[1]
    for fam in ("E2VID", "EI-Nexus"):
        for prefix, dashed in (("light300_", False), ("dark300_", True)):
            xs, ys = [], []
            for t in (10, 40, 160):
                d = get(prefix + WINDOW_RUNS[fam].format(t=t))
                if d is not None:
                    xs.append(t); ys.append(recall(d))
            if xs:
                color = COLORS[fam][1] if dashed else COLORS[fam][0]
                ax.plot(xs, ys, color=color, marker=MARKERS[fam], markersize=7, linewidth=2,
                        linestyle="--" if dashed else "-", markerfacecolor="white" if dashed else color,
                        label=f"{fam}, {'dark' if dashed else 'light'}")
    ax.set_xscale("log"); ax.set_xticks([10, 40, 160]); ax.set_xticklabels(["10", "40", "160"]); ax.minorticks_off()
    ax.set_xlabel("window length [ms]  (10 ms = one flicker period)"); ax.set_ylim(0, 1.03)
    ax.set_title("window length, oracle"); style(ax); ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.02, 0.7))
    fig.tight_layout(); fig.savefig(FIG_DIR / "step6_flicker_window.png", dpi=200); plt.close(fig)

    print(f"Figures written to {FIG_DIR}/step6_*.png")


if __name__ == "__main__":
    main()
