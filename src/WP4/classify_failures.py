"""Step 7: give every failed query one cause.

    python -m src.WP4.summarize            (first: per-query tables in outputs/WP4/runs/)
    python -m src.WP4.classify_failures

A query fails if it is not within 5 cm / 5 deg. Each failed query gets the FIRST category in ORDER that matches:
    A  no event data       event method and (no events, or a pause of more than 5 ms between events inside the
                           window; the pause comes from outputs/WP4/event_gaps.csv, made by compute_event_gaps)
    B  outside map         map_gap_cm > 20 or map_gap_deg > 15
    C  retrieval           realistic run fails, but the oracle run of the same method succeeds on this query
    D  no pose             no pose at all (error inf / missing): fewer than 12 inliers, matching failed
    E  confident wrong     a pose with >= 50 inliers but more than 10 cm off
    W  weak wrong pose     a pose with < 50 inliers and more than 10 cm off
    F  near miss           within 10 cm and 10 deg: an accuracy problem, not a lost pose
    G  other               anything left

B is checked LAST by default: Step 6 showed that light queries at the same gap still localize, so a large gap
is not a cause by itself. Every failure also gets a far_from_map flag (the B rule), counted separately.

Writes:
    outputs/WP4/failures.csv          one row per run and failed query, with its category and conditions
    outputs/WP4/failure_counts.md     runs x categories
    outputs/WP4/failure_examples.csv  per condition and category: the median-error query (the example rule)
    outputs/WP4/figures/step7_failure_categories.png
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
OUT_DIR = Path("outputs/WP4")
FIG_DIR = OUT_DIR / "figures"

ORDER = ["A", "C", "D", "E", "W", "F", "B", "G"]   # change the order here; the counts depend on it
EVENT_GAPS = OUT_DIR / "event_gaps.csv"
NAMES = {"A": "no event data", "B": "outside map coverage", "C": "retrieval", "D": "no pose",
         "E": "confident wrong pose", "W": "weak wrong pose", "F": "near miss", "G": "other"}
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac", "W": "#6a4ce2", "F": "#008a17",
          "G": "#9c9c9c"}
GAP_CM, GAP_DEG = 20.0, 15.0
CONFIDENT_INLIERS, WRONG_CM = 50, 10.0
NEAR_CM, NEAR_DEG = 10.0, 10.0
EVENT_GAP_MS = 5.0

# method label -> (oracle run suffix, realistic run suffix or None, event window key or None for RGB)
# run name = condition prefix + suffix
METHODS = [
    ("RGB", "wp2_rgb_oracle_spmap", "wp2_rgb_netvlad_spmap", None),
    ("E2VID 40 ms", "wp2_e2vid_40ms_s4_oracle_spmap", "wp2_e2vid_40ms_s4_netvlad_spmap", "40ms"),
    ("E2VID 800k ev", "wp2_e2vid_800kev_s4_oracle_spmap", "wp2_e2vid_800kev_s4_netvlad_spmap", "800kev"),
    ("EI-Nexus LG", "E1_events_40ms_MVSEC_SP_LG_spmap", "E1_events_40ms_MVSEC_SP_LG_spmap_einexus", "40ms"),
    ("EI-Nexus MNN", "E1_events_40ms_MVSEC_SP_MNN_spmap", "E1_events_40ms_MVSEC_SP_MNN_spmap_einexus", "40ms"),
    ("E2VID 5 ms", "wp2_e2vid_5ms_s4_oracle_spmap", None, "5ms"),
    ("EI-Nexus LG 5 ms", "E1_events_5ms_MVSEC_SP_LG_spmap", None, "5ms"),
]
CONDITIONS = {"light": "light300_", "dark": "dark300_"}
POS_CANDIDATES = [("pos_err_cm", 1), ("err_pos_cm", 1), ("t_err_cm", 1), ("pos_err_m", 100),
                  ("err_pos_m", 100), ("t_err_m", 100), ("err_t_m", 100)]
ROT_CANDIDATES = ["rot_err_deg", "err_rot_deg", "r_err_deg", "err_r_deg"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def load_run(name, col_cfg):
    path = RUNS_DIR / f"{name}.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    cols = rows[0].keys()
    pos, scale = col_cfg.get("pos_err"), col_cfg.get("pos_err_to_cm", 1)
    if pos is None:
        pos, scale = next(((c, s) for c, s in POS_CANDIDATES if c in cols), (None, 1))
    rot = col_cfg.get("rot_err") or next((c for c in ROT_CANDIDATES if c in cols), None)
    if pos is None or rot is None:
        raise SystemExit(f"Pose-error columns not found in {path}. Columns: {list(cols)}")
    out = {}
    for r in rows:
        p, q = num(r[pos]) * scale, num(r[rot])
        out[r["query"]] = {
            "pos_cm": p if math.isfinite(p) else math.inf, "rot_deg": q if math.isfinite(q) else math.inf,
            "inliers": num(r.get("num_inliers")), "events": num(r.get("num_events")),
            "speed": num(r.get("speed_deg_s")), "gap_cm": num(r.get("map_gap_cm")),
            "gap_deg": num(r.get("map_gap_deg")), "event_gap_ms": num(r.get("max_event_gap_ms")),
        }
    return out


def load_event_gaps():
    """(condition, query, window) -> largest pause between events in ms; empty if the file doesn't exist."""
    if not EVENT_GAPS.exists():
        print(f"note: {EVENT_GAPS} not found -> cause A uses only 'no events' (run compute_event_gaps first)")
        return {}
    with open(EVENT_GAPS, newline="", encoding="utf-8") as f:
        return {(r["condition"], r["query"], r["window"]): num(r["max_event_gap_ms"]) for r in csv.DictReader(f)}


def far_from_map(q):
    return (math.isfinite(q["gap_cm"]) and q["gap_cm"] > GAP_CM) or (math.isfinite(q["gap_deg"]) and q["gap_deg"] > GAP_DEG)


def ok(q):
    return q["pos_cm"] <= 5 and q["rot_deg"] <= 5


def category(q, is_event, oracle_q):
    tests = {
        "A": is_event and (q["events"] == 0 or (math.isfinite(q["event_gap_ms"]) and q["event_gap_ms"] > EVENT_GAP_MS)),
        "B": far_from_map(q),
        "C": oracle_q is not None and ok(oracle_q),
        "D": not math.isfinite(q["pos_cm"]),
        "E": math.isfinite(q["pos_cm"]) and q["inliers"] >= CONFIDENT_INLIERS and q["pos_cm"] > WRONG_CM,
        "W": math.isfinite(q["pos_cm"]) and not q["inliers"] >= CONFIDENT_INLIERS and q["pos_cm"] > WRONG_CM,
        "F": q["pos_cm"] <= NEAR_CM and q["rot_deg"] <= NEAR_DEG,
        "G": True,
    }
    return next(c for c in ORDER if tests[c])


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    col_cfg = cfg.get("columns") or {}
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    event_gaps = load_event_gaps()
    failures, counts = [], []   # counts: (condition, method, retrieval, n, {cat: count})
    for cond, prefix in CONDITIONS.items():
        for label, oracle_suffix, realistic_suffix, window_key in METHODS:
            if "5 ms" in label and cond == "dark":   # the 5 ms runs exist for light queries only
                continue
            is_event = not label.startswith("RGB")
            oracle = load_run(prefix + oracle_suffix, col_cfg)
            for retrieval, suffix in (("oracle", oracle_suffix), ("realistic", realistic_suffix)):
                if suffix is None:
                    continue
                run = prefix + suffix
                data = oracle if retrieval == "oracle" else load_run(run, col_cfg)
                if data is None:
                    print(f"missing: {run}")
                    continue
                cat_count = {c: 0 for c in ORDER}
                for query, q in data.items():
                    if ok(q):
                        continue
                    if window_key:
                        q = {**q, "event_gap_ms": event_gaps.get((cond, query, window_key), q["event_gap_ms"])}
                    paired = oracle.get(query) if (retrieval == "realistic" and oracle) else None
                    c = category(q, is_event, paired)
                    cat_count[c] += 1
                    cat_count["far"] = cat_count.get("far", 0) + far_from_map(q)
                    failures.append({"run": run, "condition": cond, "method": label, "retrieval": retrieval,
                                     "query": query, "category": c, "category_name": NAMES[c],
                                     "pos_err_cm": q["pos_cm"], "rot_err_deg": q["rot_deg"],
                                     "num_inliers": q["inliers"], "num_events": q["events"],
                                     "speed_deg_s": q["speed"], "map_gap_cm": q["gap_cm"],
                                     "map_gap_deg": q["gap_deg"], "max_event_gap_ms": q["event_gap_ms"],
                                     "far_from_map": far_from_map(q)})
                counts.append((cond, label, retrieval, len(data), cat_count))

    if not counts:
        raise SystemExit("No runs found in outputs/WP4/runs/. Run summarize first.")

    # failures.csv
    with open(OUT_DIR / "failures.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(failures[0].keys()) if failures else ["run"])
        w.writeheader()
        w.writerows(failures)

    # failure_counts.md
    head = ["condition", "method", "retrieval", "n", "failed"] + [f"{c} {NAMES[c]}" for c in ORDER] + \
           ["of failed: far from map"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for cond, label, retrieval, n, cc in counts:
        lines.append("| " + " | ".join([cond, label, retrieval, str(n), str(sum(cc[c] for c in ORDER))] +
                                       [str(cc[c]) for c in ORDER] + [str(cc.get("far", 0))]) + " |")
    order_note = "Category order: " + " > ".join(f"{c} {NAMES[c]}" for c in ORDER)
    (OUT_DIR / "failure_counts.md").write_text(order_note + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")

    # failure_examples.csv: per condition and category, the failed query with the median position error
    examples = []
    for cond in CONDITIONS:
        for c in ORDER:
            rows = [r for r in failures if r["condition"] == cond and r["category"] == c]
            if not rows:
                continue
            rows.sort(key=lambda r: (r["pos_err_cm"], -r["num_inliers"] if math.isfinite(r["num_inliers"]) else 0))
            pick = rows[len(rows) // 2]
            examples.append({**pick, "n_in_category": len(rows), "rule": "median position error in category"})
    with open(OUT_DIR / "failure_examples.csv", "w", newline="", encoding="utf-8") as f:
        if examples:
            w = csv.DictWriter(f, fieldnames=list(examples[0].keys()))
            w.writeheader()
            w.writerows(examples)

    # figure: stacked failure counts, light and dark side by side, oracle | realistic
    main_methods = [m[0] for m in METHODS if m[2] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    width = 0.38
    for ax, retrieval in zip(axes, ("oracle", "realistic")):
        for i, label in enumerate(main_methods):
            for j, cond in enumerate(CONDITIONS):
                match = [cc for (cd, lb, rt, n, cc) in counts if cd == cond and lb == label and rt == retrieval]
                if not match:
                    continue
                x, bottom = i + (j - 0.5) * width, 0
                for c in ORDER:
                    v = match[0][c]
                    if v:
                        ax.bar(x, v, width * 0.92, bottom=bottom, color=COLORS[c], edgecolor="white", linewidth=0.6,
                               hatch="///" if cond == "dark" else None)
                    bottom += v
                ax.text(x, bottom + 3, f"{bottom}", ha="center", va="bottom", fontsize=7.5, color="#444444")
                ax.text(x, -14, cond[0].upper(), ha="center", va="top", fontsize=8, color="#555555")
        ax.set_xticks(range(len(main_methods)))
        ax.set_xticklabels(main_methods, fontsize=8.5)
        ax.tick_params(axis="x", pad=16)
        ax.set_title(f"{retrieval} retrieval   (L = light, D = dark, 300 queries each)")
        ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#9c9c9c")
        ax.spines["bottom"].set_color("#9c9c9c")
        ax.tick_params(colors="#555555")
    axes[0].set_ylabel("failed queries")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=COLORS[c], label=f"{c}: {NAMES[c]}") for c in ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(FIG_DIR / "step7_failure_categories.png", dpi=200)
    plt.close(fig)

    print(order_note)
    print("\n".join(lines))
    print(f"\n{len(failures)} failed queries -> {OUT_DIR / 'failures.csv'}, failure_counts.md, failure_examples.csv,"
          f" figures/step7_failure_categories.png")


if __name__ == "__main__":
    main()
