import json
import math
import shutil
from pathlib import Path

import csv

import numpy as np
import yaml

CONFIG = Path(__file__).with_name("runs.yaml")
OUT_DIR = Path("outputs/WP4")


POS_CANDIDATES = [
    ("pos_err_cm", 1), ("err_pos_cm", 1), ("t_err_cm", 1), ("err_t_cm", 1), ("pos_error_cm", 1),
    ("position_error_cm", 1), ("trans_err_cm", 1),
    ("pos_err_m", 100), ("err_pos_m", 100), ("t_err_m", 100), ("err_t_m", 100), ("pos_error_m", 100),
    ("position_error_m", 100), ("trans_err_m", 100),
]
ROT_CANDIDATES = ["rot_err_deg", "err_rot_deg", "r_err_deg", "err_r_deg", "rot_error_deg",
                  "rotation_error_deg", "angle_err_deg"]


def read_csv(path):
    """results.csv -> (column names, dict of column -> list of strings)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    columns = list(rows[0].keys()) if rows else []
    return columns, {c: [r[c] for r in rows] for c in columns}


def to_float(values):
    out = []
    for v in values:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(np.nan)
    return np.array(out, dtype=float)


def find_error_columns(columns, col_cfg, run_name):
    pos, scale, rot = col_cfg.get("pos_err"), col_cfg.get("pos_err_to_cm", 1), col_cfg.get("rot_err")
    if pos is None:
        for name, factor in POS_CANDIDATES:
            if name in columns:
                pos, scale = name, factor
                break
    if rot is None:
        rot = next((c for c in ROT_CANDIDATES if c in columns), None)
    if pos not in columns or rot not in columns:
        raise SystemExit(
            f"\nCould not find the pose-error columns in {run_name}/results.csv.\n"
            f"Available columns: {columns}\n"
            f"Set them in runs.yaml under 'columns:' (pos_err, pos_err_to_cm, rot_err) and run again."
        )
    return pos, scale, rot


def describe_run(run):
    """Turn script + args into columns that the plots can filter on."""
    a = run.get("args") or {}
    wp = "wp2" if ".WP2." in run["script"] else "wp3"
    method = f"{wp}_{a.get('mode')}"
    if "window-events" in a:
        window_type, window_value = "count", a["window-events"] / 1000
    else:
        window_type, window_value = "time", a.get("window-ms", 40)
    steps = a.get("e2vid-steps", 4) if method == "wp2_e2vid" else ""
    variant = a.get("variant", "MVSEC_SP_LG") if wp == "wp3" else ""
    rank_time = bool(a.get("rank-time", False))
    if method == "wp2_e2vid":
        representation = f"E2VID, {steps} steps"
    elif method == "wp3_events":
        representation = variant + (" + rank-time" if rank_time else "")
    else:
        representation = "frame"
    return {
        "name": run["name"],
        "method": method,
        "representation": representation,
        "e2vid_steps": steps,
        "variant": variant,
        "rank_time": rank_time,
        "retrieval": a.get("retrieval", "oracle"),
        "window_type": window_type,
        "window_value": window_value,
        "query_dataset": a.get("query-dataset", "Dataset"),
        "tags": ",".join(run.get("tags") or []),
        "args": json.dumps(a, sort_keys=True),
    }


def summarize_run(data, pos_col, scale, rot_col, thresholds, speed_edges):
    pos = to_float(data[pos_col]) * scale
    rot = to_float(data[rot_col])
    pos_f = np.where(np.isnan(pos), np.inf, pos)
    rot_f = np.where(np.isnan(rot), np.inf, rot)
    row = {"n": len(pos)}
    for cm, deg in thresholds:
        row[f"recall_{cm:g}cm"] = float(((pos_f <= cm) & (rot_f <= deg)).mean())
    main_cm, main_deg = thresholds[1]
    ok = (pos_f <= main_cm) & (rot_f <= main_deg)
    row["n_failed"] = int((~ok).sum())
    row["median_pos_cm"] = float(np.nanmedian(pos)) if np.isfinite(pos).any() else np.nan
    row["median_rot_deg"] = float(np.nanmedian(rot)) if np.isfinite(rot).any() else np.nan
    for col in ["num_events", "num_matches", "num_inliers", "num_2d3d"]:
        if col in data:
            row[f"median_{col}"] = float(np.nanmedian(to_float(data[col])))
    if "speed_deg_s" in data:
        speed = to_float(data["speed_deg_s"])
        for lo, hi in zip(speed_edges[:-1], speed_edges[1:]):
            label = f"{lo:g}-{hi:g}" if math.isfinite(hi) else f">={lo:g}"
            mask = (speed >= lo) & (speed < hi)
            row[f"n_speed_{label}"] = int(mask.sum())
            row[f"recall_{main_cm:g}cm_speed_{label}"] = float(ok[mask].mean()) if mask.any() else np.nan
    return row


def fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.3g}"
    return str(v)


def to_markdown(rows, columns):
    """Markdown table without extra packages."""
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    m = cfg["metrics"]
    thresholds = sorted([tuple(m["also"][0]), tuple(m["main"]), tuple(m["also"][1])])
    speed_edges = [float(x) for x in cfg["speed_bins_deg_s"]]
    col_cfg = cfg.get("columns") or {}
    expected_n = cfg["reference"].get("n_queries")

    rows, missing = [], []
    (OUT_DIR / "runs").mkdir(parents=True, exist_ok=True)
    for run in cfg["runs"]:
        csv_path = Path(cfg["output_dirs"][run["script"]]) / run["name"] / "results.csv"
        committed = OUT_DIR / "runs" / f"{run['name']}.csv"
        if csv_path.exists():
            shutil.copyfile(csv_path, committed)
        elif committed.exists():
            csv_path = committed
        else:
            missing.append(run["name"])
            continue
        columns, data = read_csv(csv_path)
        pos_col, scale, rot_col = find_error_columns(columns, col_cfg, run["name"])
        row = {**describe_run(run), **summarize_run(data, pos_col, scale, rot_col, thresholds, speed_edges)}
        if (expected_n and row["query_dataset"] == "Dataset" and row["n"] != expected_n
                and "num-queries" not in (run.get("args") or {})):
            print(f"WARNING: {run['name']} has {row['n']} queries, expected {expected_n}")
        rows.append(row)

    if not rows:
        raise SystemExit("No results found. Check output_dirs in runs.yaml.")
    print(f"Error columns used: position = '{pos_col}' (x{scale} -> cm), rotation = '{rot_col}'")

    all_columns = []
    for r in rows:
        all_columns += [c for c in r if c not in all_columns]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: ("" if isinstance(r.get(c), float) and math.isnan(r[c]) else r.get(c, ""))
                             for c in all_columns})

    show = ["name", "method", "representation", "retrieval", "window_type", "window_value", "n"] + \
           [f"recall_{cm:g}cm" for cm, _ in thresholds] + \
           ["median_pos_cm", "median_rot_deg", "n_failed"]
    show += [c for c in all_columns if c.startswith("n_speed_")]
    (OUT_DIR / "summary.md").write_text(to_markdown(rows, show) + "\n", encoding="utf-8")

    print(f"{len(rows)} runs summarized -> {OUT_DIR / 'summary.csv'}, {OUT_DIR / 'summary.md'}")
    if missing:
        print(f"{len(missing)} runs not run yet: " + ", ".join(missing))


if __name__ == "__main__":
    main()
