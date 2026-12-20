import csv
from pathlib import Path

import numpy as np

from src.WP3.events import EventReader

RUNS_DIR = Path("outputs/WP4/runs")
OUT = Path("outputs/WP4/event_gaps.csv")
CONDITIONS = {
    "light": ("light300_wp2_rgb_oracle_spmap", Path("Dataset")),
    "dark": ("dark300_wp2_rgb_oracle_spmap", Path("Dataset_Dark")),
}
WINDOWS = {"40ms": {"duration_ms": 40.0}, "5ms": {"duration_ms": 5.0}, "800kev": {"num_events": 800_000}}


def timestamps_us(ev):
    """The timestamp array of an EventWindow, whatever the field is called."""
    for name in ("t", "ts", "timestamps", "time", "t_us"):
        if hasattr(ev, name):
            return np.asarray(getattr(ev, name), dtype=np.int64)
    raise SystemExit(f"Can't find the timestamps in EventWindow. Its fields: {[a for a in dir(ev) if not a.startswith('_')]}")


def main():
    rows = []
    for cond, (run, folder) in CONDITIONS.items():
        path = RUNS_DIR / f"{run}.csv"
        if not path.exists():
            print(f"missing {path}, skipping {cond}")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            queries = [(r["query"], float(r["t_s"])) for r in csv.DictReader(f)]
        with EventReader(folder / "events.h5") as reader:
            for i, (query, t_s) in enumerate(queries):
                t_end_us = int(round(t_s * 1e6))
                for key, kw in WINDOWS.items():
                    ev = reader.window(t_end_us, **kw)
                    t = np.sort(timestamps_us(ev))
                    n = len(t)
                    if n == 0:
                        max_gap_ms = float("inf")
                    else:
                        start = t_end_us - int(kw["duration_ms"] * 1000) if "duration_ms" in kw else t[0]
                        edges = np.concatenate([[start], t, [t_end_us]])
                        max_gap_ms = float(np.diff(edges).max() / 1000.0)
                    rows.append({"condition": cond, "query": query, "window": key, "num_events": n,
                                 "max_event_gap_ms": max_gap_ms})
                if (i + 1) % 50 == 0:
                    print(f"  {cond}: {i + 1}/{len(queries)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "query", "window", "num_events", "max_event_gap_ms"])
        w.writeheader()
        w.writerows(rows)
    empty = np.mean([r["num_events"] == 0 for r in rows]) if rows else 0
    if empty > 0.5:
        print("WARNING: most windows are empty - the query time (t_s * 1e6) probably doesn't match the event "
              "timestamps' unit or origin. Check how run_localization computes t_end_us.")
    gaps = np.array([r["max_event_gap_ms"] for r in rows])
    print(f"{len(rows)} windows -> {OUT}. Windows with a gap over 5 ms: {(gaps > 5).sum()}")


if __name__ == "__main__":
    main()
