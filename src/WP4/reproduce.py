"""
python -m src.WP4.reproduce # full: every localization run + all figures
python -m src.WP4.reproduce --from-csv # figures only: rebuild every table and figure from the committed
                                       # outputs/WP4/runs/*.csv (no GPU, no datasets, ~1 minute)
python -m src.WP4.reproduce --dry-run # print the stages and commands, run nothing
python -m src.WP4.reproduce --from-stage 4 # resume at stage 4 (numbers as printed by --dry-run)


"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

REPORT_GALLERY_ROWS = ["0", "1", "3", "8", "13"]

PREREQUISITES = [
    (Path("Dataset/events.h5"), "peanuts_light dataset", "download from rpg.ifi.uzh.ch/eds.html into Dataset/"),
    (Path("Dataset_Dark/events.h5"), "peanuts_dark dataset", "download 00_peanuts_dark into Dataset_Dark/"),
    (Path("outputs/SfM/known_poses"), "WP1 map", "python -m src.main"),
    (Path("outputs/WP3/sp_map"), "SuperPoint map", "python -m src.WP3.sp_map"),
]
COMMITTED_INPUTS = [
    (Path("outputs/WP4/runs"), "per-run tables"),
    (Path("outputs/WP4/event_gaps.csv"), "event gaps (made by compute_event_gaps)"),
]

STAGES = [
    ("localization runs (all of runs.yaml, skips finished ones)", "src.WP4.run_all", [], True, False),
    ("summary table", "src.WP4.summarize", [], True, True),
    ("Figures: window length", "src.WP4.plot_windows_length", [], True, True),
    ("Figure: representation", "src.WP4.plot_representation", [], True, True),
    ("Figures: fast motion", "src.WP4.plot_fast_motion", [], True, True),
    ("Figures: illumination", "src.WP4.plot_illumination", [], True, True),
    ("Failure analysis: event gaps (needs the event files)", "src.WP4.compute_event_gaps", [], True, False),
    ("Failure analysis: causes + figure", "src.WP4.classify_failures", [], True, True),
    ("Failure analysis: example gallery (needs datasets + E2VID)", "src.WP4.plot_failure_examples",
     ["--report", *REPORT_GALLERY_ROWS], True, False),
]

def check(items, mode):
    missing = [item for item in items if not item[0].exists()]
    for item in missing:
        how = f"  ->  {item[2]}" if len(item) > 2 else ""
        print(f"MISSING for {mode} mode: {item[1]} ({item[0]}){how}")
    return not missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-csv", action="store_true", help="figures only, from the committed per-run tables")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--from-stage", type=int, default=1)
    args = parser.parse_args()

    mode = "figures-only" if args.from_csv else "full"
    stages = [s for s in STAGES if (s[4] if args.from_csv else s[3])]
    print(f"WP4 reproduce, {mode} mode: {len(stages)} stages\n")
    for i, (name, module, extra, *_) in enumerate(stages, 1):
        marker = "skip" if i < args.from_stage else "    "
        print(f"  [{i}] {marker} {name}\n         python -m {module} {' '.join(extra)}".rstrip())
    if args.dry_run:
        return

    ok = check(COMMITTED_INPUTS, mode) if args.from_csv else check(PREREQUISITES, mode)
    if not ok:
        sys.exit("\nStopped: build or download the missing inputs first.")
    if not args.from_csv and not Path("third_party/checkpoints").exists():
        print("note: third_party/checkpoints/ not found; EI-Nexus downloads its weights on the first run.")

    timings = []
    for i, (name, module, extra, *_) in enumerate(stages, 1):
        if i < args.from_stage:
            continue
        print(f"\n=== [{i}/{len(stages)}] {name} ===")
        start = time.time()
        result = subprocess.run([sys.executable, "-m", module, *extra])
        minutes = (time.time() - start) / 60
        timings.append((i, name, minutes))
        if result.returncode != 0:
            print(f"\nStage {i} failed after {minutes:.1f} min. Fix it, then resume with --from-stage {i}"
                  + (" --from-csv" if args.from_csv else ""))
            sys.exit(result.returncode)

    print("\nAll stages done:")
    for i, name, minutes in timings:
        print(f"  [{i}] {minutes:6.1f} min  {name}")


if __name__ == "__main__":
    main()
