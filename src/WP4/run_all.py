"""
    python -m src.WP4.run_all                 # run every run whose output folder doesn't exist yet
    python -m src.WP4.run_all --dry-run       # only print the commands
    python -m src.WP4.run_all --tag step3     # only runs with this tag (still skips existing ones)
    python -m src.WP4.run_all --only NAME ... # run only these runs (even if they exist)
    python -m src.WP4.run_all --force         # re-run everything
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

CONFIG = Path(__file__).with_name("runs.yaml")


def build_command(run):
    cmd = [sys.executable, "-m", run["script"]]
    for key, value in (run.get("args") or {}).items():
        flag = f"--{key}"
        if value is True:
            cmd.append(flag)
        elif value is False or value is None:
            continue
        else:
            cmd += [flag, str(value)]
    cmd += ["--name", run["name"]]
    return cmd


def already_done(run, output_dirs):
    out_dir = output_dirs.get(run["script"])
    return out_dir is not None and (Path(out_dir) / run["name"] / "results.csv").exists()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    runs = cfg["runs"]
    output_dirs = cfg.get("output_dirs", {})

    names = [r["name"] for r in runs]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        sys.exit(f"Duplicate run names in config: {sorted(duplicates)}")
    if args.only:
        unknown = set(args.only) - set(names)
        if unknown:
            sys.exit(f"Unknown run names: {sorted(unknown)}")
        runs = [r for r in runs if r["name"] in args.only]
    if args.tag:
        runs = [r for r in runs if args.tag in (r.get("tags") or [])]

    failed = []
    for i, run in enumerate(runs, 1):
        cmd = build_command(run)
        printable = " ".join(cmd[1:])
        skip = already_done(run, output_dirs) and not args.force and not args.only
        status = "skip (exists)" if skip else ("dry-run" if args.dry_run else "run")
        print(f"[{i}/{len(runs)}] {run['name']}: {status}\n    python {printable}")
        if skip or args.dry_run:
            continue
        start = time.time()
        result = subprocess.run(cmd)
        minutes = (time.time() - start) / 60
        if result.returncode != 0:
            print(f"    FAILED after {minutes:.1f} min (exit code {result.returncode})")
            failed.append(run["name"])
        else:
            print(f"    done in {minutes:.1f} min")

    if failed:
        sys.exit(f"Failed runs: {failed}")


if __name__ == "__main__":
    main()
