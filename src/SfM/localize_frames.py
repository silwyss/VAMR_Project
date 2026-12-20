"""Localizes the held-out RGB frames against the reference map (the upper reference for the event relocalization).

Uses the WP2 pipeline (src/WP2/run_localization.py --mode rgb): retrieval, SuperPoint + LightGlue, PnP + LO-RANSAC on the
SuperPoint map (src/WP3/sp_map.py), which is triangulated from the WP1 keyframes with their ground-truth poses.
Only missing or outdated results are computed. eval_map.py reads them and writes the report table.
"""
import subprocess
import sys

import h5py

from src.constants import EVAL_LOC_NUM_QUERIES, EVAL_LOC_RUNS, OUTPUT_DIR, ROOT_DIR
from src.SfM.build_map import load_frame_split

SP_MAP_DIR = OUTPUT_DIR / 'WP3' / 'sp_map'
SP_MAP_POINTS = SP_MAP_DIR / 'model' / 'points3D.bin'
LOCALIZATION_DIR = OUTPUT_DIR / 'WP2' / 'localization'


def results_file(name: str):
    return LOCALIZATION_DIR / name / 'results.csv'


def sp_map_is_current() -> bool:
    """The SuperPoint map exists, is complete and was built from the current keyframes."""
    features = SP_MAP_DIR / 'features.h5'
    if not features.is_file() or not SP_MAP_POINTS.is_file() or SP_MAP_POINTS.stat().st_mtime < features.stat().st_mtime:
        return False
    with h5py.File(features, 'r') as f:
        return set(f.keys()) == set(load_frame_split()[0])


def results_are_current(name: str) -> bool:
    path = results_file(name)
    return sp_map_is_current() and path.is_file() and path.stat().st_mtime > SP_MAP_POINTS.stat().st_mtime


def _command(name: str, retrieval: str, map_stride: int) -> list[str]:
    return [sys.executable, '-m', 'src.WP2.run_localization', '--mode', 'rgb', '--map', 'sp', '--retrieval', retrieval,
            '--map-stride', str(map_stride), '--num-queries', str(EVAL_LOC_NUM_QUERIES), '--name', name]


def localize_held_out_frames():
    if not sp_map_is_current():
        print('Building the SuperPoint map ...', flush=True)
        subprocess.run([sys.executable, '-m', 'src.WP3.sp_map'], cwd=ROOT_DIR, check=True)

    todo = [run for run in EVAL_LOC_RUNS if not results_are_current(run[0])]
    # The first run fills the shared NetVLAD keyframe cache, the others only read it and can run in parallel.
    for batch in (todo[:1], todo[1:]):
        procs = []
        for run in batch:
            print(f'Localizing held-out frames: {run[0]}', flush=True)
            log = results_file(run[0]).with_name('log.txt')
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, 'w') as f:
                procs.append((run[0], log, subprocess.Popen(_command(*run), cwd=ROOT_DIR, stdout=f,
                                                            stderr=subprocess.STDOUT)))
        failed = [f'{name} (see {log})' for name, log, p in procs if p.wait() != 0]
        if failed:
            raise RuntimeError(f'Localization failed: {", ".join(failed)}')


if __name__ == '__main__':
    localize_held_out_frames()
