"""Minimal WP2 evaluation script: builds summary tables, plots, and failure panels from results.csv files.

Usage: python -m src.WP2.eval_wp2  ->  outputs/WP2/report/{summary.md, *.png}
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.constants import EVAL_RECALL_THRESHOLDS, OUTPUT_DIR, ROOT_DIR
from src.WP2.e2vid import E2VIDReconstructor
from src.WP3.events import EventReader, event_color_image
from src.WP3.geometry import FrameData, VirtualCamera

RUNS_DIR = OUTPUT_DIR / 'WP2' / 'localization'
OUT_DIR = OUTPUT_DIR / 'WP2' / 'report'


def load_run(name: str) -> list[dict] | None:
    path = RUNS_DIR / name / 'results.csv'
    if not path.is_file():
        return None
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ('t_s', 'speed_deg_s', 'num_events', 'map_gap_cm', 'map_gap_deg', 'ret_gap_cm', 'ret_gap_deg',
                  'num_matches', 'lift_coverage', 'num_2d3d', 'num_inliers', 'gt_inliers',
                  'pos_err_m', 'rot_err_deg', 'time_s'):
            r[k] = float(r[k])
        r['success'] = r['success'] == 'True'
    return rows


def recall(rows: list[dict], max_m: float = 0.05, max_deg: float = 5.0) -> float:
    return float(np.mean([r['success'] and r['pos_err_m'] < max_m and r['rot_err_deg'] < max_deg for r in rows]))


def metrics_row(label: str, rows: list[dict]) -> str:
    ok = [r for r in rows if r['success']]
    med_p = np.median([r['pos_err_m'] * 100 for r in ok]) if ok else np.nan
    med_r = np.median([r['rot_err_deg'] for r in ok]) if ok else np.nan
    med_inl = np.median([r['num_inliers'] for r in rows])
    med_ms = np.median([r['time_s'] * 1000 for r in rows])
    recs = ' | '.join(f'{recall(rows, m, d):.2f}' for m, d in EVAL_RECALL_THRESHOLDS)
    return f'| {label} | {recs} | {med_p:.1f} cm / {med_r:.2f} deg | {med_inl:.0f} | {med_ms:.0f} ms |'


def md_table(title: str, entries: list[tuple[str, str]]) -> str:
    lines = [f'## {title}', '',
             '| Run | R@2cm/2° | R@5cm/5° | R@10cm/10° | Median Error | Med. Inliers | Med. Time |',
             '|---|---|---|---|---|---|---|']
    for label, run_name in entries:
        rows = load_run(run_name)
        if rows is not None:
            lines.append(metrics_row(label, rows))
    return '\n'.join(lines)


def plot_window_sweep():
    ms_vals = [10, 20, 40, 80, 160]
    ev_vals = [50, 100, 200, 400]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)

    for ret, style in (('netvlad', 'o-'), ('oracle', 's--')):
        ys_ms = [recall(load_run(f'wp2_e2vid_{m}ms_s4_{ret}_spmap')) for m in ms_vals]
        ys_ev = [recall(load_run(f'wp2_e2vid_{e}kev_s4_{ret}_spmap')) for e in ev_vals]
        ax1.plot(ms_vals, ys_ms, style, label=f'E2VID ({ret})')
        ax2.plot(ev_vals, ys_ev, style, label=f'E2VID ({ret})')

    rgb_r = recall(load_run('wp2_rgb_netvlad_spmap'))
    for ax in (ax1, ax2):
        ax.axhline(rgb_r, color='gray', ls=':', label='RGB upper bound')
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax1.set(xscale='log', xticks=ms_vals, xticklabels=[str(m) for m in ms_vals],
            xlabel='Fixed time window [ms]', ylabel='Recall @ 5 cm / 5°', title='Time-window sweep')
    ax2.set(xscale='log', xticks=ev_vals, xticklabels=[f'{e}k' for e in ev_vals],
            xlabel='Fixed event count [events]', title='Event-count sweep')
    for ax in (ax1, ax2):
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'window_sweep.png', dpi=150)
    plt.close(fig)


def plot_viewpoint_gap():
    strides = [1, 2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for mode, label, style in (('e2vid_40ms_s4', 'WP2 E2VID (40 ms, oracle)', 'o-'),
                               ('rgb', 'RGB upper bound (oracle)', 's--')):
        gaps, recs = [], []
        for s in strides:
            suffix = f'_stride{s}' if s > 1 else ''
            rows = load_run(f'wp2_{mode}_oracle_spmap{suffix}')
            if rows:
                gaps.append(np.median([r['map_gap_cm'] for r in rows]))
                recs.append(recall(rows))
        ax.plot(gaps, recs, style, label=label)
    ax.set(xscale='log', xticks=[1, 2, 5, 10, 20, 30], xticklabels=['1', '2', '5', '10', '20', '30'],
           xlabel='Median gap query → nearest map keyframe [cm]',
           ylabel='Recall @ 5 cm / 5°', ylim=(0.0, 1.05), title='Robustness to viewpoint gap (map stride 1–32)')
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'viewpoint_gap.png', dpi=150)
    plt.close(fig)


def plot_failure_cases():
    """Visual panel: 2 worst light failures (NetVLAD) + 3 dark failures (oracle)."""
    cam, recon = VirtualCamera(), E2VIDReconstructor()
    fd_light = FrameData.load()
    fd_dark = FrameData.load_sequence(ROOT_DIR / 'Dataset_Dark')

    cases = []
    for tag, run_name, qd, n_pick in (
        ('Light (NetVLAD)', 'wp2_e2vid_40ms_s4_netvlad_spmap', fd_light, 2),
        ('Dark (Oracle)', 'Dataset_Dark_wp2_e2vid_40ms_s4_oracle_spmap', fd_dark, 3),
    ):
        rows = load_run(run_name)
        if not rows:
            continue
        failed = [r for r in rows if not (r['success'] and r['pos_err_m'] < 0.05 and r['rot_err_deg'] < 5.0)]
        failed.sort(key=lambda r: (r['success'], -r['pos_err_m']))
        for r in failed[:n_pick]:
            cases.append((tag, r, qd))

    if not cases:
        return

    readers = {'light': EventReader(fd_light.dataset_dir / 'events.h5'),
               'dark': EventReader(fd_dark.dataset_dir / 'events.h5')}
    fig, axes = plt.subplots(len(cases), 4, figsize=(14, 2.7 * len(cases)))
    if len(cases) == 1:
        axes = axes[None]
    for row_idx, (tag, r, qd) in enumerate(cases):
        qi = int(np.where(qd.names == r['query'])[0][0])
        rd = readers['dark' if qd is fd_dark else 'light']
        ev = cam.events(rd.window_by_time(qd.t_us(qi), 40.0))
        rgb_q = cam.image(qd.names[qi], images_dir=qd.images_dir)
        e2vid_q = recon.reconstruct(ev, cam.size, steps=4)
        kf_name = r['keyframes'].split()[0]
        kf_img = cam.image(kf_name)
        err_str = f'{r["pos_err_m"] * 100:.1f} cm / {r["rot_err_deg"]:.1f}°' if r['success'] else 'PnP FAIL'
        panels = [
            (rgb_q, f'{tag}: {r["query"]}\nRGB ({r["speed_deg_s"]:.0f} deg/s)'),
            (event_color_image(ev, cam.size), f'Events (40 ms, {len(ev) // 1000}k)'),
            (e2vid_q, f'E2VID -> {err_str}\n({int(r["num_inliers"])} inl, {int(r["gt_inliers"])} GT-inl)'),
            (kf_img, f'Top-1 retrieved map KF\n{kf_name} (gap {r["ret_gap_cm"]:.1f} cm)'),
        ]
        for ax, (im, title) in zip(axes[row_idx], panels):
            ax.imshow(im, cmap='gray' if im.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_title(title, fontsize=8.5)
            ax.axis('off')
    for rd in readers.values():
        rd.close()
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'failure_cases.png', dpi=140)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sections = [
        '# WP2 Evaluation Summary (100 queries, SuperPoint map)',
        md_table('1. Window Duration & E2VID Steps (01_peanuts_light)', [
            ('RGB upper bound (NetVLAD)', 'wp2_rgb_netvlad_spmap'),
            ('RGB upper bound (Oracle)', 'wp2_rgb_oracle_spmap'),
            ('E2VID 10 ms, 4 steps (NetVLAD)', 'wp2_e2vid_10ms_s4_netvlad_spmap'),
            ('E2VID 20 ms, 4 steps (NetVLAD)', 'wp2_e2vid_20ms_s4_netvlad_spmap'),
            ('E2VID 40 ms, 4 steps (NetVLAD)', 'wp2_e2vid_40ms_s4_netvlad_spmap'),
            ('E2VID 80 ms, 4 steps (NetVLAD)', 'wp2_e2vid_80ms_s4_netvlad_spmap'),
            ('E2VID 160 ms, 4 steps (NetVLAD)', 'wp2_e2vid_160ms_s4_netvlad_spmap'),
            ('E2VID 40 ms, 1 step (NetVLAD)', 'wp2_e2vid_40ms_s1_netvlad_spmap'),
            ('E2VID 10 ms, 4 steps (Oracle)', 'wp2_e2vid_10ms_s4_oracle_spmap'),
            ('E2VID 20 ms, 4 steps (Oracle)', 'wp2_e2vid_20ms_s4_oracle_spmap'),
            ('E2VID 40 ms, 4 steps (Oracle)', 'wp2_e2vid_40ms_s4_oracle_spmap'),
            ('E2VID 80 ms, 4 steps (Oracle)', 'wp2_e2vid_80ms_s4_oracle_spmap'),
            ('E2VID 160 ms, 4 steps (Oracle)', 'wp2_e2vid_160ms_s4_oracle_spmap'),
            ('E2VID 40 ms, 1 step (Oracle)', 'wp2_e2vid_40ms_s1_oracle_spmap'),
        ]),
        md_table('2. Fixed Event-Count Windows (01_peanuts_light, 4 steps)', [
            ('E2VID 50k ev (NetVLAD)', 'wp2_e2vid_50kev_s4_netvlad_spmap'),
            ('E2VID 100k ev (NetVLAD)', 'wp2_e2vid_100kev_s4_netvlad_spmap'),
            ('E2VID 200k ev (NetVLAD)', 'wp2_e2vid_200kev_s4_netvlad_spmap'),
            ('E2VID 400k ev (NetVLAD)', 'wp2_e2vid_400kev_s4_netvlad_spmap'),
            ('E2VID 50k ev (Oracle)', 'wp2_e2vid_50kev_s4_oracle_spmap'),
            ('E2VID 100k ev (Oracle)', 'wp2_e2vid_100kev_s4_oracle_spmap'),
            ('E2VID 200k ev (Oracle)', 'wp2_e2vid_200kev_s4_oracle_spmap'),
            ('E2VID 400k ev (Oracle)', 'wp2_e2vid_400kev_s4_oracle_spmap'),
        ]),
        md_table('3. Viewpoint Gap via Map Stride (01_peanuts_light)', [
            (f'E2VID 40 ms, stride {s} (Oracle)', f'wp2_e2vid_40ms_s4_oracle_spmap' + (f'_stride{s}' if s > 1 else ''))
            for s in (1, 2, 4, 8, 16, 32)
        ] + [
            (f'RGB, stride {s} (Oracle)', f'wp2_rgb_oracle_spmap' + (f'_stride{s}' if s > 1 else ''))
            for s in (1, 2, 4, 8, 16, 32)
        ] + [
            ('E2VID 40 ms, stride 4 (NetVLAD)', 'wp2_e2vid_40ms_s4_netvlad_spmap_stride4'),
            ('RGB, stride 4 (NetVLAD)', 'wp2_rgb_netvlad_spmap_stride4'),
        ]),
        md_table('4. Cross-Illumination (00_peanuts_dark → 01_peanuts_light map)', [
            ('Dark RGB (Oracle)', 'Dataset_Dark_wp2_rgb_oracle_spmap'),
            ('Dark RGB (NetVLAD)', 'Dataset_Dark_wp2_rgb_netvlad_spmap'),
            ('Dark E2VID 40 ms (Oracle)', 'Dataset_Dark_wp2_e2vid_40ms_s4_oracle_spmap'),
            ('Dark E2VID 40 ms (NetVLAD)', 'Dataset_Dark_wp2_e2vid_40ms_s4_netvlad_spmap'),
            ('Dark E2VID 40 ms + comb flicker (Oracle)', 'Dataset_Dark_wp2_e2vid_40ms_s4_oracle_spmap_flicker-comb'),
            ('Dark E2VID 40 ms + gate flicker (Oracle)', 'Dataset_Dark_wp2_e2vid_40ms_s4_oracle_spmap_flicker-gate'),
            ('Dark E2VID 100k ev (Oracle)', 'Dataset_Dark_wp2_e2vid_100kev_s4_oracle_spmap'),
        ]),
    ]
    text = '\n\n'.join(sections) + '\n'
    (OUT_DIR / 'summary.md').write_text(text)
    plot_window_sweep()
    plot_viewpoint_gap()
    plot_failure_cases()
    print(text)


if __name__ == '__main__':
    main()
