"""Minimal head-to-head comparison of WP2 (E2VID + hloc) vs WP3 (EI-Nexus) on identical queries & map.

Usage: python -m src.WP2.compare_wp2_wp3  ->  outputs/WP2/comparison/{comparison.md, *.png}
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.constants import EVAL_RECALL_THRESHOLDS, OUTPUT_DIR

WP2_DIR = OUTPUT_DIR / 'WP2' / 'localization'
WP3_DIR = OUTPUT_DIR / 'WP3' / 'localization'
OUT_DIR = OUTPUT_DIR / 'WP2' / 'comparison'


def load_csv(base: Path, name: str) -> list[dict] | None:
    p = base / name / 'results.csv'
    if not p.is_file():
        return None
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k in ('speed_deg_s', 'map_gap_cm', 'ret_gap_cm', 'num_inliers', 'pos_err_m', 'rot_err_deg', 'time_s'):
            r[k] = float(r[k])
        r['success'] = r['success'] == 'True'
    return rows


def recall(rows: list[dict], max_m: float = 0.05, max_deg: float = 5.0) -> float:
    return float(np.mean([r['success'] and r['pos_err_m'] < max_m and r['rot_err_deg'] < max_deg for r in rows]))


def fmt_row(label: str, rows: list[dict]) -> str:
    ok = [r for r in rows if r['success']]
    med_p = np.median([r['pos_err_m'] * 100 for r in ok]) if ok else np.nan
    med_r = np.median([r['rot_err_deg'] for r in ok]) if ok else np.nan
    med_inl = np.median([r['num_inliers'] for r in rows])
    med_ms = np.median([r['time_s'] * 1000 for r in rows])
    recs = ' | '.join(f'{recall(rows, m, d):.2f}' for m, d in EVAL_RECALL_THRESHOLDS)
    return f'| {label} | {recs} | {med_p:.1f} cm / {med_r:.2f}° | {med_inl:.0f} | {med_ms:.0f} ms |'


def md_table(title: str, items: list[tuple[str, Path, str]]) -> str:
    lines = [f'## {title}', '',
             '| Method / Setting | R@2cm/2° | R@5cm/5° | R@10cm/10° | Median Error | Med. Inliers | Med. Time |',
             '|---|---|---|---|---|---|---|']
    for label, base, name in items:
        rows = load_csv(base, name)
        if rows is not None:
            lines.append(fmt_row(label, rows))
    return '\n'.join(lines)


def plot_overview():
    scenarios = [
        ('Light\n(Oracle)',
         (WP2_DIR, 'wp2_rgb_oracle_spmap'),
         (WP2_DIR, 'wp2_e2vid_40ms_s4_oracle_spmap'),
         (WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap')),
        ('Light\n(NetVLAD)',
         (WP2_DIR, 'wp2_rgb_netvlad_spmap'),
         (WP2_DIR, 'wp2_e2vid_40ms_s4_netvlad_spmap'),
         (WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap_netvlad')),
        ('Light\n(Best Ret.)',
         (WP2_DIR, 'wp2_rgb_netvlad_spmap'),
         (WP2_DIR, 'wp2_e2vid_400kev_s4_netvlad_spmap'),
         (WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap_einexus')),
        ('Sparse Map\n(Stride 32)',
         (WP2_DIR, 'wp2_rgb_oracle_spmap_stride32'),
         (WP2_DIR, 'wp2_e2vid_40ms_s4_oracle_spmap_stride32'),
         (WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap_stride32')),
        ('Dark → Light\n(Oracle)',
         (WP2_DIR, 'Dataset_Dark_wp2_rgb_oracle_spmap'),
         (WP2_DIR, 'Dataset_Dark_wp2_e2vid_40ms_s4_oracle_spmap'),
         (WP3_DIR, 'Dataset_Dark_E1_events_40ms_MVSEC_SP_LG_spmap')),
    ]
    labels = [s[0] for s in scenarios]
    rgb = [recall(load_csv(*s[1])) for s in scenarios]
    wp2 = [recall(load_csv(*s[2])) for s in scenarios]
    wp3 = [recall(load_csv(*s[3])) for s in scenarios]

    x, w = np.arange(len(labels)), 0.26
    fig, ax = plt.subplots(figsize=(9.0, 4.3))
    for offset, vals, name, color in (
        (-w, rgb, 'RGB Upper Bound', '#7f8c8d'),
        (0.0, wp2, 'WP2: E2VID + hloc', '#1f77b4'),
        (+w, wp3, 'WP3: EI-Nexus', '#ff7f0e'),
    ):
        bars = ax.bar(x + offset, vals, w, label=name, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x, labels)
    ax.set(ylabel='Recall @ 5 cm / 5°', ylim=(0.0, 1.12), title='WP2 (E2VID + hloc) vs. WP3 (EI-Nexus) — Headline Comparison')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='upper right', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'wp2_vs_wp3_overview.png', dpi=150)
    plt.close(fig)


def plot_windows():
    ms_vals = [10, 20, 40, 80, 160]
    ev_vals = [50, 100, 200, 400]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)

    series = [
        ('WP2 E2VID (Oracle)', 'o-', '#1f77b4',
         [recall(load_csv(WP2_DIR, f'wp2_e2vid_{m}ms_s4_oracle_spmap')) for m in ms_vals],
         [recall(load_csv(WP2_DIR, f'wp2_e2vid_{e}kev_s4_oracle_spmap')) for e in ev_vals]),
        ('WP2 E2VID (NetVLAD)', 'o--', '#1f77b4',
         [recall(load_csv(WP2_DIR, f'wp2_e2vid_{m}ms_s4_netvlad_spmap')) for m in ms_vals],
         [recall(load_csv(WP2_DIR, f'wp2_e2vid_{e}kev_s4_netvlad_spmap')) for e in ev_vals]),
        ('WP3 EI-Nexus (Oracle)', 's-', '#ff7f0e',
         [recall(load_csv(WP3_DIR, f'E1_events_{m}ms_MVSEC_SP_LG_spmap')) for m in ms_vals],
         [recall(load_csv(WP3_DIR, f'E1_events_40ms_MVSEC_SP_LG_spmap_{e}kev')) for e in ev_vals]),
    ]
    for label, style, color, y_ms, y_ev in series:
        ax1.plot(ms_vals, y_ms, style, color=color, label=label)
        ax2.plot(ev_vals, y_ev, style, color=color, label=label)

    ax1.set(xscale='log', xticks=ms_vals, xticklabels=[str(m) for m in ms_vals],
            xlabel='Fixed time window [ms]', ylabel='Recall @ 5 cm / 5°', title='Fixed time-window sweep')
    ax2.set(xscale='log', xticks=ev_vals, xticklabels=[f'{e}k' for e in ev_vals],
            xlabel='Fixed event count [events]', title='Fixed event-count sweep')
    for ax in (ax1, ax2):
        ax.axhline(1.0, color='gray', ls=':', label='RGB upper bound')
        ax.set_ylim(0.0, 1.06)
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'wp2_vs_wp3_windows.png', dpi=150)
    plt.close(fig)


def plot_viewpoint_gap():
    strides = [1, 2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    configs = [
        ('RGB Upper Bound (Oracle)', 's--', '#7f8c8d', WP2_DIR, 'wp2_rgb_oracle_spmap'),
        ('WP2: E2VID 40 ms (Oracle)', 'o-', '#1f77b4', WP2_DIR, 'wp2_e2vid_40ms_s4_oracle_spmap'),
        ('WP3: EI-Nexus 40 ms (Oracle)', '^-', '#ff7f0e', WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap'),
    ]
    for label, style, color, base, prefix in configs:
        gaps, recs = [], []
        for s in strides:
            rows = load_csv(base, prefix + (f'_stride{s}' if s > 1 else ''))
            if rows:
                gaps.append(np.median([r['map_gap_cm'] for r in rows]))
                recs.append(recall(rows))
        ax.plot(gaps, recs, style, color=color, lw=2.0, label=label)

    ax.set(xscale='log', xticks=[1, 2, 5, 10, 20, 30], xticklabels=['1', '2', '5', '10', '20', '30'],
           xlabel='Median gap query → nearest available keyframe [cm]',
           ylabel='Recall @ 5 cm / 5°', ylim=(0.0, 1.06),
           title='Viewpoint-Gap Robustness (Map Stride 1–32)')
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'wp2_vs_wp3_viewpoint_gap.png', dpi=150)
    plt.close(fig)


def plot_speed_breakdown():
    runs = [
        ('RGB (NetVLAD)', '#7f8c8d', load_csv(WP2_DIR, 'wp2_rgb_netvlad_spmap')),
        ('WP2 E2VID (Oracle)', '#1f77b4', load_csv(WP2_DIR, 'wp2_e2vid_40ms_s4_oracle_spmap')),
        ('WP2 E2VID (NetVLAD)', '#6baed6', load_csv(WP2_DIR, 'wp2_e2vid_40ms_s4_netvlad_spmap')),
        ('WP3 EI-Nexus (Oracle)', '#ff7f0e', load_csv(WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap')),
        ('WP3 EI-Nexus (EI-Ret.)', '#fdae6b', load_csv(WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap_einexus')),
    ]
    speeds = np.array([r['speed_deg_s'] for r in runs[0][2]])
    e = np.percentile(speeds, [100 / 3, 200 / 3])
    groups = [(f'Slow\n(<{e[0]:.0f}°/s)', -np.inf, e[0]),
              (f'Medium\n({e[0]:.0f}–{e[1]:.0f}°/s)', e[0], e[1]),
              (f'Fast\n(≥{e[1]:.0f}°/s)', e[1], np.inf)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x, w = np.arange(len(groups)), 0.15
    for idx, (label, color, rows) in enumerate(runs):
        off = (idx - (len(runs) - 1) / 2) * w
        recs, errs = [], []
        for _, lo, hi in groups:
            sel = [r for r in rows if lo <= r['speed_deg_s'] < hi]
            recs.append(recall(sel))
            ok = [r['pos_err_m'] * 100 for r in sel if r['success']]
            errs.append(np.median(ok) if ok else np.nan)
        ax1.bar(x + off, recs, w, label=label, color=color)
        ax2.bar(x + off, errs, w, label=label, color=color)

    ax1.set_xticks(x, [g[0] for g in groups])
    ax2.set_xticks(x, [g[0] for g in groups])
    ax1.set(ylabel='Recall @ 5 cm / 5°', ylim=(0.0, 1.08), title='Recall by motion speed (40 ms)')
    ax2.set(ylabel='Median position error [cm]', ylim=(0.0, 1.55), title='Median position error by motion speed')
    for ax in (ax1, ax2):
        ax.grid(axis='y', alpha=0.3)
    ax2.legend(fontsize=7.5, loc='upper left', ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'wp2_vs_wp3_speed.png', dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sections = [
        '# WP2 (E2VID + hloc) vs. WP3 (EI-Nexus) Comparison (100 queries, SuperPoint map)',
        md_table('1. Headline Comparison (40 ms default)', [
            ('RGB Upper Bound (Oracle)', WP2_DIR, 'wp2_rgb_oracle_spmap'),
            ('RGB Upper Bound (NetVLAD)', WP2_DIR, 'wp2_rgb_netvlad_spmap'),
            ('WP2: E2VID 40 ms (Oracle)', WP2_DIR, 'wp2_e2vid_40ms_s4_oracle_spmap'),
            ('WP2: E2VID 40 ms (NetVLAD)', WP2_DIR, 'wp2_e2vid_40ms_s4_netvlad_spmap'),
            ('WP2: E2VID 400k ev (NetVLAD)', WP2_DIR, 'wp2_e2vid_400kev_s4_netvlad_spmap'),
            ('WP3: EI-Nexus 40 ms (Oracle)', WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap'),
            ('WP3: EI-Nexus 40 ms (NetVLAD)', WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap_netvlad'),
            ('WP3: EI-Nexus 40 ms (EI-Nexus Ret.)', WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap_einexus'),
        ]),
        md_table('2. Time-Window & Event-Count Sweeps (Oracle)', [
            (f'WP2 E2VID {m} ms', WP2_DIR, f'wp2_e2vid_{m}ms_s4_oracle_spmap') for m in (10, 20, 40, 80, 160)
        ] + [
            (f'WP3 EI-Nexus {m} ms', WP3_DIR, f'E1_events_{m}ms_MVSEC_SP_LG_spmap') for m in (10, 20, 40, 80, 160)
        ] + [
            (f'WP2 E2VID {e}k ev', WP2_DIR, f'wp2_e2vid_{e}kev_s4_oracle_spmap') for e in (50, 100, 200, 400)
        ] + [
            (f'WP3 EI-Nexus {e}k ev', WP3_DIR, f'E1_events_40ms_MVSEC_SP_LG_spmap_{e}kev') for e in (50, 100, 200, 400)
        ]),
        md_table('3. Sparse Map / Viewpoint Gap (Stride 1–32)', [
            (f'WP2 E2VID stride {s} (Oracle)', WP2_DIR, 'wp2_e2vid_40ms_s4_oracle_spmap' + (f'_stride{s}' if s > 1 else ''))
            for s in (1, 2, 4, 8, 16, 32)
        ] + [
            (f'WP3 EI-Nexus stride {s} (Oracle)', WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap' + (f'_stride{s}' if s > 1 else ''))
            for s in (1, 2, 4, 8, 16, 32)
        ] + [
            ('WP2 E2VID stride 4 (NetVLAD)', WP2_DIR, 'wp2_e2vid_40ms_s4_netvlad_spmap_stride4'),
            ('WP3 EI-Nexus stride 4 (NetVLAD)', WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap_stride4_netvlad'),
            ('WP3 EI-Nexus stride 4 (EI-Nexus Ret.)', WP3_DIR, 'E1_events_40ms_MVSEC_SP_LG_spmap_stride4_einexus'),
        ]),
        md_table('4. Cross-Illumination (00_peanuts_dark → 01_peanuts_light map)', [
            ('Dark RGB (Oracle)', WP2_DIR, 'Dataset_Dark_wp2_rgb_oracle_spmap'),
            ('Dark RGB (NetVLAD)', WP2_DIR, 'Dataset_Dark_wp2_rgb_netvlad_spmap'),
            ('WP2: Dark E2VID 40 ms (Oracle)', WP2_DIR, 'Dataset_Dark_wp2_e2vid_40ms_s4_oracle_spmap'),
            ('WP2: Dark E2VID 40 ms (NetVLAD)', WP2_DIR, 'Dataset_Dark_wp2_e2vid_40ms_s4_netvlad_spmap'),
            ('WP3: Dark EI-Nexus 40 ms (Oracle)', WP3_DIR, 'Dataset_Dark_E1_events_40ms_MVSEC_SP_LG_spmap'),
            ('WP3: Dark EI-Nexus 40 ms (NetVLAD)', WP3_DIR, 'Dataset_Dark_E1_events_40ms_MVSEC_SP_LG_spmap_netvlad'),
            ('WP3: Dark EI-Nexus 40 ms (EI-Nexus Ret.)', WP3_DIR, 'Dataset_Dark_E1_events_40ms_MVSEC_SP_LG_spmap_einexus'),
        ]),
    ]
    text = '\n\n'.join(sections) + '\n'
    (OUT_DIR / 'comparison.md').write_text(text)
    plot_overview()
    plot_windows()
    plot_viewpoint_gap()
    plot_speed_breakdown()
    print(text)


if __name__ == '__main__':
    main()
