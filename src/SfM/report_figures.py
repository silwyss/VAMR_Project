"""Column-width figures of the reference map for the report (report/figures). Requires build_map() to have run."""
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pycolmap

from src.constants import IMAGES_DIR, ROOT_DIR, SFM_GT_MAP, SFM_MAP
from src.SfM.build_map import incremental_model_dirs
from src.SfM.eval_map import load_frame_groundtruth, load_keyframe_keypoints

REPORT_FIGURES_DIR = ROOT_DIR / 'report' / 'figures'
COLUMN_WIDTH_IN = 3.3
BLUE, ORANGE, GREY, INK, GRID = '#257de0', '#e06c25', '#9c9c9c', '#191919', '#e7e7e7'
STYLE = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
         'font.size': 7.5, 'axes.linewidth': 0.5, 'axes.edgecolor': GREY, 'axes.spines.top': False,
         'axes.spines.right': False, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'grid.color': GRID,
         'grid.linewidth': 0.5, 'axes.axisbelow': True, 'pdf.fonttype': 42}


def _save(fig, name):
    fig.savefig(REPORT_FIGURES_DIR / name, dpi=400, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def plot_timeline(gt, keypoints: dict, aligned: set, registered: set):
    """Angular speed, SIFT keypoints and registration of every keyframe over time."""
    t0 = gt.t[0]
    names = sorted(keypoints, key=gt.name_to_idx.get)
    t = gt.t[gt.idx(names)] - t0
    groups = [('aligned model', BLUE, np.array([n in aligned for n in names])),
              ('rejected model', GREY, np.array([n in registered and n not in aligned for n in names])),
              ('no model', ORANGE, np.array([n not in registered for n in names]))]

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(COLUMN_WIDTH_IN, 2.7), height_ratios=(1, 1, 0.75))
    axes[0].plot(gt.t - t0, gt.ang_speed, color=INK, lw=0.6)
    axes[0].set(ylabel='speed [°/s]', ylim=(0, None))
    for row, (label, color, mask) in enumerate(groups):
        axes[1].scatter(t[mask], np.array([keypoints[n] for n in names])[mask], s=2.5, color=color, linewidths=0)
        axes[2].scatter(t[mask], np.full(mask.sum(), row), marker='|', s=22, lw=0.7, color=color)
    axes[1].set(ylabel='keypoints', ylim=(0, None))
    axes[2].set_yticks(range(3), [f'{label} ({mask.sum()})' for label, _, mask in groups])
    axes[2].set(xlabel='time [s]', ylim=(2.6, -0.6), xlim=(0, gt.t[-1] - t0))
    for ax in axes:
        ax.grid(True)
    fig.align_ylabels(axes[:2])
    fig.tight_layout(h_pad=0.4)
    _save(fig, 'map_timeline.pdf')


def plot_top_view(gt, aligned_rec):
    """Known-pose map, ground-truth trajectory and cameras of the aligned COLMAP model from above."""
    pts = np.array([p.xyz for p in pycolmap.Reconstruction(SFM_GT_MAP).points3D.values()])
    cams = np.stack([im.projection_center() for im in aligned_rec.images.values()])
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.9))
    ax.scatter(*pts[:, :2].T, s=0.4, color=GREY, alpha=0.35, linewidths=0, rasterized=True)
    ax.plot(*gt.p_wc[:, :2].T, color=INK, lw=0.8, label='ground truth', zorder=3)
    ax.scatter(*cams[:, :2].T, s=4, color=BLUE, linewidths=0, label='COLMAP cameras', zorder=4)
    ax.scatter([], [], s=8, color=GREY, label='map points')
    ax.set(xlabel='x [m]', ylabel='y [m]', xlim=(-2, 5.2), ylim=(-1.3, 5.2), aspect='equal')
    ax.grid(True)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.53, 0.98), ncols=3, frameon=False,
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout()
    _save(fig, 'map_top_view.pdf')


def main():
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    gt, keypoints = load_frame_groundtruth(), load_keyframe_keypoints()
    aligned_rec = max((pycolmap.Reconstruction(d) for d in SFM_MAP.iterdir()), key=lambda r: r.num_reg_images())
    aligned = {im.name for im in aligned_rec.images.values()}
    registered = {im.name for d in incremental_model_dirs() for im in pycolmap.Reconstruction(d).images.values()}
    with plt.rc_context(STYLE):
        plot_timeline(gt, keypoints, aligned, registered)
        plot_top_view(gt, aligned_rec)
    for label, name in (('sharp', max(keypoints, key=keypoints.get)), ('blurred', min(keypoints, key=keypoints.get))):
        cv2.imwrite(str(REPORT_FIGURES_DIR / f'frame_{label}.jpg'), cv2.imread(str(IMAGES_DIR / name)),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f'{label}: {name}, {keypoints[name]} keypoints, {gt.ang_speed[gt.name_to_idx[name]]:.0f} deg/s')


if __name__ == '__main__':
    main()
