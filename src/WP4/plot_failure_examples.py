"""Step 7: example gallery of failure cases.

    python -m src.WP4.classify_failures       (first: picks the examples by rule)
    python -m src.WP4.plot_failure_examples
    python -m src.WP4.plot_failure_examples --report 0 1 3 7 12   (also a compact gallery of these rows for the report;
                                                                    the numbers are the prefixes in outputs/WP4/failures/)

One row per example: RGB query frame | event image | E2VID reconstruction | first retrieved map keyframe.
Examples:
  * outputs/WP4/failure_examples.csv: per condition (light / dark) and failure cause, the failed query with the
    median position error (the rule is in classify_failures, not hand-picked)
  * contrast: a dark query where E2VID (40 ms, oracle) succeeds and RGB fails (median E2VID error among them)
  * flicker: the same contrast window without and with the 100 Hz phase-gate filter
Writes outputs/WP4/failures/*.png (one file per example) and
       outputs/WP4/figures/step7_gallery.png, step7_flicker_example.png
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.WP3.events import EventReader, event_color_image, flicker_phase_gate

OUT_DIR = Path("outputs/WP4")
RUNS_DIR = OUT_DIR / "runs"
EX_DIR = OUT_DIR / "failures"
FIG_DIR = OUT_DIR / "figures"
DATASETS = {"light": Path("Dataset"), "dark": Path("Dataset_Dark")}
MAP_IMAGES = Path("Dataset") / "images"          # the map is always built from peanuts_light
NAMES = {"A": "no event data", "B": "outside map coverage", "C": "retrieval", "D": "no pose",
         "E": "confident wrong pose", "W": "weak wrong pose", "F": "near miss", "G": "other"}


# ---------- data ----------
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_rows(run):
    path = RUNS_DIR / f"{run}.csv"
    return {r["query"]: r for r in read_csv(path)} if path.exists() else {}


def error_cm(r):
    for col, scale in (("pos_err_cm", 1), ("pos_err_m", 100)):
        if col in r:
            try:
                v = float(r[col]) * scale
                return v if math.isfinite(v) else math.inf
            except ValueError:
                return math.inf
    return math.inf


def is_ok(r):
    try:
        return error_cm(r) <= 5 and float(r.get("rot_err_deg", "inf")) <= 5
    except ValueError:
        return False


def window_kwargs(method):
    if "5 ms" in method:
        return {"duration_ms": 5.0}, "5 ms"
    if "800k" in method:
        return {"num_events": 800_000}, "800k events"
    return {"duration_ms": 40.0}, "40 ms"


# ---------- images ----------
def load_image(path):
    return plt.imread(str(path)) if path.exists() else None


def sized_call(fn, ev, w, h, **kw):
    """The repo's functions take size=(w, h) or (h, w); try both and keep the one that matches the frame."""
    for size in ((w, h), (h, w)):
        try:
            img = np.asarray(fn(ev, size, **kw))
        except (IndexError, ValueError):
            continue
        if img.shape[:2] == (h, w):
            return img
    return np.asarray(fn(ev, (w, h), **kw))


class Renderer:
    def __init__(self):
        self.readers, self.e2vid = {}, None

    def reader(self, cond):
        if cond not in self.readers:
            self.readers[cond] = EventReader(DATASETS[cond] / "events.h5")
        return self.readers[cond]

    def reconstructor(self):
        if self.e2vid is None:
            from src.WP2.e2vid import E2VIDReconstructor
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
            self.e2vid = E2VIDReconstructor(device=device)
        return self.e2vid

    def panels(self, cond, query, t_s, wkw, keyframe, gate=False):
        rgb = load_image(DATASETS[cond] / "images" / query)
        h, w = (rgb.shape[:2] if rgb is not None else (480, 640))
        ev = self.reader(cond).window(int(round(t_s * 1e6)), **wkw)
        if gate:
            ev = flicker_phase_gate(ev, freq_hz=100.0, keep_fraction=0.5)
        events = sized_call(event_color_image, ev, w, h)
        recon = sized_call(self.reconstructor().reconstruct, ev, w, h, steps=4)
        kf = load_image(MAP_IMAGES / keyframe) if keyframe else None
        return rgb, events, recon, kf, len(ev)

    def close(self):
        for r in self.readers.values():
            r.close()


def show(ax, img, title):
    ax.axis("off")
    if img is None:
        ax.text(0.5, 0.5, "not available", ha="center", va="center", fontsize=8, color="#666666",
                transform=ax.transAxes)
    else:
        ax.imshow(img, cmap="gray" if np.ndim(img) == 2 else None)
    ax.set_title(title, fontsize=8)


def gallery(rendered, path, dpi=130):
    """One row per example, the row title above the row (subfigures, so long titles aren't cut off)."""
    fig = plt.figure(figsize=(13, 2.6 * len(rendered)))
    subfigs = np.atleast_1d(fig.subfigures(len(rendered), 1))
    for sub, (title, imgs) in zip(subfigs, rendered):
        axes = sub.subplots(1, 4)
        for ax, (img, t) in zip(axes, imgs):
            show(ax, img, t)
        sub.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.02, wspace=0.04)
        sub.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ---------- main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", nargs="+", type=int, default=None,
                        help="row numbers (file prefixes) for a compact report gallery")
    args = parser.parse_args()
    EX_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    examples = read_csv(OUT_DIR / "failure_examples.csv")

    # contrast example: dark, E2VID succeeds, RGB fails
    e2 = run_rows("dark300_wp2_e2vid_40ms_s4_oracle_spmap")
    rgb = run_rows("dark300_wp2_rgb_oracle_spmap")
    wins = sorted((error_cm(r), q) for q, r in e2.items() if is_ok(r) and q in rgb and not is_ok(rgb[q]))
    contrast = None
    if wins:
        q = wins[len(wins) // 2][1]
        contrast = {"run": "dark300_wp2_e2vid_40ms_s4_oracle_spmap", "condition": "dark", "method": "E2VID 40 ms",
                    "retrieval": "oracle", "query": q, "category": "contrast",
                    "title": f"contrast: E2VID {error_cm(e2[q]):.1f} cm vs RGB {error_cm(rgb[q]):.1f} cm "
                             f"({len(wins)} such dark queries)"}

    rows = [{**e, "title": f"{e['category']} {NAMES.get(e['category'], '')}: {e['method']}, {e['retrieval']}, "
                           f"{e['condition']} | {float(e['pos_err_cm']):.1f} cm / {float(e['rot_err_deg']):.1f}° | "
                           f"{float(e['num_inliers']):.0f} inliers | n={e['n_in_category']}"}
            for e in examples] + ([contrast] if contrast else [])
    if not rows:
        raise SystemExit("No examples. Run classify_failures first.")

    renderer = Renderer()
    rendered = []
    for i, ex in enumerate(rows):
        info = run_rows(ex["run"]).get(ex["query"], {})
        t_s = float(info.get("t_s", "nan"))
        if not math.isfinite(t_s):
            print(f"skip {ex['query']}: no t_s in {ex['run']}")
            continue
        keyframe = (info.get("keyframes") or "").split()[0] if info.get("keyframes") else None
        wkw, wlabel = window_kwargs(ex["method"])
        rgb_img, ev_img, recon, kf, n_ev = renderer.panels(ex["condition"], ex["query"], t_s, wkw, keyframe)
        imgs = [(rgb_img, f"{ex['condition']} RGB {ex['query']}"), (ev_img, f"events, {wlabel} ({n_ev // 1000}k)"),
                (recon, "E2VID reconstruction"), (kf, f"map keyframe {keyframe or '-'}")]
        rendered.append((f"[{i:02d}] {ex['title']}", imgs))
        fig, axes = plt.subplots(1, 4, figsize=(13, 2.9))
        for ax, (img, t) in zip(axes, imgs):
            show(ax, img, t)
        fig.suptitle(ex["title"], fontsize=9)
        fig.tight_layout()
        fig.savefig(EX_DIR / f"{i:02d}_{ex['condition']}_{ex['category']}_{Path(ex['query']).stem}.png", dpi=150)
        plt.close(fig)
        print(f"[{i + 1}/{len(rows)}] {ex['title']}")

    # combined gallery (all rows) and, if asked, a compact one for the report
    gallery(rendered, FIG_DIR / "step7_gallery.png")
    if args.report:
        chosen = [r for r in rendered if int(r[0][1:3]) in args.report]
        if chosen:
            gallery(chosen, FIG_DIR / "step7_gallery_report.png", dpi=200)

    # flicker example on the contrast query
    if contrast:
        info = run_rows(contrast["run"])[contrast["query"]]
        t_s = float(info["t_s"])
        rgb_img, ev_none, rec_none, _, n_none = renderer.panels("dark", contrast["query"], t_s, {"duration_ms": 40.0}, None)
        _, ev_gate, rec_gate, _, n_gate = renderer.panels("dark", contrast["query"], t_s, {"duration_ms": 40.0}, None,
                                                         gate=True)
        fig, axes = plt.subplots(1, 5, figsize=(16, 2.9))
        for ax, (img, t) in zip(axes, [(rgb_img, "dark RGB frame"), (ev_none, f"events, no filter ({n_none // 1000}k)"),
                                       (ev_gate, f"events, gate filter ({n_gate // 1000}k)"),
                                       (rec_none, "E2VID, no filter"), (rec_gate, "E2VID, gate filter")]):
            show(ax, img, t)
        fig.suptitle(f"100 Hz lamp flicker, dark query {contrast['query']} (40 ms window)", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "step7_flicker_example.png", dpi=150)
        plt.close(fig)

    renderer.close()
    print(f"\n{len(rendered)} examples -> {EX_DIR}/, {FIG_DIR / 'step7_gallery.png'}, step7_flicker_example.png")


if __name__ == "__main__":
    main()
