"""Minimal pretrained E2VID wrapper for WP2 (Rebecq et al., TPAMI 2019).

Run directly (`python -m src.WP2.e2vid`) to save a visual preview comparing RGB frames,
raw events, and E2VID reconstructions across slow / medium / fast queries.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from src.constants import OUTPUT_DIR, ROOT_DIR
from src.WP3.events import EventWindow, voxel_grid

E2VID_DIR = ROOT_DIR / 'third_party' / 'rpg_e2vid'
CHECKPOINT_PATH = ROOT_DIR / 'third_party' / 'checkpoints' / 'E2VID_lightweight.pth.tar'
CHECKPOINT_URL = 'https://rpg.ifi.uzh.ch/data/E2VID/models/E2VID_lightweight.pth.tar'


def _load_e2vid_model(device: str):
    if not (E2VID_DIR / 'model').is_dir():
        raise FileNotFoundError(f'{E2VID_DIR} is missing - run `git submodule update --init`.')
    if not CHECKPOINT_PATH.is_file():
        print(f'Downloading {CHECKPOINT_PATH.name} ...')
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(CHECKPOINT_PATH))

    if str(E2VID_DIR) not in sys.path:
        sys.path.insert(0, str(E2VID_DIR))
    from model.model import E2VID, E2VIDRecurrent  # noqa: E402

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    cfg = ckpt.get('model', ckpt.get('config', {}).get('model'))
    arch_cls = {'E2VIDRecurrent': E2VIDRecurrent, 'E2VID': E2VID}[ckpt['arch']]
    model = arch_cls(cfg)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval().to(device)


class E2VIDReconstructor:
    """Reconstructs a uint8 grayscale image [H, W] from an undistorted EventWindow."""

    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.model = _load_e2vid_model(device)
        self.num_bins = self.model.num_bins
        self.div = 2 ** self.model.num_encoders

    @torch.no_grad()
    def reconstruct(self, ev: EventWindow, size: tuple[int, int], steps: int = 4) -> np.ndarray:
        """Split `ev` into `steps` sequential chunks, run recurrent E2VID, and rescale to uint8 [H, W]."""
        W, H = size
        if len(ev) < 2:
            return np.zeros((H, W), dtype=np.uint8)

        # Pad spatial dimensions to a multiple of 2^num_encoders if needed (640x480 needs 0 padding).
        pad_h, pad_w = (-H) % self.div, (-W) % self.div
        edges = np.linspace(0, len(ev), max(steps, 1) + 1, dtype=int)
        states, pred = None, None

        for a, b in zip(edges[:-1], edges[1:]):
            chunk = EventWindow(ev.x[a:b], ev.y[a:b], ev.t[a:b], ev.p[a:b])
            if len(chunk) < 2:
                continue
            vox = voxel_grid(chunk, self.num_bins, size, normalize=True)[None].to(self.device)
            if pad_h or pad_w:
                vox = F.pad(vox, (0, pad_w, 0, pad_h), mode='reflect')
            pred, states = self.model(vox, states)

        if pred is None:
            return np.zeros((H, W), dtype=np.uint8)

        img = pred[0, 0, :H, :W].cpu().numpy()
        lo, hi = np.percentile(img, (1.0, 99.0))
        if hi - lo < 1e-4:
            lo, hi = 0.0, 1.0
        return np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def save_preview(window_ms: float = 40.0, steps_list: tuple[int, ...] = (1, 4)):
    """Save a visual comparison grid (RGB | Events | E2VID) for 6 queries spanning slow to fast motion."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.WP3.events import EventReader, event_color_image
    from src.WP3.geometry import FrameData, VirtualCamera

    cam, fd = VirtualCamera(), FrameData.load()
    recon = E2VIDReconstructor()

    with EventReader() as reader:
        t_q = fd.t[fd.query_idx] * 1e6
        usable = fd.query_idx[(t_q - max(window_ms, 80.0) * 1e3 >= reader.t_start) & (t_q <= reader.t_end)]
        # Pick 6 queries at the 10th, 25th, 45th, 65th, 80th, 95th speed percentiles
        order = usable[np.argsort(fd.speed_deg_s[usable])]
        picks = order[(np.array([0.10, 0.25, 0.45, 0.65, 0.80, 0.95]) * (len(order) - 1)).astype(int)]

        cols = 2 + len(steps_list)
        fig, axes = plt.subplots(len(picks), cols, figsize=(3.6 * cols, 2.7 * len(picks)))
        for row, i in enumerate(picks):
            rgb = cam.image(fd.names[i])
            ev = cam.events(reader.window_by_time(fd.t_us(i), window_ms))
            ev_img = event_color_image(ev, cam.size)
            imgs = [rgb, ev_img] + [recon.reconstruct(ev, cam.size, steps=s) for s in steps_list]
            titles = [
                f'{fd.names[i]}\nRGB ({fd.speed_deg_s[i]:.0f} deg/s)',
                f'Events ({window_ms:g} ms, {len(ev) // 1000}k)',
            ] + [f'E2VID ({s} step{"s" if s > 1 else ""})' for s in steps_list]

            for col, (ax, im, title) in enumerate(zip(axes[row], imgs, titles)):
                ax.imshow(im, cmap='gray' if im.ndim == 2 else None, vmin=0, vmax=255)
                ax.set_title(title, fontsize=9)
                ax.axis('off')

    out = OUTPUT_DIR / 'WP2' / f'e2vid_preview_{window_ms:g}ms.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f'Saved preview to {out}')


if __name__ == '__main__':
    save_preview()
