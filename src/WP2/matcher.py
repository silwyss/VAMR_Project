"""SuperPoint + LightGlue local feature extractor and matcher for WP2."""
from pathlib import Path

import h5py
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint


class SuperPointMatcher:
    """Extracts SuperPoint features for query images and matches them against map keyframes with LightGlue."""

    def __init__(self, image_size: tuple[int, int], features_h5: Path | None = None,
                 max_keypoints: int = 2048, device: str = 'cuda'):
        self.device = device
        self.size = torch.tensor(image_size, dtype=torch.float32)[None].to(device)
        self.extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
        self.matcher = LightGlue(features='superpoint').eval().to(device)
        self.keyframe_cache: dict[str, dict] = {}

        # Load precomputed map keyframe features so matched pixels align 1-to-1 with sp_map's 3D points.
        if features_h5 is not None and Path(features_h5).is_file():
            with h5py.File(features_h5, 'r') as f:
                for name in f.keys():
                    kpts = torch.from_numpy(f[name]['keypoints'][()].astype(np.float32))[None].to(device)
                    desc = torch.from_numpy(f[name]['descriptors'][()].T.astype(np.float32))[None].to(device)
                    self.keyframe_cache[name] = {'keypoints': kpts, 'descriptors': desc, 'image_size': self.size}

    @torch.no_grad()
    def extract(self, gray: np.ndarray, valid_mask: np.ndarray | None = None) -> dict:
        """Extract SuperPoint features from a [H, W] uint8 grayscale image."""
        img = torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None].to(self.device)
        feats = self.extractor({'image': img})
        kpts = feats['keypoints'][0]
        desc = feats['descriptors'][0]
        if valid_mask is not None:
            xy = kpts.round().long()
            keep = torch.from_numpy(valid_mask).to(self.device)[xy[:, 1], xy[:, 0]]
            kpts, desc = kpts[keep], desc[keep]
        return {'keypoints': kpts[None], 'descriptors': desc[None], 'image_size': self.size}

    def keyframe_features(self, name: str, gray_fn) -> dict:
        if name not in self.keyframe_cache:
            self.keyframe_cache[name] = self.extract(*gray_fn())
        return self.keyframe_cache[name]

    @torch.no_grad()
    def match(self, feats_q: dict, feats_k: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return matched (pts_q [M,2], pts_k [M,2], scores [M])."""
        if feats_q['keypoints'].shape[1] == 0 or feats_k['keypoints'].shape[1] == 0:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        out = self.matcher({'image0': feats_q, 'image1': feats_k})
        m = out['matches'][0].cpu().numpy()
        s = out['scores'][0].cpu().numpy()
        pts_q = feats_q['keypoints'][0].cpu().numpy()[m[:, 0]]
        pts_k = feats_k['keypoints'][0].cpu().numpy()[m[:, 1]]
        return pts_q, pts_k, s
