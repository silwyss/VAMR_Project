"""WP2 localization pipeline: NetVLAD/oracle retrieval + SuperPoint/LightGlue + PnP with LO-RANSAC.

Modes:
  rgb    Held-out ordinary RGB frames (upper-bound sanity check, evaluated against cam0 GT).
  e2vid  Reconstructed grayscale images from short event windows (evaluated against cam1 GT).

Outputs (WP3-compatible format): outputs/WP2/localization/<name>/results.csv, summary.md
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from src.constants import OUTPUT_DIR, ROOT_DIR, SFM_GT_MAP
from src.WP2.e2vid import E2VIDReconstructor
from src.WP2.matcher import SuperPointMatcher
from src.WP3.events import EventReader, EventWindow, flicker_phase_gate
from src.WP3.geometry import FrameData, VirtualCamera, pose_error
from src.WP3.localize import MapIndex, PnP, collect_correspondences
from src.WP3.retrieval import NetVLADRetrieval
from src.WP3.run_localization import summarise
from src.WP3.sp_map import SP_MAP_DIR


def parse_args():
    ap = argparse.ArgumentParser(description='WP2 visual relocalization (RGB upper bound & E2VID baseline).')
    ap.add_argument('--mode', choices=('rgb', 'e2vid'), default='rgb')
    ap.add_argument('--retrieval', choices=('netvlad', 'oracle'), default='netvlad')
    ap.add_argument('--map', choices=('sp', 'sift'), default='sp')
    ap.add_argument('--window-ms', type=float, default=40.0, help='Event window duration [ms] for e2vid mode')
    ap.add_argument('--window-events', type=int, default=None, help='Fixed event-count window (overrides --window-ms)')
    ap.add_argument('--e2vid-steps', type=int, default=4, help='Sequential recurrent E2VID chunks inside the window')
    ap.add_argument('--flicker', choices=('none', 'comb', 'gate'), default='none', help='100 Hz lamp flicker filter')
    ap.add_argument('--num-queries', type=int, default=100)
    ap.add_argument('--num-keyframes', type=int, default=3)
    ap.add_argument('--map-stride', type=int, default=1)
    ap.add_argument('--lift-radius', type=float, default=None, help='px; default 0.5 (sp) / 2.0 (sift)')
    ap.add_argument('--ransac-px', type=float, default=4.0)
    ap.add_argument('--min-inliers', type=int, default=12)
    ap.add_argument('--query-dataset', default=None, help='Optional alternate query sequence (e.g. Dataset_Dark)')
    ap.add_argument('--name', default=None)
    return ap.parse_args()


def gt_inlier_count(K: np.ndarray, R_gt: Rotation, p_gt: np.ndarray,
                    pts2d: np.ndarray, pts3d: np.ndarray, tol_px: float) -> int:
    """How many 2D-3D correspondences are geometrically consistent with the ground-truth pose."""
    if len(pts3d) == 0:
        return 0
    xc = R_gt.inv().apply(pts3d - p_gt)
    front = xc[:, 2] > 1e-6
    proj = (xc[front] @ K.T)[:, :2] / xc[front, 2:3]
    return int(np.sum(np.linalg.norm(proj - pts2d[front], axis=1) < tol_px))


def read_event_window(reader: EventReader, t_end_us: int, args) -> EventWindow:
    if args.flicker == 'gate':
        dur = args.window_ms if not args.window_events else 4 * args.window_ms
        ev = flicker_phase_gate(reader.window_by_time(t_end_us, dur))
        if args.window_events:
            ev = EventWindow(*(a[-args.window_events:] for a in (ev.x, ev.y, ev.t, ev.p)))
        return ev
    return reader.window(t_end_us, None if args.window_events else args.window_ms,
                         args.window_events, 100.0 if args.flicker == 'comb' else None)


def default_run_name(args) -> str:
    if args.mode == 'rgb':
        name = f'wp2_rgb_{args.retrieval}_{args.map}map'
    else:
        win = f'{args.window_events // 1000}kev' if args.window_events else f'{args.window_ms:g}ms'
        name = f'wp2_e2vid_{win}_s{args.e2vid_steps}_{args.retrieval}_{args.map}map'
        if args.flicker != 'none':
            name += f'_flicker-{args.flicker}'
    if args.map_stride != 1:
        name += f'_stride{args.map_stride}'
    if args.query_dataset:
        name = f'{Path(args.query_dataset).name}_{name}'
    return name


def main():
    args = parse_args()
    lift_radius = args.lift_radius if args.lift_radius is not None else (0.5 if args.map == 'sp' else 2.0)
    name = args.name or default_run_name(args)

    out_dir = OUTPUT_DIR / 'WP2' / 'localization' / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load camera, map keyframes, query frames, 3D map, and PnP solver
    cam = VirtualCamera()
    fd = FrameData.load()
    qd = FrameData.load_sequence(ROOT_DIR / args.query_dataset) if args.query_dataset else fd
    map_index = MapIndex(SP_MAP_DIR / 'model' if args.map == 'sp' else SFM_GT_MAP)
    to_map_px = (lambda xy: xy) if args.map == 'sp' else cam.to_cam0_pixels
    pnp = PnP(cam.K, cam.size, args.ransac_px, args.min_inliers)

    # Exact same 100 evenly spaced usable queries as WP3 (all have >= 80 ms event history)
    reader = EventReader(qd.dataset_dir / 'events.h5')
    t_q = qd.t[qd.query_idx] * 1e6
    usable = qd.query_idx[(t_q - 80e3 >= reader.t_start) & (t_q <= reader.t_end)]
    queries = usable[np.linspace(0, len(usable) - 1, args.num_queries).astype(int)]

    # 2. Load E2VID (if needed), matcher, and retriever
    reconstructor = E2VIDReconstructor() if args.mode == 'e2vid' else None
    matcher = SuperPointMatcher(cam.size, features_h5=(SP_MAP_DIR / 'features.h5' if args.map == 'sp' else None))
    candidates = fd.key_idx[::args.map_stride]
    retriever = NetVLADRetrieval(cam, fd) if args.retrieval == 'netvlad' else None

    # 3. Localize each query
    rows = []
    for qn, i in enumerate(queries):
        t0 = time.perf_counter()

        # Query image + features
        if args.mode == 'e2vid':
            ev = cam.events(read_event_window(reader, qd.t_us(i), args))
            n_events = len(ev)
            query_gray = reconstructor.reconstruct(ev, cam.size, steps=args.e2vid_steps)
            query_feats = matcher.extract(query_gray)
        else:
            n_events = 0
            query_gray = cam.image(qd.names[i], images_dir=qd.images_dir)
            query_feats = matcher.extract(query_gray, cam.image_valid)

        # Global retrieval (NetVLAD or oracle)
        if args.retrieval == 'oracle':
            kfs = fd.nearest_keyframes(i, args.num_keyframes, candidates, qd)
        else:
            kfs = retriever.topk(query_gray, candidates, args.num_keyframes)

        map_gap = fd.pose_gap(i, fd.nearest_keyframes(i, 1, candidates, qd), qd)
        ret_dp, ret_dr = fd.pose_gap(i, kfs, qd)
        best = int(np.argmin(ret_dp / 0.05 + ret_dr / 5.0))

        # Local feature matching + 2D-3D lifting across top-K keyframes
        q2d, ids, scores, n_matches = [], [], [], 0
        for k in kfs:
            kf_name = fd.names[k]
            kf_feats = matcher.keyframe_features(kf_name, lambda n=kf_name: (cam.image(n), cam.image_valid))
            pts_q, pts_k, s = matcher.match(query_feats, kf_feats)
            n_matches += len(pts_q)
            ids.append(map_index.lift(kf_name, to_map_px(pts_k), lift_radius))
            q2d.append(pts_q)
            scores.append(s)

        if q2d:
            ids_all = np.concatenate(ids)
            pts2d, pts3d = collect_correspondences(np.concatenate(q2d), ids_all, np.concatenate(scores), map_index)
        else:
            ids_all, pts2d, pts3d = np.zeros(0), np.zeros((0, 2)), np.zeros((0, 3))

        # PnP + LO-RANSAC and error against GT
        pose = pnp(pts2d, pts3d)
        R_gt, p_gt = (qd.R0[i], qd.p0[i]) if args.mode == 'rgb' else (qd.R1[i], qd.p1[i])
        pe, re_ = pose_error(pose.R_cw, pose.t_cw, R_gt, p_gt) if pose.success else (np.inf, np.inf)
        gt_inl = gt_inlier_count(cam.K, R_gt, p_gt, pts2d, pts3d, args.ransac_px)

        if pose.R_cw is not None:
            C = -pose.R_cw.T @ pose.t_cw
            q = Rotation.from_matrix(pose.R_cw.T).as_quat()
        else:
            C, q = np.full(3, np.nan), np.full(4, np.nan)

        rows.append(dict(
            query=qd.names[i], t_s=float(qd.t[i]), speed_deg_s=float(qd.speed_deg_s[i]),
            num_events=n_events, keyframes=' '.join(fd.names[kfs]),
            map_gap_cm=float(map_gap[0][0] * 100), map_gap_deg=float(map_gap[1][0]),
            ret_gap_cm=float(ret_dp[best] * 100), ret_gap_deg=float(ret_dr[best]),
            num_matches=n_matches,
            lift_coverage=float((ids_all >= 0).mean()) if len(ids_all) else 0.0,
            num_2d3d=len(pts2d), num_inliers=pose.num_inliers, gt_inliers=gt_inl,
            success=pose.success, pos_err_m=pe, rot_err_deg=re_,
            est_x=C[0], est_y=C[1], est_z=C[2], est_qx=q[0], est_qy=q[1], est_qz=q[2], est_qw=q[3],
            time_s=time.perf_counter() - t0,
        ))
        r = rows[-1]
        print(f'{qn + 1:3d}/{len(queries)} {r["query"]} ({r["speed_deg_s"]:4.0f} deg/s): '
              f'{r["num_matches"]:4d} matches, {r["num_2d3d"]:3d} 2D-3D, {r["num_inliers"]:3d} inl, '
              f'err {pe * 100:5.2f} cm / {re_:5.2f} deg', flush=True)

    reader.close()

    # 4. Save CSV + Markdown summary
    with open(out_dir / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = f'{name}: {vars(args)}\n\n{summarise(rows)}\n'
    (out_dir / 'summary.md').write_text(summary)
    print('\n' + summary)


if __name__ == '__main__':
    main()
