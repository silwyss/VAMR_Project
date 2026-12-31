# VAMR_Project

## Setup

Requires **Python 3.12+** (the code uses 3.12 f-string syntax).

```sh
python3.12 -m venv .venv
# activate: .venv\Scripts\Activate.ps1 (Windows)  |  source .venv/bin/activate (Linux/macOS)
python -m pip install --upgrade pip
pip install --no-deps -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

- `--no-deps` is needed: `requirements.txt` is a full freeze, and without it pip reports a false conflict between `hloc` and the pinned `lightglue` git commit.
- `torch` is pinned to a CUDA 13.0 build. Without a compatible NVIDIA GPU, install a matching `torch`/`torchvision` from [pytorch.org](https://pytorch.org/get-started/locally/) instead.

## Dataset

Download the EDS sequence `01_peanuts_light` as the **archive (tgz)** and extract it into `Dataset/`, then copy the image timestamps to where the loader expects them:

```sh
cp Dataset/images/timestamps.txt Dataset/times.txt
```

Expected layout: `Dataset/images/`, `Dataset/events.h5`, `Dataset/times.txt`, `Dataset/stamped_groundtruth.txt`.

## Running

Run files with F5 in VS Code (sets `PYTHONPATH` to the repo root so `src.*` imports work), or from the repo root with `python -m <module>`.

### WP1 — Reference Map (`outputs/SfM/`)

```sh
python -m src.main
```

Builds the COLMAP map into `outputs/SfM/` (`known_poses/` = map triangulated from GT poses, plus `map_frames.txt` / `query_frames.txt`).
*(On Ubuntu Linux, if `pycolmap` reports a Curl SSL error when downloading the vocabulary tree on the first run, prefix the command with `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`.)*

### WP2 — Event-to-Image Relocalization Baseline (E2VID + hloc)

Initialize the external submodules (`third_party/rpg_e2vid` and `third_party/EI-Nexus`) and install the two extra packages needed for `sp_map` / WP3 comparison:

```sh
git submodule update --init
pip install --no-deps -r requirements-wp3.txt
```

*(Pretrained weights for E2VID, SuperPoint, LightGlue, NetVLAD, and EI-Nexus download automatically on first run.)*

1. **Build the SuperPoint map** on the WP1 keyframes and GT poses (used by both WP2 and WP3 for 1-to-1 2D-3D lifting):
   ```sh
   python -m src.WP3.sp_map
   ```
2. **RGB upper-bound sanity check** (held-out RGB frames):
   ```sh
   python -m src.WP2.run_localization --mode rgb --retrieval oracle
   python -m src.WP2.run_localization --mode rgb --retrieval netvlad
   ```
3. **E2VID visual preview** (`outputs/WP2/e2vid_preview_40ms.png`):
   ```sh
   python -m src.WP2.e2vid
   ```
4. **WP2 E2VID localization baseline** (outputs `results.csv` and `summary.md` in `outputs/WP2/localization/<run>/`):
   ```sh
   python -m src.WP2.run_localization --mode e2vid --window-ms 40 --e2vid-steps 4 --retrieval netvlad
   python -m src.WP2.run_localization --mode e2vid --window-ms 40 --e2vid-steps 4 --retrieval oracle
   ```
   Useful ablation flags:
   - Window duration / count / recurrence: `--window-ms 10|20|40|80|160`, `--window-events 50000|100000|200000|400000`, `--e2vid-steps 1|4`
   - Sparse map (viewpoint gap): `--map-stride 2|4|8|16|32`
   - Cross-illumination (requires EDS `00_peanuts_dark` extracted into `Dataset_Dark/`): `--query-dataset Dataset_Dark` (optionally `--flicker comb|gate`)
5. **Aggregate WP2 tables, plots, and failure panels** (`outputs/WP2/report/`):
   ```sh
   python -m src.WP2.eval_wp2
   ```

### WP2 vs. WP3 Comparison (`outputs/WP2/comparison/`)

Once matching WP3 (`src.WP3.run_localization --mode events ...`) runs are present in `outputs/WP3/localization/`, generate the unified head-to-head tables and figures:

```sh
python -m src.WP2.compare_wp2_wp3
```

### WP4: Robustness and Failure Analysis (`outputs/WP4/`)

WP4 tests localization under different event windows, representations, camera speeds and lighting.
All runs are defined in `src/WP4/runs.yaml`.

**Quick start** (rebuilds tables and figures from the committed results; no GPU or dataset needed):

```sh
python -m src.WP4.reproduce --from-csv
```

**Full reproduction** (all localization runs):

```sh
python -m src.WP4.reproduce             # add --dry-run to list the stages first
```

The full run needs the WP1 map, the SuperPoint map, and these EDS sequences, each with `times.txt` set up as in [Dataset](#dataset):

| Folder | Sequence | Used for |
|---|---|---|
| `Dataset/` | `01_peanuts_light` | map and queries |
| `Dataset_Dark/` | `00_peanuts_dark` | illumination |

To run only one group of experiments:

```sh
python -m src.WP4.run_all --tag fast_motion   # or window_length, representation, illumination
```

#### Results and commands

| Result | Command (`python -m ...`) | Output |
|---|---|---|
| Summary table of all runs | `src.WP4.summarize` | `outputs/WP4/summary.md`, `summary.csv` |
| Window length | `src.WP4.plot_windows_length` | `figures/3_*.png` |
| Representation | `src.WP4.plot_representation` | `figures/4_representation.png` |
| Fast motion | `src.WP4.plot_fast_motion` | `figures/5_*.png` |
| Illumination | `src.WP4.plot_illumination` | `figures/6_*.png` |
| Event-stream gaps (needs datasets) | `src.WP4.compute_event_gaps` | `event_gaps.csv` |
| Failure causes | `src.WP4.classify_failures` | `failure_counts.md`, `figures/7_failure_categories.png` |
| Failure examples (needs datasets) | `src.WP4.plot_failure_examples --report 0 1 3 7 12` | `failures/`, `figures/7_gallery*.png` |
| Report figures (needs datasets) | `src.WP4.plot_report_figures` | `report/figures/wp4_*.pdf` |

Paths in the last column are relative to `outputs/WP4/` unless they start with `report/`.