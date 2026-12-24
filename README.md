# BGU-CampusGeolocator

Shared Google Drive: https://drive.google.com/drive/folders/1RGHMAJ0tMyG3aWFiSVN_bBv21UVsn5Uu

## Overview

Given a single chest/head-height RGB smartphone photo taken inside the predefined BGU
campus area, predict the camera's exact GPS coordinates (`[latitude, longitude]` in
decimal degrees). Predictions are evaluated by great-circle (**haversine**) error in
**meters** (~5 m is the smartphone GPS hardware noise floor).

### Course Submission Contracts (`Final Instructions.pdf`)

1. **Official Dataset Format (on shared Drive & local `dataset/`):**
   ```
   dataset/
     images/          # .jpg / .png with EXIF orientation baked in
     gt.csv           # 3 columns: image_name,Latitude,Longitude
   ```
2. **Evaluation API (`geolocator/predict.py`):**
   ```python
   def predict_gps(image: np.ndarray) -> np.ndarray:
       # Input:  RGB uint8 np.ndarray of shape (H, W, 3), range [0, 255]
       # Output: np.float32 np.ndarray of shape (2,) -> [latitude, longitude]
   ```
   Use `validate_prediction()` and `evaluate_predict_gps_fn()` in `geolocator/evaluate.py`
   to verify strict compliance before submission.


## Environment Setup

Before running the project, make sure Python is installed on your system.

### 1. Create a virtual environment

From the project's root directory, run:

```bash
python -m venv venv
```

### 2. Activate the virtual environment

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

Install all required packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

> For GPU training, install the CUDA build of PyTorch first using the command from
> https://pytorch.org/get-started/locally/, then run `pip install -r requirements.txt`.

### 4. Set environment variables

Copy `.env.example` to `.env` (git-ignored; `DATASET_DRIVE_URL` is pre-filled) and paste
your `GOOGLE_API_KEY`. Real environment variables take precedence over `.env`.

| Variable | Required | Content |
|---|---|---|
| `DATASET_DRIVE_URL` | yes | Link to the shared Google Drive folder (*Anyone with the link - Viewer*). |
| `GOOGLE_API_KEY` | yes | Personal Google API key with **Google Drive API** enabled (never commit it). |
| `DATASET_DIR` | no | Local path for official `images/` + `gt.csv`. Default: `./dataset`. |
| `RAW_DATASET_DIR` | no | Local path for raw Drive folders before preparation. Default: `./raw_dataset`. |

**Getting a `GOOGLE_API_KEY` (once, free):**
1. Open https://console.cloud.google.com/ and create or select a project.
2. Go to *APIs & Services → Library* and enable **Google Drive API**.
3. Go to *APIs & Services → Credentials → Create credentials → API key*.
4. *(Recommended)* Restrict the key to the Google Drive API.

### 5. Deactivate the virtual environment

When you are done working on the project, run:

```bash
deactivate
```


## Project Structure & Team Branching Rules

- **`main` is shared infrastructure only** (data sync/preparation, `splits.csv`, training
  runner, and meter-level evaluation). Do not commit modeling experiments directly to `main`.
- **All modeling & strategy experiments belong on personal branches**
  (`git switch -c <your-branch>`), implemented as pluggable `Strategy` classes so everyone
  evaluates on identical splits and metrics without merge conflicts.

```
geolocator/
  config.py               # paths + .env loader
  evaluate.py             # haversine metrics (mean/median/p90/acc_*) + API validator
  predict.py              # required course entry point: predict_gps(image) -> np.ndarray
  train.py                # strategy-agnostic training & evaluation runner
  data/
    update_data.py        # incremental Google Drive sync (MD5 manifest)
    prepare_dataset.py    # raw train/test folders -> dataset/images/ + gt.csv + gt_extended.csv + splits.csv
    visualize.py          # coverage scatter plots + interactive street maps
    dataset.py            # neutral CampusDataset: (transformed_image, float64 [lat, lon], index)
  strategies/
    __init__.py           # Strategy base class + @register_strategy registry
    template.py           # empty skeleton template to copy on your branch
configs/
  example.json            # experiment config template
splits.csv                # committed train/val/test split shared across all branches
dataset/                  # local official course dataset (git-ignored)
  images/                 # .jpg / .png images
  gt.csv                  # official 3 columns: image_name,Latitude,Longitude
  gt_extended.csv         # + phone_type,hour,GPSImgDirection,GPSProcessingMethod,FNumber
raw_dataset/              # local mirror of raw Drive folders before preparation (git-ignored)
runs/                     # per-run checkpoints, config, and metrics (git-ignored)
```

All commands below are run from the project root with `venv` activated.


## Data Workflow

```bash
python -m geolocator.data.update_data             # sync new / changed files from Drive
python -m geolocator.data.update_data --dry-run   # preview what would be downloaded
python -m geolocator.data.prepare_dataset         # build dataset/images/ + gt.csv + gt_extended.csv + splits.csv
python -m geolocator.data.visualize --serve       # generate plots + open interactive maps
```

How the two stages work:
- **Drive sync (`update_data`):** Checks `md5Checksum` against `.drive_manifest.json` so
  only new or changed files are downloaded, and sanitizes Windows-invalid characters in
  Drive folder names (e.g. `:` → `_`). While the Drive still holds raw `train/` & `test/`
  subfolders, files sync into `raw_dataset/`; once Drive holds `gt.csv` + `images/`
  directly, files sync straight into `dataset/`. If Google temporarily rate-limits bulk
  downloads (`HTTP 403 "Sorry..."`), wait a few minutes and re-run — finished files are
  skipped automatically.
- **Preparation (`prepare_dataset`):** Recursively scans `train/` and `test/` subfolders
  under `raw_dataset/`, extracts GPS EXIF, bakes in EXIF image rotation, saves RGB
  `.jpg`/`.png` files into `dataset/images/`, writes `dataset/gt.csv` (official 3-column
  course spec) and `dataset/gt_extended.csv` (adds `phone_type`, `hour`,
  `GPSImgDirection`, `GPSProcessingMethod`, `FNumber` — loaded automatically when
  present), and updates
  `splits.csv` (keeping every `test/` image in `test` and every `train/` image in `train`).


## Implementing & Running a Strategy (Personal Branches)

1. Branch off `main`:
   ```bash
   git switch -c <your-branch-name>
   ```
2. Copy `geolocator/strategies/template.py` to `geolocator/strategies/<my_strategy>.py`,
   decorate your class with `@register_strategy("<my_strategy>")`, and import your module
   at the bottom of `geolocator/strategies/__init__.py`.
3. Implement the `Strategy` methods inside your class (supports direct regression, grid
   classification + offset, embedding retrieval, etc.):
   - `split_train_val(train_df)` *(optional)* — carve `(train_df, val_df)` out of `train`
     using your chosen validation scheme (random, spatial, time-of-day, etc.).
   - `fit_metadata(train_df)` *(optional)* — fit training-only statistics (campus origin,
     spatial grid cells, retrieval gallery).
   - `build_transform(train)` — return a `PIL.Image (RGB) -> Tensor` transform.
   - `configure(device)` — initialize model(s), loss, optimizer, scheduler on `device`.
   - `train_step(images, gps_targets, device)` — run one batch and return scalar metrics
     (e.g. `{"loss": ...}`). Note: `gps_targets` is `float64` `(B, 2)` `[lat, lon]` so
     subtracting a local origin preserves sub-meter precision before casting to `float32`.
   - `on_epoch_end(epoch, metrics)` *(optional)* — step schedulers or update state.
   - `predict_batch(images, device)` — return `float32` `np.ndarray` `(B, 2)` with
     absolute `[latitude, longitude]` degrees.
   - `state_dict()` / `load_state_dict(state)` — save/restore weights and fitted metadata.
4. Train and evaluate:
   ```bash
   python -m geolocator.train --strategy <my_strategy>
   python -m geolocator.train --config configs/my_exp.json
   python -m geolocator.train --strategy <my_strategy> -o lr=3e-4 -o image_size=224
   python -m geolocator.train --strategy <my_strategy> --skip-update --epochs 1 --max-batches 2
   ```

Any custom keys in your JSON config or `-o key=value` CLI flags are forwarded directly to
`Strategy.__init__(**kwargs)` without modifying `train.py`.

Each run logs `config.json`, `metrics.csv`, `best.pt` (lowest `val_mean_m`), `last.pt`,
and `test_metrics.json` under `runs/<timestamp>_<run_name>/` with standardized metrics:
`mean_m`, `median_m`, `p90_m`, `acc_5m`, `acc_10m`, and `acc_25m`.


## Current Project Status

- **Done (shared skeleton):**
  - Incremental Google Drive sync (`update_data.py`) with `.env` config and Windows path sanitization.
  - Official course dataset builder (`prepare_dataset.py`), committed `splits.csv` (941 GPS-verified images: 835 `train`, 106 `test`), and interactive map visualizer (`visualize.py`).
  - Strategy-agnostic `CampusDataset`, `Strategy` registry/template, training loop (`train.py`), standardized meter metrics (`evaluate.py`), and `predict_gps` API stub (`predict.py`).
- **Open items for the team:**
  - Upload the clean `dataset/` (`images/` + `gt.csv`) folder to the shared Drive (and optionally remove or archive the older unorganized folders) so the Drive matches the final course dataset specification.
  - Develop and compare geolocation strategies + ablations on personal branches.
  - Before final submission (Jan 12): wire the selected best strategy and checkpoint into `predict_gps()` in `geolocator/predict.py` and document the inference demo command here.
