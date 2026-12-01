# Traffic / ATSC Vehicle Dataset & Trained Models

Curated 4-class Indonesian traffic & ATSC CCTV vehicle detection datasets (`motorcycle`, `car`, `bus`, `truck`) and Jetson-optimized YOLO11 models.

## Class Schema (exact order across all datasets & models)
```yaml
names:
  0: motorcycle
  1: car
  2: bus
  3: truck
```

---

## Releases (Download Assets)

### 1. Pristine Curated Dataset — `v2.0-3789-curated`
- **Total:** **3,789 images** (`3,418 train` / `371 val`, including **95 strictly unseen ATSC CCTV val cameras**; `52,509` total boxes)
- **Hygiene verified:** `0` corrupt files, `0` MD5/filename duplicates, `0` train/val camera leakage, overcrowded gridlock frames removed, giant group boxes removed, Tier-2 broken labels repaired by 2-teacher consensus (`Final.pt@800` + `yolo11s_800`), VisDrone strictly filtered to oblique CCTV-like road/night views (`498` frames across `181` clips; all 90° top-down yards/roofs dropped).
- **Train class counts:** `car`: 2,769 imgs (24,400 boxes), `motorcycle`: 2,185 imgs (17,126 boxes), `truck`: 1,428 imgs (4,025 boxes), `bus`: 1,081 imgs (1,793 boxes), `clean empty`: 126 imgs.

```bash
gh release download v2.0-3789-curated --repo Marsel204/Dataset -p "demo_ds_curated_v2-3789.zip"
```

### 2. Trained Jetson Models — `models-v1-jetson`
All models trained on `demo_ds_curated` v1 (`1,588 train` / `371 val` / `95 unseen ATSC val`) with leak-free camera-grouped splits. *(v2 models trained on `v2.0-3789-curated` via Colab L4 will be published next under `models-v2-jetson`.)*

```bash
gh release download models-v1-jetson --repo Marsel204/Dataset
```

| Model | Size | Compute | Full Val mAP50 | Full Val mAP50-95 | Unseen ATSC mAP50 | Unseen ATSC mAP50-95 | ATSC P / R | ATSC AP50 (Moto / Car / Bus / Truck) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `yolo11n_640` | 5.2 MB | 6.5 GFLOPs | 0.7139 | 0.5275 | 0.5245 | 0.3592 | 0.587 / 0.492 | 0.575 / 0.733 / 0.253 / 0.537 |
| `yolo11n_800` | 5.3 MB | 10.0 GFLOPs | 0.7329 | 0.5518 | 0.5808 | 0.4096 | 0.582 / 0.568 | 0.646 / 0.778 / 0.317 / 0.582 |
| `yolo11s_640` | 18.3 MB | 21.5 GFLOPs | 0.7493 | 0.5633 | 0.5884 | 0.4199 | 0.648 / 0.571 | 0.653 / 0.796 / 0.360 / 0.545 |
| **`yolo11s_800`** | **18.3 MB** | **~33 GFLOPs** | **0.7618** | **0.5868** | 0.6438 | **0.4826** | **0.691** / 0.572 | **0.685 / 0.820** / 0.436 / **0.635** |
| `yolo11m_640` | 38.7 MB | 67.8 GFLOPs | 0.7610 | 0.5817 | **0.6550** | **0.4830** | 0.641 / 0.635 | 0.678 / 0.809 / **0.528** / 0.605 |
| *`Final.pt @ 640` (ref)* | 38.6 MB | 67.8 GFLOPs | *(leaked)* | *(leaked)* | 0.6879 | 0.5289 | 0.618 / **0.748** | 0.682 / 0.823 / 0.535 / 0.712 |
| *`Final.pt @ 800` (ref)* | 38.6 MB | ~106 GFLOPs | *(leaked)* | *(leaked)* | **0.7370** | **0.5852** | 0.674 / 0.736 | **0.766 / 0.881 / 0.568 / 0.734** |

---

## v3 & v3.2 Dataset Expansion — `11,130` Curated Images (`+7,341` Collected CCTV & Video Frames)
Collected without Google/Bing image scraping via `scripts/` with automated blur/fog/dark-frame filtering, perceptual `dHash` + MD5 deduplication, and strict `val_atsc` / `val_filenames` camera exclusion (`metadata/v3_collection_report.json`):
- **Curated total:** **11,130 images** (`3,789` v2 curated + `7,341` v3/v3.2 collected frames; `16,237` total files in `images/`)
- **Source breakdown (`+7,341`):**
  - `bmd45_cctv` (`iisc-aim/BMD-45`, CC-BY-4.0 Safe City elevated CCTV): **4,746** images with mapped 4-class COCO labels in `metadata/v3_bmd45_annotations.json` (`33,970` boxes: `16,559` motorcycle, `8,617` car, `5,457` truck, `3,337` bus; zero three-wheelers)
  - `us_iowa_dot` (Iowa DOT live HD highway/interchange CCTV): **696**
  - `id_jasamarga_tol` (Jasa Marga / Bina Marga live Indonesian toll `.m3u8` streams): **617**
  - `us_caltrans_hls` (Caltrans D10/D11/D12 live `.m3u8` highway streams): **476**
  - `wikimedia_traffic_video` (Wikimedia Commons open-license traffic/intersection/bus videos): **302**
  - `id_salatiga_atcs` (Dishub Salatiga live `.m3u8` intersection CCTV): **165**
  - `id_surakarta_atcs` (Dishub Surakarta live `.flv` intersection CCTV): **160**
  - `id_bandung_atcs` (Dishub Bandung live `.m3u8` intersection CCTV): **150**
  - `id_yogyakarta_atcs` (Dishub Yogyakarta live `.m3u8` intersection CCTV): **29**
- **Hygiene verified (`scripts/build_v3_manifest.py`):** `0` corrupt/missing files, `0` v2 MD5 collisions, `0` self-duplicates, `0` `val_atsc` camera leakage.
- **Label Cleaning, Inference Sweep & `v3.1`/`v3.2` Benchmark Report:** See [metadata/v3_2_report.md](metadata/v3_2_report.md).

---

## Guide for Collecting New Datasets (Priority Gaps & Deduplication)
When collecting additional datasets in a new thread:
1. **Deduplicate against `metadata/md5_manifest.txt` and `metadata/val_atsc_filenames.txt`** so zero new frames duplicate existing train images or leak into the 95 unseen ATSC CCTV validation cameras.
2. **Highest-ROI new data to collect:**
   - **Real CCTV buses** (TransJakarta, Trans Semarang, intercity buses on elevated/intersection CCTV — `val_atsc` bus AP50 is our largest remaining gap because ATSC CCTV train only had ~55 bus boxes!)
   - **Elevated CCTV trucks / pickups / box trucks** (day & night, avoiding `bus` vs `truck` confusion)
   - **Rainy / night / glare Indonesian intersection CCTV** (matching real ATSC deployment cameras)
   - **Avoid:** wall-to-wall bumper-to-bumper gridlock, 90° straight-down drone roof shots, and single-class-only partial labels.
