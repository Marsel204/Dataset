# Dataset Expansion & `v3.1` / `v3.2` Evaluation Report

## 1. Curated Dataset Expansion (`11,130` Total Curated Images, Zero Leakage)

Built via `scripts/collect_indonesia_cctv.py`, `scripts/collect_wikimedia_videos.py`, `scripts/collect_bmd45.py`, `scripts/collect_us_dot_cctv.py`, and verified with `scripts/build_v3_manifest.py` (`metadata/v3_collection_report.json`):

- **Curated total:** **`11,130` images** (`3,789` v2 curated + **`7,341` v3/v3.2 collected frames**; `16,237` total files in `images/`).
- **Latest v3.2 increment (`+640` clean frames over v3's `6,701`):**
  - `+606` live daytime/night Indonesian CCTV frames collected during afternoon peak traffic (`id_jasamarga_tol`: `364`, `id_salatiga_atcs`: `109`, `id_bandung_atcs`: `97`, newly added `id_yogyakarta_atcs`: `29`, `id_surakarta_atcs`: `7`; `580` day/lit, `26` night/dark).
  - `+34` traffic/bus Wikimedia video frames (after pruning `76` off-domain clips).
- **Source breakdown across all `7,341` collected frames:**
  - `bmd45_cctv`: `4,746` (`33,970` mapped GT boxes: `16,559` motorcycle, `8,617` car, `5,457` truck, `3,337` bus)
  - `us_iowa_dot`: `696`
  - `id_jasamarga_tol`: `617`
  - `us_caltrans_hls`: `476`
  - `wikimedia_traffic_video`: `302`
  - `id_salatiga_atcs`: `165`
  - `id_surakarta_atcs`: `160`
  - `id_bandung_atcs`: `150`
  - `id_yogyakarta_atcs`: `29`
- **Hygiene & Leakage Gates (`metadata/v3_collection_report.json`):**
  - `0` corrupt/missing files, `0` v2 MD5 collisions, `0` self MD5 duplicates, `0` BMD-45 dimension mismatches, **`0` overlap with `val_filenames.txt` / `val_atsc_filenames.txt`** (including `pasteur`, `jackson_junction`, and Semarang `val_atsc` camera tokens).

---

## 2. Label Audit, Cleaning & `v3.2` Dataset Construction

Saved in `metadata/v3_2_base_stats.json` and `metadata/v3_2_label_stats.json`:

1. **BMD-45 Missing-Object Backfill (`4,746` images):**
   - Auditing `BMD-45` GT against 3-teacher agreement (`Final.pt`, `yolo11m_800_v2`, `LocateAnything-3B`) uncovered `2,224` real vehicles where all 3 teachers agreed (`Consensus_3of3`) that were absent from `BMD-45` annotations (`1,801` car, `227` motorcycle, `165` truck, `31` bus).
   - Backfilled these `2,224` boxes (`max_IoU < 0.30` with GT) while preserving all `33,970` human `BMD-45` GT boxes.
2. **US DOT Cleanup & Tie Recovery (`1,036` positive + `59` clean empty):**
   - Recovered `98` class-agnostic 2+ teacher tie detections and removed `71` cross-class overlapping duplicates (`IoU >= 0.50`) and `5` split-truck fragments (`IoA >= 0.80`, `area < 0.65 * outer`).
3. **3-Teacher Re-Labeling of Indonesian CCTV (`1,121`) + Wikimedia (`302`):**
   - Replaced noisy `LocateAnything-3B` + `v2` pseudo-labels on all `1,423` Indonesian CCTV & Wikimedia frames with `yolo11m_800_v3_1` + `yolo11m_800_v3_2of3` + COCO `yolo11x.pt` (`imgsz=800, conf=0.20, iou=0.50, agnostic_nms=True`).
   - Recovered `36` boundary tie detections and removed `6` cross-class/split fragments, yielding `1,207` positive + `133` clean empty frames (`175` bus, `564` truck, `1,210` motorcycle, `6,121` car = `8,070` boxes vs `22` bus / `135` truck in `v3` `id_cctv`).
4. **Bus/Truck-Focused Oversampling (`train.txt`):**
   - `10,599` unique training images expanded via zero-copy hardlinks to `13,879` effective samples/epoch (`4×` Indonesian `bus` frames, `3×` Indonesian `truck` boundary frames, `3×` Wikimedia `bus`, `2×` other Indonesian CCTV).

---

## 3. Inference-Only Benchmark (NMS & Per-Class Confidence Sweep)

Full results in `metadata/baseline_gpu_sweep.json` (`.pt`) and `metadata/inference_sweep_results.json` (`.onnx`).

### `.pt` Sweep on `val_atsc` (`95` unseen Indonesian ATSC images)
| Model | Setting | mAP50 | Moto P/R | Car P/R | Bus P/R (F1 / AP50) | Truck P/R (F1 / AP50) |
|---|---|---:|---|---|---|---|
| `yolo11s_800_v3_2of3` | `aware, iou=0.70, c=0.25` (AP) | 0.7264 | — (AP 0.724) | — (AP 0.860) | 0.653/0.562 (AP 0.640) | 0.565/0.745 (AP 0.681) |
| `yolo11s_800_v3_2of3` | `aware, iou=0.50, c=0.25` | **0.7337** | 0.736/0.648 | 0.851/0.790 | 0.800/0.500 (0.615 / 0.641) | 0.586/0.735 (0.652 / 0.687) |
| `yolo11s_800_v3_2of3` | `agnostic, iou=0.50, c=0.25` | 0.6910 | 0.740/0.647 | 0.857/0.786 | 0.778/0.438 (0.560 / 0.502) | 0.610/0.735 (0.667 / 0.671) |
| `yolo11s_800_v3_2of3` | `aware, iou=0.50, bus=0.15, trk=0.40` | 0.7337 | 0.736/0.648 | 0.851/0.790 | 0.667/**0.625** (**0.645** / 0.641) | **0.687**/0.667 (**0.677** / 0.687) |
| `yolo11m_800_v3_2of3` | `aware, iou=0.50, c=0.25` | **0.7462** | 0.755/0.683 | 0.883/0.790 | 0.500/0.500 (0.500 / 0.638) | 0.598/0.627 (0.612 / 0.718) |
| `yolo11s_800_v3_1` | `aware, iou=0.50, c=0.25` | **0.7222** | 0.718/0.657 | 0.840/0.792 | 0.450/0.562 (0.500 / 0.650) | 0.591/0.667 (0.627 / 0.675) |
| `yolo11m_800_v3_1` | `aware, iou=0.50, c=0.25` | **0.7592** | 0.724/0.693 | 0.867/0.806 | 0.650/0.812 (**0.722** / **0.722**) | 0.733/0.618 (**0.670** / **0.721**) |
| `yolo11m_800_v3_1` | `aware, iou=0.50, bus=0.15, trk=0.40` | 0.7592 | 0.724/0.693 | 0.867/0.806 | 0.609/**0.875** (0.718 / 0.722) | **0.747**/0.578 (0.652 / 0.721) |

- Class-aware `iou=0.50` improves `mAP50` over default `iou=0.70` across every model.
- `agnostic_nms=True` (`iou=0.45..0.55`) boosts `truck` precision on `val_full` (`0.664 → 0.760` on `s_v3_2of3`), but drops `val_atsc` `bus` AP50 when a higher-confidence `truck`/`car` box suppresses an overlapping `bus`.

---

## 4. `v3.1` & `v3.2` Training Comparison (`.pt` & `.onnx`, Ultralytics `val`)

`yolo11s_800_v3_2` was trained on NVIDIA L4 (`40` epochs, warm-start from `yolo11s_800_v3_2of3`, `mosaic=0.5`, `erasing=0.05`, `cls=0.85`, `AdamW`, `lr0=0.0005`; `metadata/colab_v3_2_results.json`).

### `val_full` (`371` images, `5,165` instances)
| Model | Format | mAP50 | mAP50-95 | P | R | Moto AP50 | Car AP50 | Bus AP50 (P/R/F1) | Truck AP50 (P/R/F1) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `yolo11m_800_v3_2of3` | `.pt` | **0.8349** | **0.6657** | 0.8196 | 0.7472 | **0.8136** | **0.9083** | **0.8421** | **0.7758** |
| `yolo11m_800_v3_1` | `.pt` | 0.8285 | 0.6623 | 0.8133 | **0.7731** | 0.8023 | 0.8995 | 0.8405 | 0.7717 |
| `yolo11s_800_v3_2of3` | `.pt` | 0.8207 | 0.6504 | 0.8174 | 0.7465 | 0.8011 | 0.8984 | 0.8233 (0.836/0.771/0.802) | 0.7600 (0.701/0.734/0.717) |
| `yolo11s_800_v3_1` | `.pt` | 0.8160 | 0.6459 | 0.8059 | 0.7564 | 0.7917 | 0.8932 | 0.8217 (0.832/0.773/0.801) | 0.7574 (0.696/0.717/0.706) |
| **`yolo11s_800_v3_2`** | `.pt` | 0.8182 | 0.6466 | **0.8208** | **0.7634** | 0.7935 | 0.8912 | **0.8344** (0.826/**0.816**/**0.821**) | 0.7535 (**0.738**/0.708/**0.723**) |
| **`yolo11s_800_v3_2`** | `.onnx` | 0.8141 | 0.6363 | 0.8098 | 0.7654 | 0.7932 | 0.8920 | 0.8199 (0.829/0.803/0.816) | 0.7513 (0.712/0.711/0.712) |

### `val_atsc` (`95` unseen Indonesian ATSC images, `2,318` instances)
| Model | Format | mAP50 | mAP50-95 | P | R | Moto AP50 | Car AP50 | Bus AP50 (P/R/F1) | Truck AP50 (P/R/F1) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `yolo11m_800_v3_2of3` | `.pt` | 0.7409 | **0.5889** | 0.6764 | 0.7097 | **0.7368** | **0.8773** | 0.6364 | 0.7129 |
| `yolo11m_800_v3_1` | `.pt` | **0.7557** | 0.5875 | 0.7364 | **0.7260** | 0.7225 | 0.8620 | **0.7212** | **0.7169** |
| `yolo11s_800_v3_2of3` | `.pt` | 0.7264 | 0.5613 | 0.6699 | 0.7007 | 0.7237 | 0.8604 | 0.6402 (0.653/0.562/0.604) | 0.6812 (0.565/0.745/0.643) |
| `yolo11s_800_v3_1` | `.pt` | 0.7144 | 0.5447 | **0.7462** | 0.6322 | 0.6975 | 0.8497 | 0.6456 (0.581/0.625/0.602) | 0.6649 (0.704/0.607/0.652) |
| **`yolo11s_800_v3_2`** | `.pt` | 0.7103 | 0.5447 | 0.7252 | 0.6729 | 0.6996 | 0.8539 | 0.6451 (**0.665**/0.620/**0.642**) | 0.6426 (0.613/0.667/0.639) |
| **`yolo11s_800_v3_2`** | `.onnx` | 0.7077 | 0.5428 | 0.6920 | 0.7004 | 0.7016 | 0.8534 | 0.6395 (0.665/0.621/0.642) | 0.6361 (0.582/0.706/0.638) |

- In `yolo11s_800_v3_2`, `val_full` achieved the highest overall P/R (`0.8208/0.7634`), `bus` AP50/F1 (`0.8344`/`0.821`), and `truck` P/F1 (`0.7381`/`0.7228`) among `yolo11s` runs; on `val_atsc`, `bus` recall/F1 improved (`0.562 → 0.620`, F1 `0.604 → 0.642`) and `truck` precision improved (`0.565 → 0.613`) over `v3_2of3`, while `yolo11m_800_v3_1` (`0.7557` / `0.7592` at `iou=0.50`) remains the strongest overall `val_atsc` checkpoint.
