"""Benchmark inference-only NMS & per-class confidence fixes on ONNX YOLO11 detectors."""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ("motorcycle", "car", "bus", "truck")


def letterbox_800(bgr: np.ndarray, size: int = 800) -> tuple[np.ndarray, float, float, float]:
    """Resize and pad BGR image to (size, size) matching Ultralytics letterbox."""
    h, w = bgr.shape[:2]
    r = min(size / float(h), size / float(w))
    new_w = int(round(w * r))
    new_h = int(round(h * r))
    dw = (size - new_w) * 0.5
    dh = (size - new_h) * 0.5
    if (w, h) != (new_w, new_h):
        interp = cv2.INTER_LINEAR if r > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)
    else:
        resized = bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if padded.shape[:2] != (size, size):
        padded = cv2.resize(padded, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, ...]), r, float(left), float(top)


def load_val_dataset(
    v2_zip: Path, val_atsc_list: Path
) -> tuple[list[dict[str, Any]], set[str]]:
    """Load all 371 val metadata, compressed JPEG bytes, and GT boxes in pixel coords."""
    atsc_set = {
        ln.strip()
        for ln in val_atsc_list.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(v2_zip) as zf:
        img_infos = sorted(
            [
                inf
                for inf in zf.infolist()
                if inf.filename.startswith("demo_ds_curated_v2/dataset/images/val/")
                and not inf.is_dir()
            ],
            key=lambda x: Path(x.filename).name,
        )
        for inf in img_infos:
            fn = Path(inf.filename).name
            stem = Path(fn).stem
            jpg_bytes = zf.read(inf.filename)
            buf = np.frombuffer(jpg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            del bgr
            lbl_path = f"demo_ds_curated_v2/dataset/labels/val/{stem}.txt"
            gt_boxes: list[tuple[int, float, float, float, float]] = []
            try:
                raw_lbl = zf.read(lbl_path).decode("utf-8")
                for ln in raw_lbl.splitlines():
                    parts = ln.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    gt_boxes.append(
                        (
                            cid,
                            (xc - bw * 0.5) * w,
                            (yc - bh * 0.5) * h,
                            (xc + bw * 0.5) * w,
                            (yc + bh * 0.5) * h,
                        )
                    )
            except KeyError:
                pass
            records.append(
                {
                    "file_name": fn,
                    "is_atsc": fn in atsc_set,
                    "w": w,
                    "h": h,
                    "jpg_bytes": jpg_bytes,
                    "gt": np.array(gt_boxes, dtype=np.float32)
                    if gt_boxes
                    else np.zeros((0, 5), dtype=np.float32),
                }
            )
    return records, atsc_set


def extract_raw_candidates(
    onnx_path: Path, records: list[dict[str, Any]], conf_floor: float = 0.001, threads: int = 2
) -> list[np.ndarray]:
    """Run ONNX once per image and return pre-NMS [N, 6] (x1,y1,x2,y2,conf,cls) above conf_floor."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    raw_per_img: list[np.ndarray] = []
    t0 = time.time()
    for i, rec in enumerate(records):
        buf = np.frombuffer(rec["jpg_bytes"], dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        inp, r, pad_x, pad_y = letterbox_800(bgr, 800)
        out = sess.run(None, {in_name: inp})[0][0]  # [8, 13125]
        scores = out[4:, :]  # [4, 13125]
        cls_ids = np.argmax(scores, axis=0)
        confs = scores[cls_ids, np.arange(scores.shape[1])]
        mask = confs >= conf_floor
        if not np.any(mask):
            raw_per_img.append(np.zeros((0, 6), dtype=np.float32))
            continue

        sel = out[:4, mask]  # [4, M]
        sel_confs = confs[mask]
        sel_cls = cls_ids[mask].astype(np.float32)

        cx, cy, bw, bh = sel[0], sel[1], sel[2], sel[3]
        x1 = np.clip((cx - bw * 0.5 - pad_x) / r, 0.0, rec["w"])
        y1 = np.clip((cy - bh * 0.5 - pad_y) / r, 0.0, rec["h"])
        x2 = np.clip((cx + bw * 0.5 - pad_x) / r, 0.0, rec["w"])
        y2 = np.clip((cy + bh * 0.5 - pad_y) / r, 0.0, rec["h"])
        arr = np.stack([x1, y1, x2, y2, sel_confs, sel_cls], axis=1).astype(np.float32)
        # Keep top 3000 by confidence before NMS (matches Ultralytics max_nms safeguard)
        if len(arr) > 3000:
            order = np.argsort(-arr[:, 4])[:3000]
            arr = arr[order]
        raw_per_img.append(arr)
        if (i + 1) % 50 == 0:
            print(f"  [{onnx_path.name}] {i+1}/{len(records)} ({time.time()-t0:.1f}s)", flush=True)
    del sess
    print(f"  [{onnx_path.name}] Finished {len(records)} images in {time.time()-t0:.1f}s", flush=True)
    return raw_per_img


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Fast C++ OpenCV NMS returning kept indices."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    xywh = np.column_stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]]).tolist()
    idxs = cv2.dnn.NMSBoxes(xywh, scores.tolist(), score_threshold=0.0, nms_threshold=float(iou_thr))
    if len(idxs) == 0:
        return np.zeros((0,), dtype=np.int64)
    return np.asarray(idxs, dtype=np.int64).reshape(-1)


def apply_nms_and_filter(
    raw: np.ndarray,
    agnostic_nms: bool,
    nms_iou: float,
    class_confs: tuple[float, float, float, float],
    max_det: int = 300,
) -> np.ndarray:
    """Filter by per-class conf thresholds and apply class-aware or class-agnostic NMS."""
    if len(raw) == 0:
        return raw
    c_arr = np.array(class_confs, dtype=np.float32)
    cls_idx = raw[:, 5].astype(np.int64)
    keep_mask = raw[:, 4] >= c_arr[cls_idx]
    cand = raw[keep_mask]
    if len(cand) == 0:
        return cand

    if agnostic_nms:
        idx = nms_boxes(cand[:, :4], cand[:, 4], nms_iou)[:max_det]
        return cand[idx]

    # Class-aware NMS (offset coordinates by class * max_wh like Ultralytics)
    max_wh = 7680.0
    offs = cand[:, 5:6] * max_wh
    idx = nms_boxes(cand[:, :4] + offs, cand[:, 4], nms_iou)[:max_det]
    return cand[idx]


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute [N, M] IoU matrix between xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_ap50_continuous(recall: np.ndarray, precision: np.ndarray) -> float:
    """Ultralytics-style continuous AP integration (interp on 101 points / continuous envelope)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    ap = np.trapezoid(np.interp(x, mrec, mpre), x) if hasattr(np, "trapezoid") else np.trapz(np.interp(x, mrec, mpre), x)
    return float(ap)


def compute_ap50_for_nms(
    records: list[dict[str, Any]],
    raw_preds: list[np.ndarray],
    indices: list[int],
    agnostic_nms: bool,
    nms_iou: float,
    ap_floor: float = 0.001,
) -> dict[str, float]:
    """Compute per-class AP50 once per (subset, agnostic_nms, nms_iou)."""
    op_gt = [0] * 4
    ap_scores: list[list[float]] = [[] for _ in range(4)]
    ap_tps: list[list[int]] = [[] for _ in range(4)]

    for idx in indices:
        gt = records[idx]["gt"]
        for c in range(4):
            op_gt[c] += int(np.sum(gt[:, 0] == c))
        preds_ap = apply_nms_and_filter(
            raw_preds[idx], agnostic_nms, nms_iou, (ap_floor, ap_floor, ap_floor, ap_floor)
        )
        for c in range(4):
            p_c = preds_ap[preds_ap[:, 5] == c]
            g_c = gt[gt[:, 0] == c][:, 1:5]
            if len(p_c) == 0:
                continue
            p_c = p_c[np.argsort(-p_c[:, 4])]
            ious = box_iou_matrix(p_c[:, :4], g_c)
            matched_g: set[int] = set()
            for pi in range(len(p_c)):
                ap_scores[c].append(float(p_c[pi, 4]))
                best_gi = -1
                best_iou = 0.5
                for gi in range(len(g_c)):
                    if gi not in matched_g and ious[pi, gi] >= best_iou:
                        best_iou = float(ious[pi, gi])
                        best_gi = gi
                if best_gi >= 0:
                    matched_g.add(best_gi)
                    ap_tps[c].append(1)
                else:
                    ap_tps[c].append(0)

    out: dict[str, float] = {}
    for c, cname in enumerate(CLASSES):
        n_gt = op_gt[c]
        sc = np.array(ap_scores[c], dtype=np.float32)
        tp_arr = np.array(ap_tps[c], dtype=np.float32)
        if len(sc) > 0 and n_gt > 0:
            order = np.argsort(-sc)
            tp_cum = np.cumsum(tp_arr[order])
            fp_cum = np.cumsum(1.0 - tp_arr[order])
            rec_curve = tp_cum / n_gt
            prec_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            out[cname] = round(compute_ap50_continuous(rec_curve, prec_curve), 4)
        else:
            out[cname] = 0.0
    return out


def evaluate_subset(
    records: list[dict[str, Any]],
    raw_preds: list[np.ndarray],
    indices: list[int],
    agnostic_nms: bool,
    nms_iou: float,
    class_confs: tuple[float, float, float, float],
    cached_ap50: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute operating P/R/F1 at class_confs AND AP50 at nms setting."""
    op_tp = [0] * 4
    op_fp = [0] * 4
    op_gt = [0] * 4

    for idx in indices:
        gt = records[idx]["gt"]  # [G, 5] cls, x1, y1, x2, y2
        for c in range(4):
            op_gt[c] += int(np.sum(gt[:, 0] == c))

        preds_op = apply_nms_and_filter(raw_preds[idx], agnostic_nms, nms_iou, class_confs)
        for c in range(4):
            p_c = preds_op[preds_op[:, 5] == c]
            g_c = gt[gt[:, 0] == c][:, 1:5]
            if len(p_c) == 0:
                continue
            p_c = p_c[np.argsort(-p_c[:, 4])]
            if len(g_c) == 0:
                op_fp[c] += len(p_c)
                continue
            ious = box_iou_matrix(p_c[:, :4], g_c)
            matched_g: set[int] = set()
            for pi in range(len(p_c)):
                best_gi = -1
                best_iou = 0.5
                for gi in range(len(g_c)):
                    if gi not in matched_g and ious[pi, gi] >= best_iou:
                        best_iou = float(ious[pi, gi])
                        best_gi = gi
                if best_gi >= 0:
                    matched_g.add(best_gi)
                    op_tp[c] += 1
                else:
                    op_fp[c] += 1

    ap_map = cached_ap50 if cached_ap50 is not None else compute_ap50_for_nms(
        records, raw_preds, indices, agnostic_nms, nms_iou
    )

    per_class: dict[str, Any] = {}
    for c, cname in enumerate(CLASSES):
        tp, fp, n_gt = op_tp[c], op_fp[c], op_gt[c]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / n_gt if n_gt > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_class[cname] = {
            "gt": n_gt,
            "tp": tp,
            "fp": fp,
            "P": round(p, 4),
            "R": round(r, 4),
            "F1": round(f1, 4),
            "AP50": ap_map[cname],
        }

    tot_tp = sum(op_tp)
    tot_fp = sum(op_fp)
    tot_gt = sum(op_gt)
    macro_p = sum(per_class[c]["P"] for c in CLASSES) / 4.0
    macro_r = sum(per_class[c]["R"] for c in CLASSES) / 4.0
    macro_f1 = sum(per_class[c]["F1"] for c in CLASSES) / 4.0
    map50 = sum(per_class[c]["AP50"] for c in CLASSES) / 4.0
    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = tot_tp / tot_gt if tot_gt > 0 else 0.0

    return {
        "mAP50": round(map50, 4),
        "macro_P": round(macro_p, 4),
        "macro_R": round(macro_r, 4),
        "macro_F1": round(macro_f1, 4),
        "micro_P": round(micro_p, 4),
        "micro_R": round(micro_r, 4),
        "per_class": per_class,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "yolo11s_800_v3_2of3=/home/ubuntu/colab_v3_2of3_work/v3_2of3_outputs/exports/yolo11s_800_v3_2of3.onnx",
            "yolo11s_800_v3_1=/home/ubuntu/colab_v3_1_work/checkpoints/yolo11s_800_v3_1/yolo11s_800_v3_1.onnx",
            "yolo11m_800_v3_2of3=/home/ubuntu/colab_v3_2of3_work/v3_2of3_outputs/exports/yolo11m_800_v3_2of3.onnx",
        ],
    )
    ap.add_argument("--v2-zip", type=Path, default=Path("/home/ubuntu/colab_v2_work/demo_ds_curated_v2-3789.zip"))
    ap.add_argument("--val-atsc-list", type=Path, default=Path("/home/ubuntu/Dataset/metadata/val_atsc_filenames.txt"))
    ap.add_argument("--out-json", type=Path, default=Path("/home/ubuntu/Dataset/metadata/inference_sweep_results.json"))
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    print("Loading validation dataset...", flush=True)
    records, _ = load_val_dataset(args.v2_zip, args.val_atsc_list)
    full_idx = list(range(len(records)))
    atsc_idx = [i for i, r in enumerate(records) if r["is_atsc"]]
    print(f"Loaded {len(full_idx)} val_full images ({len(atsc_idx)} val_atsc).", flush=True)

    configs: list[tuple[str, bool, float, tuple[float, float, float, float]]] = [
        ("baseline_ultralytics_iou0.70_c0.25", False, 0.70, (0.25, 0.25, 0.25, 0.25)),
        ("class_aware_iou0.50_c0.25", False, 0.50, (0.25, 0.25, 0.25, 0.25)),
        ("agnostic_iou0.45_c0.25", True, 0.45, (0.25, 0.25, 0.25, 0.25)),
        ("agnostic_iou0.50_c0.25", True, 0.50, (0.25, 0.25, 0.25, 0.25)),
        ("agnostic_iou0.55_c0.25", True, 0.55, (0.25, 0.25, 0.25, 0.25)),
    ]
    for agn_tag, agn, iou in [("aware_iou0.50", False, 0.50), ("agnostic_iou0.50", True, 0.50), ("agnostic_iou0.45", True, 0.45)]:
        for bus_c in (0.15, 0.20, 0.25):
            for trk_c in (0.30, 0.35, 0.40, 0.45):
                configs.append(
                    (f"{agn_tag}_bus{bus_c:.2f}_trk{trk_c:.2f}", agn, iou, (0.25, 0.25, bus_c, trk_c))
                )

    results: dict[str, Any] = {}
    if args.out_json.exists():
        try:
            results = json.loads(args.out_json.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    for spec in args.models:
        name, path_str = spec.split("=", 1)
        onnx_p = Path(path_str)
        if not onnx_p.exists():
            print(f"Skipping missing {onnx_p}")
            continue
        raw = extract_raw_candidates(onnx_p, records, conf_floor=0.001, threads=args.threads)
        ap_cache_atsc: dict[tuple[bool, float], dict[str, float]] = {}
        ap_cache_full: dict[tuple[bool, float], dict[str, float]] = {}
        model_res: dict[str, Any] = {"onnx": str(onnx_p), "val_atsc": {}, "val_full": {}}
        for cfg_name, agn, iou, cls_confs in configs:
            key = (agn, iou)
            if key not in ap_cache_atsc:
                ap_cache_atsc[key] = compute_ap50_for_nms(records, raw, atsc_idx, agn, iou)
                ap_cache_full[key] = compute_ap50_for_nms(records, raw, full_idx, agn, iou)
            model_res["val_atsc"][cfg_name] = evaluate_subset(
                records, raw, atsc_idx, agn, iou, cls_confs, cached_ap50=ap_cache_atsc[key]
            )
            model_res["val_full"][cfg_name] = evaluate_subset(
                records, raw, full_idx, agn, iou, cls_confs, cached_ap50=ap_cache_full[key]
            )
        results[name] = model_res
        # Save incrementally after each model
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved partial results for {name} -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
