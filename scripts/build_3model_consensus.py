"""Compute 3-model consensus labels and comparison visuals across Final.pt, yolo11m_800_v2, and LocateAnything-3B."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CLASSES = ("motorcycle", "car", "bus", "truck")
MODEL_COLORS = {
    "final": (0, 215, 255),       # gold/amber
    "yolo11m_v2": (50, 220, 90),  # green
    "locateanything": (255, 130, 50),  # blue-orange in BGR -> (255, 130, 50) sky blue
    "consensus": (220, 70, 240),  # magenta
}
CLASS_COLORS = {
    "motorcycle": (0, 200, 255),
    "car": (60, 210, 80),
    "bus": (40, 90, 255),
    "truck": (230, 120, 40),
}


def box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def load_preds(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out[row["file_name"]] = row
    return out


def match_consensus_image(
    boxes_f: list[dict[str, Any]],
    boxes_v: list[dict[str, Any]],
    boxes_l: list[dict[str, Any]],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    """Cluster same-class predictions across 3 models and emit 2/3 & 3/3 consensus boxes."""
    # Tag every detection with its source model.
    tagged: list[dict[str, Any]] = []
    for m_name, blist in (("final", boxes_f), ("yolo11m_v2", boxes_v), ("locateanything", boxes_l)):
        for b in blist:
            tagged.append({
                "model": m_name,
                "cls": b["cls"],
                "label": b["label"],
                "conf": float(b.get("conf", 1.0)),
                "xyxy": b["xyxy"],
            })

    # Greedy same-class clustering (sorted by confidence, YOLO before LA tie-break).
    order = {"final": 2, "yolo11m_v2": 1, "locateanything": 0}
    tagged.sort(key=lambda x: (x["conf"], order[x["model"]]), reverse=True)

    clusters: list[dict[str, Any]] = []
    for det in tagged:
        best_idx = -1
        best_iou = 0.0
        for idx, cl in enumerate(clusters):
            if cl["cls"] != det["cls"] or det["model"] in cl["models"]:
                continue
            iou = box_iou(cl["xyxy"], det["xyxy"])
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            cl = clusters[best_idx]
            cl["members"].append(det)
            cl["models"].add(det["model"])
            # Confidence-weighted coordinate average across agreeing models.
            ws = [m["conf"] for m in cl["members"]]
            wsum = sum(ws) or 1.0
            cl["xyxy"] = [
                round(sum(m["xyxy"][k] * m["conf"] for m in cl["members"]) / wsum, 2)
                for k in range(4)
            ]
        else:
            clusters.append({
                "cls": det["cls"],
                "label": det["label"],
                "models": {det["model"]},
                "members": [det],
                "xyxy": list(det["xyxy"]),
            })

    consensus_3 = []
    consensus_2plus = []
    for cl in clusters:
        votes = len(cl["models"])
        rec = {
            "cls": cl["cls"],
            "label": cl["label"],
            "votes": votes,
            "models": sorted(cl["models"]),
            "conf": round(sum(m["conf"] for m in cl["members"]) / votes, 4),
            "xyxy": cl["xyxy"],
        }
        if votes == 3:
            consensus_3.append(rec)
        if votes >= 2:
            consensus_2plus.append(rec)

    return {
        "clusters": clusters,
        "consensus_3": consensus_3,
        "consensus_2plus": consensus_2plus,
    }


def eval_against_gt(
    gt_by_name: dict[str, list[dict[str, Any]]],
    preds_by_name: dict[str, list[dict[str, Any]]],
    iou_thresh: float = 0.5,
) -> dict[str, Any]:
    tp = fp = fn = 0
    per_cls = {c: [0, 0, 0] for c in CLASSES}
    for fn_name, gt_boxes in gt_by_name.items():
        p_boxes = preds_by_name.get(fn_name, [])
        p_sorted = sorted(p_boxes, key=lambda x: x.get("conf", 1.0), reverse=True)
        matched = set()
        for pb in p_sorted:
            best_i = -1
            best_iou = 0.0
            for gi, gb in enumerate(gt_boxes):
                if gi in matched or gb["label"] != pb["label"]:
                    continue
                iou = box_iou(pb["xyxy"], gb["xyxy"])
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_i = gi
            if best_i >= 0:
                matched.add(best_i)
                tp += 1
                per_cls[pb["label"]][0] += 1
            else:
                fp += 1
                per_cls[pb["label"]][1] += 1
        for gi, gb in enumerate(gt_boxes):
            if gi not in matched:
                fn += 1
                per_cls[gb["label"]][2] += 1
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    cls_f1 = {}
    for c, (ctp, cfp, cfn) in per_cls.items():
        cp = ctp / (ctp + cfp) if (ctp + cfp) else 0.0
        cr = ctp / (ctp + cfn) if (ctp + cfn) else 0.0
        cf1 = 2 * cp * cr / (cp + cr) if (cp + cr) else 0.0
        cls_f1[c] = {"P": round(cp, 4), "R": round(cr, 4), "F1": round(cf1, 4), "gt": ctp + cfn}
    return {"TP": tp, "FP": fp, "FN": fn, "P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4), "per_class": cls_f1}


def draw_panel(img_bgr: np.ndarray, boxes: list[dict[str, Any]], title: str, show_votes: bool = False) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    scale = 640.0 / max(w, 1)
    nw, nh = 640, max(2, int(round(h * scale)))
    canvas = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA)

    for b in boxes:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in b["xyxy"]]
        lbl = b["label"]
        color = CLASS_COLORS.get(lbl, (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = lbl if not show_votes else f"{lbl} ({b.get('votes', 1)}/3)"
        if not show_votes and "conf" in b and b["conf"] < 1.0:
            tag = f"{lbl} {b['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(canvas, tag, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # Top title banner
    cv2.rectangle(canvas, (0, 0), (nw, 28), (20, 20, 25), -1)
    cv2.putText(canvas, f"{title} ({len(boxes)} boxes)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def source_group(filename: str, v2_splits: dict[str, str]) -> str:
    if filename in v2_splits:
        return f"v2_{v2_splits[filename]}"
    if filename.startswith("bmd45_"):
        return "v3_bmd45"
    if filename.startswith("id_"):
        return "v3_indonesia_cctv"
    if filename.startswith("us_"):
        return "v3_us_dot_cctv"
    if filename.startswith("vid_wm_"):
        return "v3_wikimedia_video"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, default=Path("/home/ubuntu/Dataset/images"))
    ap.add_argument("--v2-zip", type=Path, default=Path("/home/ubuntu/colab_v2_work/demo_ds_curated_v2-3789.zip"))
    ap.add_argument("--bmd-coco", type=Path, default=Path("/home/ubuntu/Dataset/metadata/v3_bmd45_annotations.json"))
    ap.add_argument("--val-atsc-list", type=Path, default=Path("/home/ubuntu/Dataset/metadata/val_atsc_filenames.txt"))
    ap.add_argument("--dataset-index", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    idx = json.loads(args.dataset_index.read_text(encoding="utf-8"))
    v2_splits: dict[str, str] = idx["v2_splits"]
    all_names = sorted(list(v2_splits.keys()) + idx["v3_names"])

    p_final = load_preds(args.work_dir / "final_pt_10k.jsonl")
    p_v2 = load_preds(args.work_dir / "yolo11m_v2_10k.jsonl")
    p_la = load_preds(args.work_dir / "locateanything_10k.jsonl")

    stats = {
        "total_images": len(all_names),
        "per_model": {
            "Final.pt": {"images_with_boxes": 0, "total_boxes": 0, "per_class": Counter()},
            "yolo11m_800_v2": {"images_with_boxes": 0, "total_boxes": 0, "per_class": Counter()},
            "LocateAnything-3B": {"images_with_boxes": 0, "total_boxes": 0, "per_class": Counter()},
            "Consensus_2of3": {"images_with_boxes": 0, "total_boxes": 0, "per_class": Counter()},
            "Consensus_3of3": {"images_with_boxes": 0, "total_boxes": 0, "per_class": Counter()},
        },
        "by_source": defaultdict(lambda: Counter()),
    }

    consensus_out = args.out_dir / "consensus_10k.jsonl"
    preds_map = {"Final.pt": {}, "yolo11m_800_v2": {}, "LocateAnything-3B": {}, "Consensus_2of3": {}, "Consensus_3of3": {}}
    dims_map: dict[str, tuple[int, int]] = {}
    by_grp_samples: dict[str, list[str]] = defaultdict(list)
    seen_cam_prefixes: dict[str, set[str]] = defaultdict(set)

    with open(consensus_out, "w", encoding="utf-8") as cf:
        for fn in all_names:
            rf = p_final.get(fn, {})
            rv = p_v2.get(fn, {})
            rl = p_la.get(fn, {})
            bf = rf.get("boxes", [])
            bv = rv.get("boxes", [])
            bl_raw = rl.get("boxes", [])
            w = rf.get("w") or rv.get("w") or rl.get("w") or 0
            h = rf.get("h") or rv.get("h") or rl.get("h") or 0
            lw = rl.get("w") or w
            lh = rl.get("h") or h
            if lw and lh and (lw != w or lh != h):
                sx, sy = w / float(lw), h / float(lh)
                bl = [
                    {
                        **b,
                        "xyxy": [
                            round(b["xyxy"][0] * sx, 2),
                            round(b["xyxy"][1] * sy, 2),
                            round(b["xyxy"][2] * sx, 2),
                            round(b["xyxy"][3] * sy, 2),
                        ],
                    }
                    for b in bl_raw
                ]
            else:
                bl = bl_raw

            res = match_consensus_image(bf, bv, bl)
            c2 = res["consensus_2plus"]
            c3 = res["consensus_3"]

            preds_map["Final.pt"][fn] = bf
            preds_map["yolo11m_800_v2"][fn] = bv
            preds_map["LocateAnything-3B"][fn] = bl
            preds_map["Consensus_2of3"][fn] = c2
            preds_map["Consensus_3of3"][fn] = c3
            dims_map[fn] = (int(w), int(h))

            for m_key, blist in (
                ("Final.pt", bf),
                ("yolo11m_800_v2", bv),
                ("LocateAnything-3B", bl),
                ("Consensus_2of3", c2),
                ("Consensus_3of3", c3),
            ):
                if blist:
                    stats["per_model"][m_key]["images_with_boxes"] += 1
                stats["per_model"][m_key]["total_boxes"] += len(blist)
                for b in blist:
                    stats["per_model"][m_key]["per_class"][b["label"]] += 1

            grp = source_group(fn, v2_splits)
            sg = stats["by_source"][grp]
            sg["images"] += 1
            sg["final_boxes"] += len(bf)
            sg["v2_boxes"] += len(bv)
            sg["la_boxes"] += len(bl)
            sg["cons2_boxes"] += len(c2)
            sg["cons3_boxes"] += len(c3)
            cam_prefix = Path(fn).stem[:20]
            if len(c2) >= 3 and len(bl) >= 2 and cam_prefix not in seen_cam_prefixes[grp] and len(by_grp_samples[grp]) < 4:
                seen_cam_prefixes[grp].add(cam_prefix)
                by_grp_samples[grp].append(fn)

            cf.write(json.dumps({
                "file_name": fn,
                "source_group": grp,
                "w": w,
                "h": h,
                "consensus_2of3": c2,
                "consensus_3of3": c3,
            }) + "\n")

    # Ground truth evaluation against BMD-45 (4,746 images) and v2_val / val_atsc
    bmd_eval = {}
    if args.bmd_coco.exists():
        bd = json.loads(args.bmd_coco.read_text(encoding="utf-8"))
        id_to_fn = {im["id"]: im["file_name"] for im in bd["images"]}
        cats = {c["id"]: c["name"] for c in bd["categories"]}
        gt_bmd: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for a in bd["annotations"]:
            x, y, bw, bh = a["bbox"]
            gt_bmd[id_to_fn[a["image_id"]]].append({
                "label": cats[a["category_id"]],
                "xyxy": [x, y, x + bw, y + bh],
            })
        for m_key in preds_map:
            bmd_eval[m_key] = eval_against_gt(gt_bmd, preds_map[m_key])

    import zipfile
    zf = zipfile.ZipFile(args.v2_zip) if args.v2_zip.exists() else None
    v2_val_eval = {}
    val_atsc_eval = {}
    if zf is not None:
        val_fns = [fn for fn, sp in v2_splits.items() if sp == "val"]
        gt_v2_val: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for fn in val_fns:
            w, h = dims_map.get(fn, (0, 0))
            if not w or not h:
                continue
            lbl_path = f"demo_ds_curated_v2/dataset/labels/val/{Path(fn).stem}.txt"
            try:
                raw_lbl = zf.read(lbl_path).decode("utf-8")
            except KeyError:
                continue
            boxes_gt = []
            for ln in raw_lbl.splitlines():
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                boxes_gt.append({
                    "label": CLASSES[cid],
                    "xyxy": [(xc - bw / 2.0) * w, (yc - bh / 2.0) * h, (xc + bw / 2.0) * w, (yc + bh / 2.0) * h],
                })
            gt_v2_val[fn] = boxes_gt
        if gt_v2_val:
            for m_key in preds_map:
                v2_val_eval[m_key] = eval_against_gt(gt_v2_val, preds_map[m_key])
        if args.val_atsc_list.exists():
            atsc_names = [ln.strip() for ln in args.val_atsc_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
            gt_atsc = {fn: gt_v2_val[fn] for fn in atsc_names if fn in gt_v2_val}
            if gt_atsc:
                for m_key in preds_map:
                    val_atsc_eval[m_key] = eval_against_gt(gt_atsc, preds_map[m_key])

    # Render 2x2 visual comparison grids for sample images across v3 sources and v2_val
    for existing_png in vis_dir.glob("compare_*.png"):
        existing_png.unlink()
    rendered_panels: list[dict[str, Any]] = []
    for grp in ("v3_indonesia_cctv", "v3_bmd45", "v3_us_dot_cctv", "v3_wikimedia_video", "v2_val"):
        for fn in by_grp_samples.get(grp, [])[:1]:
            img_p = args.images_dir / fn
            bgr = None
            if img_p.exists():
                bgr = cv2.imread(str(img_p))
            elif zf is not None:
                for cand in (f"demo_ds_curated_v2/dataset/images/train/{fn}", f"demo_ds_curated_v2/dataset/images/val/{fn}"):
                    try:
                        buf = np.frombuffer(zf.read(cand), dtype=np.uint8)
                        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                        break
                    except KeyError:
                        continue
            if bgr is None:
                continue

            p1 = draw_panel(bgr, preds_map["Final.pt"][fn], "Final.pt @ 800")
            p2 = draw_panel(bgr, preds_map["yolo11m_800_v2"][fn], "yolo11m_800_v2")
            p3 = draw_panel(bgr, preds_map["LocateAnything-3B"][fn], "LocateAnything-3B")
            p4 = draw_panel(bgr, preds_map["Consensus_2of3"][fn], "2/3+3/3 Consensus", show_votes=True)
            grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
            out_img = vis_dir / f"compare_{grp}_{Path(fn).stem[:64]}.png"
            cv2.imwrite(str(out_img), grid)
            rendered_panels.append({
                "group": grp,
                "file_name": fn,
                "panel_path": str(out_img),
                "counts": {
                    "Final.pt": len(preds_map["Final.pt"][fn]),
                    "yolo11m_800_v2": len(preds_map["yolo11m_800_v2"][fn]),
                    "LocateAnything-3B": len(preds_map["LocateAnything-3B"][fn]),
                    "Consensus_2of3": len(preds_map["Consensus_2of3"][fn]),
                    "Consensus_3of3": len(preds_map["Consensus_3of3"][fn]),
                },
            })

    summary = {
        "total_images": stats["total_images"],
        "per_model": {
            k: {
                "images_with_boxes": v["images_with_boxes"],
                "total_boxes": v["total_boxes"],
                "per_class": dict(v["per_class"]),
            }
            for k, v in stats["per_model"].items()
        },
        "by_source": {k: dict(v) for k, v in stats["by_source"].items()},
        "bmd45_ground_truth_eval_iou50": bmd_eval,
        "v2_val_ground_truth_eval_iou50": v2_val_eval,
        "val_atsc_ground_truth_eval_iou50": val_atsc_eval,
        "rendered_panels": rendered_panels,
    }
    (args.out_dir / "labeling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
