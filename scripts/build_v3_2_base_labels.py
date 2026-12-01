"""Build cleaned v3.2 base YOLO labels (v2_train + BMD-45 GT+3/3 backfill + cleaned US DOT) and package new images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_3model_consensus import CLASSES, box_iou, load_preds, match_consensus_image
from build_v3_yolo_dataset import add_bytes, to_yolo_lines
from quality_dedup import is_blocked_val_camera

CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def box_ioa_inner(inner: list[float], outer: list[float]) -> float:
    """Intersection over area of inner box."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_in = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_in


def clean_cross_class_and_splits(
    boxes: list[dict[str, Any]],
    iou_nms: float = 0.50,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove cross-class duplicates (IoU>=0.50) and split truck/car fragments inside bus/truck."""
    stats = {"cross_nms_removed": 0, "split_box_removed": 0}
    if len(boxes) <= 1:
        return boxes, stats

    # Rank: higher votes first, then teacher trust (F+V agreement > F/V > L-only), then conf
    def rank_key(b: dict[str, Any]) -> tuple[int, int, float]:
        votes = int(b.get("votes", 1))
        models = set(b.get("models", []))
        fv_bonus = 1 if ("final" in models and "yolo11m_v2" in models) else 0
        return (votes, fv_bonus, float(b.get("conf", 0.5)))

    ordered = sorted(boxes, key=rank_key, reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        dup = False
        for k in kept:
            if box_iou(cand["xyxy"], k["xyxy"]) >= iou_nms:
                dup = True
                stats["cross_nms_removed"] += 1
                break
        if not dup:
            kept.append(cand)

    # Second pass: suppress fragmented truck boxes strictly inside a larger bus/truck box
    final_boxes: list[dict[str, Any]] = []
    for i, b in enumerate(kept):
        area_b = max(1e-9, (b["xyxy"][2] - b["xyxy"][0]) * (b["xyxy"][3] - b["xyxy"][1]))
        drop = False
        if b["label"] == "truck":
            for j, outer in enumerate(kept):
                if i == j or outer["label"] not in ("bus", "truck"):
                    continue
                area_o = max(1e-9, (outer["xyxy"][2] - outer["xyxy"][0]) * (outer["xyxy"][3] - outer["xyxy"][1]))
                if area_b < 0.65 * area_o and box_ioa_inner(b["xyxy"], outer["xyxy"]) >= 0.80:
                    drop = True
                    stats["split_box_removed"] += 1
                    break
        if not drop:
            final_boxes.append(b)
    return final_boxes, stats


def build_us_dot_cleaned(
    bf: list[dict[str, Any]],
    bv: list[dict[str, Any]],
    bl: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build 2/3 consensus + class-agnostic tie recovery + cross-class/split cleanup for US DOT."""
    res = match_consensus_image(bf, bv, bl)
    c2 = res["consensus_2plus"]
    extra_stats = {"tie_recovered": 0}

    # Class-agnostic clustering across the 3 teachers to recover 2+ teacher detections with class disagreement
    tagged: list[dict[str, Any]] = []
    for m_name, blist in (("final", bf), ("yolo11m_v2", bv), ("locateanything", bl)):
        for b in blist:
            tagged.append({
                "model": m_name,
                "label": b["label"],
                "conf": float(b.get("conf", 1.0)),
                "xyxy": b["xyxy"],
            })
    order = {"final": 2, "yolo11m_v2": 1, "locateanything": 0}
    tagged.sort(key=lambda x: (x["conf"], order[x["model"]]), reverse=True)

    clusters: list[dict[str, Any]] = []
    for det in tagged:
        best_i, best_iou = -1, 0.0
        for idx_c, cl in enumerate(clusters):
            if det["model"] in cl["models"]:
                continue
            iv = box_iou(cl["xyxy"], det["xyxy"])
            if iv >= 0.50 and iv > best_iou:
                best_iou, best_i = iv, idx_c
        if best_i >= 0:
            cl = clusters[best_i]
            cl["models"].add(det["model"])
            cl["dets"].append(det)
        else:
            clusters.append({"models": {det["model"]}, "dets": [det], "xyxy": det["xyxy"]})

    for cl in clusters:
        if len(cl["dets"]) < 2:
            continue
        lbl_cnt = Counter(d["label"] for d in cl["dets"])
        if lbl_cnt.most_common(1)[0][1] >= 2:
            continue  # Already covered by c2
        # Skip if already overlaps an existing c2 box
        if any(box_iou(cl["xyxy"], cb["xyxy"]) >= 0.45 for cb in c2):
            continue

        by_m = {d["model"]: d for d in cl["dets"]}
        f_det = by_m.get("final")
        v_det = by_m.get("yolo11m_v2")
        # Empirical tie rule from v2_val GT audit: trust Final.pt when Final & v2 both detect (>=0.35),
        # never emit lone LocateAnything 'bus' against Final/v2 'car'.
        chosen = None
        if f_det and v_det and max(f_det["conf"], v_det["conf"]) >= 0.35:
            chosen = f_det if f_det["conf"] >= v_det["conf"] else v_det
        elif f_det and f_det["conf"] >= 0.45 and f_det["label"] != "bus":
            chosen = f_det
        elif v_det and v_det["conf"] >= 0.45 and v_det["label"] != "bus":
            chosen = v_det

        if chosen is not None:
            avg_box = [
                sum(d["xyxy"][k] for d in cl["dets"]) / len(cl["dets"])
                for k in range(4)
            ]
            c2.append({
                "label": chosen["label"],
                "votes": len(cl["dets"]),
                "models": sorted(cl["models"]),
                "conf": chosen["conf"],
                "xyxy": avg_box,
            })
            extra_stats["tie_recovered"] += 1

    cleaned, c_stats = clean_cross_class_and_splits(c2, iou_nms=0.50)
    extra_stats.update(c_stats)
    return cleaned, extra_stats


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/home/ubuntu/label10k_work"))
    ap.add_argument("--images-dir", type=Path, default=Path("/home/ubuntu/Dataset/images"))
    ap.add_argument("--metadata-dir", type=Path, default=Path("/home/ubuntu/Dataset/metadata"))
    ap.add_argument("--v2-zip", type=Path, default=Path("/home/ubuntu/colab_v2_work/demo_ds_curated_v2-3789.zip"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/colab_v3_2_work"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((args.work_dir / "dataset_index.json").read_text(encoding="utf-8"))
    v2_splits: dict[str, str] = idx["v2_splits"]
    v2_train = sorted(fn for fn, sp in v2_splits.items() if sp == "train")
    v2_val = sorted(fn for fn, sp in v2_splits.items() if sp == "val")
    v3_existing_names = set(idx["v3_names"])

    val_fns = {ln.strip() for ln in (args.metadata_dir / "val_filenames.txt").read_text().splitlines() if ln.strip()}
    val_atsc = {ln.strip() for ln in (args.metadata_dir / "val_atsc_filenames.txt").read_text().splitlines() if ln.strip()}
    all_val_names = set(v2_val) | val_fns | val_atsc

    # Collect val MD5s from md5_manifest.txt
    val_md5s: set[str] = set()
    for line in (args.metadata_dir / "md5_manifest.txt").read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 3 and (parts[-1] in all_val_names or parts[1] == "val"):
            val_md5s.add(parts[0])

    manifest_rows = list(csv.DictReader(open(args.metadata_dir / "v3_collected_manifest.csv", encoding="utf-8", newline="")))
    blocked_tokens = ("pasteur", "jackson_junction")

    # Strict zero-leakage assertions across all v2_train and all v3_collected_manifest rows
    assert not (set(v2_train) & all_val_names), "v2_train overlaps validation!"
    v3_all_names: list[str] = []
    v3_by_source: dict[str, str] = {}
    for row in manifest_rows:
        fn = row["filename"]
        assert fn not in all_val_names, f"Validation filename leaked into v3: {fn}"
        assert row["md5"] not in val_md5s, f"Validation MD5 leaked into v3: {fn}"
        low = fn.lower()
        assert not any(tok in low for tok in blocked_tokens), f"Blocked token in v3 filename: {fn}"
        assert not is_blocked_val_camera(f"{fn} {row.get('camera_key', '')} {row.get('source_url', '')}", row.get("city_region", "")), f"Blocked val camera: {fn}"
        v3_all_names.append(fn)
        v3_by_source[fn] = row["source"]

    p_f = load_preds(args.work_dir / "final_pt_10k.jsonl")
    p_v = load_preds(args.work_dir / "yolo11m_v2_10k.jsonl")
    p_l = load_preds(args.work_dir / "locateanything_10k.jsonl")

    bd = json.loads((args.metadata_dir / "v3_bmd45_annotations.json").read_text(encoding="utf-8"))
    id_to_fn = {im["id"]: im["file_name"] for im in bd["images"]}
    cats = {c["id"]: c["name"] for c in bd["categories"]}
    bmd_gt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in bd["annotations"]:
        x, y, bw, bh = a["bbox"]
        bmd_gt[id_to_fn[a["image_id"]]].append({"label": cats[a["category_id"]], "xyxy": [x, y, x + bw, y + bh]})

    zf = zipfile.ZipFile(args.v2_zip)

    stats: dict[str, Any] = {
        "v2_train": 0,
        "bmd45_imgs": 0,
        "bmd45_gt_boxes": 0,
        "bmd45_backfill_3of3_boxes": 0,
        "bmd45_backfill_by_class": Counter(),
        "us_dot_imgs": 0,
        "us_dot_empty_bg": 0,
        "us_dot_skipped": 0,
        "us_dot_boxes": 0,
        "us_dot_tie_recovered": 0,
        "us_dot_cross_nms_removed": 0,
        "us_dot_split_removed": 0,
        "id_cctv_total": 0,
        "wikimedia_total": 0,
        "new_images_to_upload": 0,
        "base_classes": Counter(),
        "base_oversample_copies": Counter(),
    }

    base_tar = args.out_dir / "v3_2_base_labels.tar.gz"
    new_imgs_tar = args.out_dir / "v3_2_new_images.tar"
    base_plan: list[dict[str, Any]] = []
    id_wm_list: list[dict[str, str]] = []
    new_image_files: list[str] = []

    with tarfile.open(base_tar, "w:gz") as tf_lbl:
        # 1. v2_train (3,418 images)
        for fn in v2_train:
            lbl_arc = f"demo_ds_curated_v2/dataset/labels/train/{Path(fn).stem}.txt"
            data = zf.read(lbl_arc)
            add_bytes(tf_lbl, f"labels/train/{Path(fn).stem}.txt", data)

            cls_present: set[str] = set()
            for ln in data.decode("utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) >= 5:
                    cname = CLASSES[int(parts[0])]
                    cls_present.add(cname)
                    stats["base_classes"][cname] += 1

            low = fn.lower()
            is_id_v2 = low.startswith(("semar", "pasteur", "jackson", "bandung", "surakarta", "salatiga", "id_"))
            if is_id_v2 and "bus" in cls_present:
                copies, grp = 4, "v2_id_bus"
            elif is_id_v2 and "truck" in cls_present:
                copies, grp = 3, "v2_id_truck"
            elif is_id_v2:
                copies, grp = 2, "v2_id_other"
            elif "bus" in cls_present:
                copies, grp = 2, "v2_curated_bus"
            else:
                copies, grp = 1, "v2_curated_other"

            base_plan.append({"file_name": fn, "stem": Path(fn).stem, "copies": copies, "group": grp})
            stats["v2_train"] += 1
            stats["base_oversample_copies"][grp] += copies

        # 2. v3 images: BMD-45 (GT + 3/3 backfill), US DOT (cleaned+recovered), ID CCTV & Wikimedia (staged for Colab 3-teacher labeling)
        for fn in sorted(v3_all_names):
            src = v3_by_source[fn]
            if src == "bmd45_cctv":
                rf, rv, rl = p_f[fn], p_v[fn], p_l[fn]
                w = int(rf["w"] or rv["w"] or rl["w"])
                h = int(rf["h"] or rv["h"] or rl["h"])
                bf, bv, bl_raw = rf["boxes"], rv["boxes"], rl["boxes"]
                lw, lh = rl["w"] or w, rl["h"] or h
                if lw and lh and (lw != w or lh != h):
                    sx, sy = w / float(lw), h / float(lh)
                    bl = [{**b, "xyxy": [b["xyxy"][0]*sx, b["xyxy"][1]*sy, b["xyxy"][2]*sx, b["xyxy"][3]*sy]} for b in bl_raw]
                else:
                    bl = bl_raw

                gt_boxes = list(bmd_gt[fn])
                stats["bmd45_gt_boxes"] += len(gt_boxes)
                c3 = match_consensus_image(bf, bv, bl)["consensus_3"]
                for cb in c3:
                    if not any(box_iou(cb["xyxy"], gb["xyxy"]) >= 0.30 for gb in gt_boxes):
                        gt_boxes.append({"label": cb["label"], "xyxy": cb["xyxy"]})
                        stats["bmd45_backfill_3of3_boxes"] += 1
                        stats["bmd45_backfill_by_class"][cb["label"]] += 1

                txt = to_yolo_lines(gt_boxes, w, h)
                add_bytes(tf_lbl, f"labels/train/{Path(fn).stem}.txt", txt.encode("utf-8"))
                for b in gt_boxes:
                    stats["base_classes"][b["label"]] += 1
                base_plan.append({"file_name": fn, "stem": Path(fn).stem, "copies": 1, "group": "v3_bmd45_gt_clean"})
                stats["bmd45_imgs"] += 1
                stats["base_oversample_copies"]["v3_bmd45_gt_clean"] += 1

            elif src in ("us_iowa_dot", "us_caltrans_hls"):
                rf, rv, rl = p_f[fn], p_v[fn], p_l[fn]
                w = int(rf["w"] or rv["w"] or rl["w"])
                h = int(rf["h"] or rv["h"] or rl["h"])
                bf, bv, bl_raw = rf["boxes"], rv["boxes"], rl["boxes"]
                lw, lh = rl["w"] or w, rl["h"] or h
                if lw and lh and (lw != w or lh != h):
                    sx, sy = w / float(lw), h / float(lh)
                    bl = [{**b, "xyxy": [b["xyxy"][0]*sx, b["xyxy"][1]*sy, b["xyxy"][2]*sx, b["xyxy"][3]*sy]} for b in bl_raw]
                else:
                    bl = bl_raw

                cleaned, c_st = build_us_dot_cleaned(bf, bv, bl)
                stats["us_dot_tie_recovered"] += c_st["tie_recovered"]
                stats["us_dot_cross_nms_removed"] += c_st["cross_nms_removed"]
                stats["us_dot_split_removed"] += c_st["split_box_removed"]

                if cleaned:
                    txt = to_yolo_lines(cleaned, w, h)
                    add_bytes(tf_lbl, f"labels/train/{Path(fn).stem}.txt", txt.encode("utf-8"))
                    base_plan.append({"file_name": fn, "stem": Path(fn).stem, "copies": 1, "group": "v3_us_dot_clean"})
                    stats["us_dot_imgs"] += 1
                    stats["us_dot_boxes"] += len(cleaned)
                    stats["base_oversample_copies"]["v3_us_dot_clean"] += 1
                    for b in cleaned:
                        stats["base_classes"][b["label"]] += 1
                elif len(bf) == 0 and len(bv) == 0 and len(bl) == 0:
                    add_bytes(tf_lbl, f"labels/train/{Path(fn).stem}.txt", b"")
                    base_plan.append({"file_name": fn, "stem": Path(fn).stem, "copies": 1, "group": "v3_us_dot_clean"})
                    stats["us_dot_empty_bg"] += 1
                    stats["base_oversample_copies"]["v3_us_dot_clean"] += 1
                else:
                    stats["us_dot_skipped"] += 1

            elif src.startswith("id_") or src == "wikimedia_traffic_video":
                grp_tag = "id_cctv" if src.startswith("id_") else "wikimedia"
                id_wm_list.append({"file_name": fn, "stem": Path(fn).stem, "group": grp_tag, "source": src})
                if grp_tag == "id_cctv":
                    stats["id_cctv_total"] += 1
                else:
                    stats["wikimedia_total"] += 1
                if fn not in v3_existing_names:
                    new_image_files.append(fn)

        add_bytes(tf_lbl, "base_oversample_plan.json", json.dumps(base_plan).encode("utf-8"))
        add_bytes(tf_lbl, "id_wm_targets.json", json.dumps(id_wm_list).encode("utf-8"))

    # Package only the newly collected images (not in Drive v3_6701_images.tar)
    with tarfile.open(new_imgs_tar, "w") as tf_img:
        for fn in sorted(new_image_files):
            p = args.images_dir / fn
            assert p.exists(), f"Missing new image {p}"
            tf_img.add(p, arcname=fn)
    stats["new_images_to_upload"] = len(new_image_files)
    stats["bmd45_backfill_by_class"] = dict(stats["bmd45_backfill_by_class"])
    stats["base_classes"] = dict(stats["base_classes"])
    stats["base_oversample_copies"] = dict(stats["base_oversample_copies"])

    stats_path = args.out_dir / "v3_2_base_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {base_tar} ({base_tar.stat().st_size / 1e6:.2f} MB)")
    print(f"Wrote {new_imgs_tar} ({new_imgs_tar.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
