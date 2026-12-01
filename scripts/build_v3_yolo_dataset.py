"""Build leak-free YOLO label archives for v3 training (pair-agree and 2-of-3 consensus)."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_3model_consensus import CLASSES, box_iou, load_preds, match_consensus_image

CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def pair_agree(ba: list[dict[str, Any]], bb: list[dict[str, Any]], iou_thr: float = 0.5) -> list[dict[str, Any]]:
    """Return averaged boxes where both detectors agree on class and IoU >= iou_thr."""
    used: set[int] = set()
    out: list[dict[str, Any]] = []
    for a in sorted(ba, key=lambda x: -float(x.get("conf", 0.0))):
        best_j, best_i = -1, 0.0
        for j, b in enumerate(bb):
            if j in used or b["label"] != a["label"]:
                continue
            v = box_iou(a["xyxy"], b["xyxy"])
            if v >= iou_thr and v > best_i:
                best_i, best_j = v, j
        if best_j >= 0:
            used.add(best_j)
            b = bb[best_j]
            out.append({
                "label": a["label"],
                "xyxy": [0.5 * (a["xyxy"][k] + b["xyxy"][k]) for k in range(4)],
            })
    return out


def to_yolo_lines(boxes: list[dict[str, Any]], w: int, h: int) -> str:
    """Convert xyxy pixel boxes to normalized YOLO label lines."""
    if w <= 0 or h <= 0:
        return ""
    lines: list[str] = []
    for b in boxes:
        cid = CLASS_TO_ID.get(b["label"])
        if cid is None:
            continue
        x1, y1, x2, y2 = b["xyxy"]
        x1 = max(0.0, min(float(w), x1))
        x2 = max(0.0, min(float(w), x2))
        y1 = max(0.0, min(float(h), y1))
        y2 = max(0.0, min(float(h), y2))
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        if bw <= 1e-4 or bh <= 1e-4:
            continue
        xc = ((x1 + x2) * 0.5) / w
        yc = ((y1 + y2) * 0.5) / h
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return ("\n".join(lines) + "\n") if lines else ""


def add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mode = 0o644
    tf.addfile(ti, io.BytesIO(data))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/home/ubuntu/label10k_work"))
    ap.add_argument("--v2-zip", type=Path, default=Path("/home/ubuntu/colab_v2_work/demo_ds_curated_v2-3789.zip"))
    ap.add_argument("--val-atsc-list", type=Path, default=Path("/home/ubuntu/Dataset/metadata/val_atsc_filenames.txt"))
    ap.add_argument("--bmd-coco", type=Path, default=Path("/home/ubuntu/Dataset/metadata/v3_bmd45_annotations.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("/home/ubuntu/label10k_work/datasets"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((args.work_dir / "dataset_index.json").read_text(encoding="utf-8"))
    v2_splits: dict[str, str] = idx["v2_splits"]
    v2_train = sorted(fn for fn, sp in v2_splits.items() if sp == "train")
    v2_val = sorted(fn for fn, sp in v2_splits.items() if sp == "val")
    v3_names = sorted(idx["v3_names"])

    # Strict leakage verification
    atsc = {ln.strip() for ln in args.val_atsc_list.read_text(encoding="utf-8").splitlines() if ln.strip()}
    blocked_tokens = ("pasteur", "jackson_junction")
    assert not (set(v2_train) & set(v2_val)), "Train/val overlap detected"
    assert not (set(v3_names) & set(v2_val)), "v3/val overlap detected"
    assert not (set(v3_names) & atsc), "v3/val_atsc overlap detected"
    for fn in v3_names:
        low = fn.lower()
        assert not any(tok in low for tok in blocked_tokens), f"Blocked camera leaked into v3 train: {fn}"

    p_f = load_preds(args.work_dir / "final_pt_10k.jsonl")
    p_v = load_preds(args.work_dir / "yolo11m_v2_10k.jsonl")
    p_l = load_preds(args.work_dir / "locateanything_10k.jsonl")

    zf = zipfile.ZipFile(args.v2_zip)

    from collections import defaultdict
    bmd_gt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if args.bmd_coco.exists():
        bd = json.loads(args.bmd_coco.read_text(encoding="utf-8"))
        id_to_fn = {im["id"]: im["file_name"] for im in bd["images"]}
        cats = {c["id"]: c["name"] for c in bd["categories"]}
        for a in bd["annotations"]:
            x, y, bw, bh = a["bbox"]
            bmd_gt[id_to_fn[a["image_id"]]].append({
                "label": cats[a["category_id"]],
                "xyxy": [x, y, x + bw, y + bh],
            })

    stats = {
        "v2_train_images": len(v2_train),
        "v2_val_images": len(v2_val),
        "v3_total_images": len(v3_names),
        "pair_agree": {"v3_positive": 0, "v3_empty_bg": 0, "v3_skipped_ambiguous": 0, "v3_boxes": 0, "v3_classes": Counter()},
        "consensus_2of3": {"v3_positive": 0, "v3_empty_bg": 0, "v3_skipped_ambiguous": 0, "v3_boxes": 0, "v3_classes": Counter()},
        "v3_1_clean_gt": {"bmd45_gt": 0, "v3_2of3_positive": 0, "v3_empty_bg": 0, "v3_skipped_ambiguous": 0, "v3_boxes": 0, "v3_classes": Counter(), "oversample_copies": {}},
    }

    pair_tar = args.out_dir / "v3_pair_labels.tar.gz"
    c2_tar = args.out_dir / "v3_2of3_labels.tar.gz"
    v31_tar = args.out_dir / "v3_1_clean_labels.tar.gz"

    with tarfile.open(pair_tar, "w:gz") as tf_pair, tarfile.open(c2_tar, "w:gz") as tf_c2, tarfile.open(v31_tar, "w:gz") as tf_v31:
        train_pair_list: list[str] = []
        train_c2_list: list[str] = []
        train_v31_base: list[dict[str, Any]] = []

        # Include v2_train original GT labels
        for fn in v2_train:
            lbl_arc = f"demo_ds_curated_v2/dataset/labels/train/{Path(fn).stem}.txt"
            data = zf.read(lbl_arc)
            out_lbl = f"labels/train/{Path(fn).stem}.txt"
            add_bytes(tf_pair, out_lbl, data)
            add_bytes(tf_c2, out_lbl, data)
            add_bytes(tf_v31, out_lbl, data)
            rel_img = f"./images/train/{fn}"
            train_pair_list.append(rel_img)
            train_c2_list.append(rel_img)
            train_v31_base.append({"file_name": fn, "stem": Path(fn).stem, "copies": 2, "group": "v2_train"})

        # Include v3 pseudo-labels cleanly
        for fn in v3_names:
            rf, rv, rl = p_f[fn], p_v[fn], p_l[fn]
            w = int(rf["w"] or rv["w"] or rl["w"])
            h = int(rf["h"] or rv["h"] or rl["h"])
            bf, bv, bl_raw = rf["boxes"], rv["boxes"], rl["boxes"]
            lw, lh = rl["w"] or w, rl["h"] or h
            if lw and lh and (lw != w or lh != h):
                sx, sy = w / float(lw), h / float(lh)
                bl = [
                    {**b, "xyxy": [b["xyxy"][0] * sx, b["xyxy"][1] * sy, b["xyxy"][2] * sx, b["xyxy"][3] * sy]}
                    for b in bl_raw
                ]
            else:
                bl = bl_raw

            pa = pair_agree(bf, bv)
            c2 = match_consensus_image(bf, bv, bl)["consensus_2plus"]

            # Pair-agree split
            if pa:
                txt = to_yolo_lines(pa, w, h)
                add_bytes(tf_pair, f"labels/train/{Path(fn).stem}.txt", txt.encode("utf-8"))
                train_pair_list.append(f"./images/train/{fn}")
                stats["pair_agree"]["v3_positive"] += 1
                stats["pair_agree"]["v3_boxes"] += len(pa)
                for b in pa:
                    stats["pair_agree"]["v3_classes"][b["label"]] += 1
            elif len(bf) == 0 and len(bv) == 0:
                add_bytes(tf_pair, f"labels/train/{Path(fn).stem}.txt", b"")
                train_pair_list.append(f"./images/train/{fn}")
                stats["pair_agree"]["v3_empty_bg"] += 1
            else:
                stats["pair_agree"]["v3_skipped_ambiguous"] += 1

            # Consensus 2/3 split
            if c2:
                txt2 = to_yolo_lines(c2, w, h)
                add_bytes(tf_c2, f"labels/train/{Path(fn).stem}.txt", txt2.encode("utf-8"))
                train_c2_list.append(f"./images/train/{fn}")
                stats["consensus_2of3"]["v3_positive"] += 1
                stats["consensus_2of3"]["v3_boxes"] += len(c2)
                for b in c2:
                    stats["consensus_2of3"]["v3_classes"][b["label"]] += 1
            elif len(bf) == 0 and len(bv) == 0 and len(bl) == 0:
                add_bytes(tf_c2, f"labels/train/{Path(fn).stem}.txt", b"")
                train_c2_list.append(f"./images/train/{fn}")
                stats["consensus_2of3"]["v3_empty_bg"] += 1
            else:
                stats["consensus_2of3"]["v3_skipped_ambiguous"] += 1

            # v3.1 clean GT (BMD-45 COCO GT) + Consensus 2/3 strictly for unlabeled CCTV/video + domain weights
            if fn.startswith("bmd45_") and fn in bmd_gt:
                gt_boxes = bmd_gt[fn]
                txt31 = to_yolo_lines(gt_boxes, w, h)
                add_bytes(tf_v31, f"labels/train/{Path(fn).stem}.txt", txt31.encode("utf-8"))
                train_v31_base.append({"file_name": fn, "stem": Path(fn).stem, "copies": 1, "group": "v3_bmd45_gt"})
                stats["v3_1_clean_gt"]["bmd45_gt"] += 1
                stats["v3_1_clean_gt"]["v3_boxes"] += len(gt_boxes)
                for b in gt_boxes:
                    stats["v3_1_clean_gt"]["v3_classes"][b["label"]] += 1
            else:
                grp = "v3_id_cctv" if fn.startswith("id_") else ("v3_wikimedia" if fn.startswith("vid_wm_") else "v3_us_dot")
                copies = 3 if grp == "v3_id_cctv" else (2 if grp == "v3_wikimedia" else 1)
                if c2:
                    txt31 = to_yolo_lines(c2, w, h)
                    add_bytes(tf_v31, f"labels/train/{Path(fn).stem}.txt", txt31.encode("utf-8"))
                    train_v31_base.append({"file_name": fn, "stem": Path(fn).stem, "copies": copies, "group": grp})
                    stats["v3_1_clean_gt"]["v3_2of3_positive"] += 1
                    stats["v3_1_clean_gt"]["v3_boxes"] += len(c2)
                    for b in c2:
                        stats["v3_1_clean_gt"]["v3_classes"][b["label"]] += 1
                elif len(bf) == 0 and len(bv) == 0 and len(bl) == 0:
                    add_bytes(tf_v31, f"labels/train/{Path(fn).stem}.txt", b"")
                    train_v31_base.append({"file_name": fn, "stem": Path(fn).stem, "copies": copies, "group": grp})
                    stats["v3_1_clean_gt"]["v3_empty_bg"] += 1
                else:
                    stats["v3_1_clean_gt"]["v3_skipped_ambiguous"] += 1

        add_bytes(tf_pair, "train.txt", ("\n".join(train_pair_list) + "\n").encode("utf-8"))
        add_bytes(tf_c2, "train.txt", ("\n".join(train_c2_list) + "\n").encode("utf-8"))
        add_bytes(tf_v31, "oversample_plan.json", json.dumps(train_v31_base).encode("utf-8"))

    for key in ("pair_agree", "consensus_2of3", "v3_1_clean_gt"):
        stats[key]["v3_classes"] = dict(stats[key]["v3_classes"])
    stats["pair_agree"]["total_train_images"] = len(v2_train) + stats["pair_agree"]["v3_positive"] + stats["pair_agree"]["v3_empty_bg"]
    stats["consensus_2of3"]["total_train_images"] = len(v2_train) + stats["consensus_2of3"]["v3_positive"] + stats["consensus_2of3"]["v3_empty_bg"]
    stats["v3_1_clean_gt"]["unique_train_images"] = len(train_v31_base)
    grp_copies = Counter()
    for row in train_v31_base:
        grp_copies[row["group"]] += row["copies"]
    stats["v3_1_clean_gt"]["oversample_copies"] = dict(grp_copies)
    stats["v3_1_clean_gt"]["effective_samples_per_epoch"] = sum(grp_copies.values())

    stats_path = args.out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {pair_tar} ({pair_tar.stat().st_size / 1e6:.2f} MB)")
    print(f"Wrote {c2_tar} ({c2_tar.stat().st_size / 1e6:.2f} MB)")
    print(f"Wrote {v31_tar} ({v31_tar.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
