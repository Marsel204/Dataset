"""Collect curated, annotated elevated-CCTV frames from iisc-aim/BMD-45 (CC-BY-4.0)."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image

from quality_dedup import DatasetRegistry, METADATA_DIR, resize_max_dim

HF_BASE = "https://huggingface.co/datasets/iisc-aim/BMD-45/resolve/main"

# Exact COCO 1-based category IDs matching annotations.json
TARGET_CATEGORIES = [
    {"id": 1, "name": "motorcycle"},
    {"id": 2, "name": "car"},
    {"id": 3, "name": "bus"},
    {"id": 4, "name": "truck"},
]

BMD_TO_TARGET_CLASS: dict[str, int] = {
    "Two-wheeler": 1,  # motorcycle
    "Hatchback": 2,    # car
    "Sedan": 2,
    "SUV": 2,
    "MUV": 2,
    "Van": 2,
    "Bus": 3,          # bus
    "Mini-bus": 3,
    "Tempo-traveller": 3,
    "Truck": 4,        # truck
    "LCV": 4,
}


def fetch_coco_json(split_dir: str, cache_dir: Path) -> dict[str, Any]:
    cache_path = cache_dir / f"bmd45_{split_dir}.json"
    if not cache_path.exists():
        url = f"{HF_BASE}/{split_dir}/_annotations.coco.json"
        print(f"Downloading {url}...")
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(cache_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f)


def select_candidates(coco: dict[str, Any], split_dir: str) -> list[dict[str, Any]]:
    """Filter BMD-45 for zero auto-rickshaws, non-gridlock, and high-ROI bus/truck/moto views."""
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_img[a["image_id"]].append(a)

    tier_bus: list[dict[str, Any]] = []
    tier_truck: list[dict[str, Any]] = []
    tier_mixed: list[dict[str, Any]] = []

    for img in coco.get("images", []):
        w = float(img.get("width") or 1920)
        h = float(img.get("height") or 1080)
        img_area = w * h
        anns = anns_by_img.get(img["id"], [])
        if not (2 <= len(anns) <= 25):
            continue

        raw_names = {cats.get(a["category_id"], "") for a in anns}
        if "Three-wheeler" in raw_names:
            continue

        mapped_boxes: list[dict[str, Any]] = []
        max_area_ratio = 0.0
        has_bus = False
        has_truck = False
        has_moto = False

        for a in anns:
            cname = cats.get(a["category_id"], "")
            tgt_id = BMD_TO_TARGET_CLASS.get(cname)
            if tgt_id is None:
                continue
            bx, by, bw, bh = [float(v) for v in a["bbox"]]
            if bw <= 4 or bh <= 4:
                continue
            ratio = (bw * bh) / img_area
            max_area_ratio = max(max_area_ratio, ratio)
            if tgt_id == 3:
                has_bus = True
            elif tgt_id == 4:
                has_truck = True
            elif tgt_id == 1:
                has_moto = True
            mapped_boxes.append({"category_id": tgt_id, "bbox": [bx, by, bw, bh], "area": bw * bh})

        if len(mapped_boxes) < 2 or max_area_ratio > 0.40:
            continue

        item = {
            "split_dir": split_dir,
            "file_name": img["file_name"],
            "orig_width": int(w),
            "orig_height": int(h),
            "boxes": mapped_boxes,
        }
        if has_bus:
            tier_bus.append(item)
        elif has_truck:
            tier_truck.append(item)
        elif has_moto and len(mapped_boxes) >= 4:
            tier_mixed.append(item)

    return tier_bus + tier_truck + tier_mixed


def candidate_filename(item: dict[str, Any]) -> str:
    split_tag = "tr" if "Train" in item["split_dir"] else "va"
    stem = Path(item["file_name"]).stem
    return f"bmd45_{split_tag}_{stem}.jpg"


def scale_item_boxes(item: dict[str, Any], out_w: int, out_h: int) -> dict[str, Any]:
    sx = out_w / float(item["orig_width"])
    sy = out_h / float(item["orig_height"])
    scaled_boxes = []
    for b in item["boxes"]:
        x, y, bw, bh = b["bbox"]
        scaled_boxes.append(
            {
                "category_id": b["category_id"],
                "bbox": [round(x * sx, 2), round(y * sy, 2), round(bw * sx, 2), round(bh * sy, 2)],
                "area": round(bw * bh * sx * sy, 2),
            }
        )
    return {
        "file_name": candidate_filename(item),
        "width": out_w,
        "height": out_h,
        "boxes": scaled_boxes,
    }


def download_and_save(
    item: dict[str, Any],
    registry: DatasetRegistry,
    session: requests.Session,
) -> tuple[bool, dict[str, Any] | None]:
    split_dir = item["split_dir"]
    rel_path = item["file_name"]
    url = f"{HF_BASE}/{split_dir}/{rel_path}"
    fname = candidate_filename(item)

    try:
        r = session.get(url, timeout=20)
        if not r.ok:
            return False, None
        arr = np.frombuffer(r.content, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return False, None
        # Reject images whose decoded dimensions disagree with source COCO metadata
        # so bounding box coordinates remain strictly aligned.
        if bgr.shape[1] != item["orig_width"] or bgr.shape[0] != item["orig_height"]:
            return False, None
    except Exception:
        return False, None

    ok, _ = registry.try_save(
        bgr,
        filename=fname,
        source="bmd45_cctv",
        camera_key="bmd45",
        city_region="Bengaluru-SafeCity-CCTV",
        source_url=url,
        max_dim=1280,
        jpeg_quality=85,
        min_width=640,
        min_height=360,
        global_min_hamming=5,
        camera_min_hamming=6,
    )
    if not ok:
        return False, None

    out_h, out_w = resize_max_dim(bgr, max_dim=1280).shape[:2]
    return True, scale_item_boxes(item, out_w, out_h)


def backfill_missing_records(
    candidates: list[dict[str, Any]],
    existing_filenames: set[str],
    images_dir: Path,
    allowed_filenames: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Reconstruct COCO records for BMD-45 JPEGs registered in the manifest on an earlier run."""
    backfilled: list[dict[str, Any]] = []
    for item in candidates:
        fname = candidate_filename(item)
        if fname in existing_filenames:
            continue
        if allowed_filenames is not None and fname not in allowed_filenames:
            continue
        p = images_dir / fname
        if not p.exists():
            continue
        with Image.open(p) as im:
            out_w, out_h = im.size
        backfilled.append(scale_item_boxes(item, out_w, out_h))
        existing_filenames.add(fname)
    return backfilled


def load_bmd45_manifest_names(manifest_csv: Path) -> set[str]:
    if not manifest_csv.exists():
        return set()
    with open(manifest_csv, "r", encoding="utf-8", newline="") as f:
        return {
            row["filename"]
            for row in csv.DictReader(f)
            if row.get("source") == "bmd45_cctv" and row.get("filename")
        }


def merge_and_write_coco(
    ann_out: Path,
    new_records: list[dict[str, Any]],
    images_dir: Path,
    candidates: list[dict[str, Any]] | None = None,
    allowed_filenames: set[str] | None = None,
) -> tuple[int, int]:
    """Merge new BMD-45 records with existing COCO entries and backfill registered manifest rows."""
    by_filename: dict[str, dict[str, Any]] = {}
    if ann_out.exists():
        with open(ann_out, "r", encoding="utf-8") as f:
            existing = json.load(f)
        anns_by_img_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for a in existing.get("annotations", []):
            anns_by_img_id[a["image_id"]].append(
                {
                    "category_id": a["category_id"],
                    "bbox": a["bbox"],
                    "area": a["area"],
                }
            )
        for im in existing.get("images", []):
            fn = im["file_name"]
            if (images_dir / fn).exists():
                by_filename[fn] = {
                    "file_name": fn,
                    "width": im["width"],
                    "height": im["height"],
                    "boxes": anns_by_img_id.get(im["id"], []),
                }

    for rec in new_records:
        by_filename[rec["file_name"]] = rec

    if candidates:
        for rec in backfill_missing_records(
            candidates, set(by_filename), images_dir, allowed_filenames=allowed_filenames
        ):
            by_filename[rec["file_name"]] = rec

    coco_images = []
    coco_anns = []
    ann_id = 1
    for img_id, fn in enumerate(sorted(by_filename), 1):
        rec = by_filename[fn]
        coco_images.append(
            {
                "id": img_id,
                "file_name": rec["file_name"],
                "width": rec["width"],
                "height": rec["height"],
            }
        )
        for b in rec["boxes"]:
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": b["category_id"],
                    "bbox": b["bbox"],
                    "area": b["area"],
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    tmp_out = ann_out.with_suffix(".json.tmp")
    with open(tmp_out, "w", encoding="utf-8") as f:
        json.dump(
            {"images": coco_images, "annotations": coco_anns, "categories": TARGET_CATEGORIES},
            f,
        )
    os.replace(tmp_out, ann_out)
    return len(coco_images), len(coco_anns)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect curated BMD-45 Safe City CCTV frames.")
    parser.add_argument("--target", type=int, default=4000, help="Target images from BMD-45.")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent download threads.")
    args = parser.parse_args()

    registry = DatasetRegistry()
    cache_dir = Path("/tmp/bmd45_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_coco = fetch_coco_json("BMD-45-Train", cache_dir)
    val_coco = fetch_coco_json("BMD-45-Val", cache_dir)
    candidates = select_candidates(train_coco, "BMD-45-Train") + select_candidates(val_coco, "BMD-45-Val")
    print(f"Selected {len(candidates)} prioritized BMD-45 candidates (Bus/Truck/Moto, zero rickshaws).")

    saved_records: list[dict[str, Any]] = []
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=args.workers, pool_maxsize=args.workers)
    session.mount("https://", adapter)

    chunk_size = 200
    idx = 0
    while idx < len(candidates) and len(saved_records) < args.target:
        remaining = args.target - len(saved_records)
        batch = candidates[idx : idx + min(chunk_size, remaining)]
        idx += len(batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for ok, rec in ex.map(lambda it: download_and_save(it, registry, session), batch):
                if ok and rec is not None:
                    saved_records.append(rec)
        print(f"  BMD-45 progress: {len(saved_records)}/{args.target} saved (processed {idx})")

    ann_out = METADATA_DIR / "v3_bmd45_annotations.json"
    manifest_bmd_names = load_bmd45_manifest_names(registry.manifest_csv)
    total_imgs, total_anns = merge_and_write_coco(
        ann_out,
        saved_records,
        registry.images_dir,
        candidates=candidates,
        allowed_filenames=manifest_bmd_names,
    )
    print(
        f"Finished BMD-45 collection: +{len(saved_records)} images "
        f"(merged total: {total_imgs} images, {total_anns} boxes) -> {ann_out}"
    )


if __name__ == "__main__":
    main()
