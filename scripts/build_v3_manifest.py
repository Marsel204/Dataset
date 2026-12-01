"""Verify hygiene, deduplication, and build v3 dataset collection manifests."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image

from quality_dedup import IMAGES_DIR, METADATA_DIR, is_blocked_val_camera


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_image_decode(path: Path) -> tuple[int, int]:
    """Verify image structure and force full pixel decode so truncated JPEGs fail."""
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        im.load()
        return im.size


def atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp_path, path)


def main() -> None:
    manifest_csv = METADATA_DIR / "v3_collected_manifest.csv"
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Missing {manifest_csv}")

    v2_md5s: set[str] = set()
    v2_names: set[str] = set()
    v2_manifest = METADATA_DIR / "md5_manifest.txt"
    if v2_manifest.exists():
        with open(v2_manifest, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    v2_md5s.add(parts[0])
                if len(parts) >= 3:
                    v2_names.add(parts[-1])

    val_atsc_names: set[str] = set()
    val_atsc_file = METADATA_DIR / "val_atsc_filenames.txt"
    if val_atsc_file.exists():
        with open(val_atsc_file, "r", encoding="utf-8") as f:
            val_atsc_names = {l.strip() for l in f if l.strip()}

    rows: list[dict[str, str]] = []
    with open(manifest_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    corrupt_files: list[str] = []
    md5_collisions_v2: list[str] = []
    md5_collisions_self: list[str] = []
    val_leakage: list[str] = []
    seen_new_md5s: set[str] = set()
    actual_dims: dict[str, tuple[int, int]] = {}

    by_source: Counter[str] = Counter()
    by_region: Counter[str] = Counter()
    by_lighting: Counter[str] = Counter()
    bmd_manifest_names: set[str] = set()
    md5_lines: list[str] = []
    new_filenames: list[str] = []
    total_bytes = 0

    for row in rows:
        fn = row["filename"]
        src = row["source"]
        region = row["city_region"]
        lighting = row["lighting"]
        cam_key = row.get("camera_key", "")
        src_url = row.get("source_url", "")
        p = IMAGES_DIR / fn

        if not p.exists():
            corrupt_files.append(f"missing:{fn}")
            continue

        if (
            fn in v2_names
            or fn in val_atsc_names
            or is_blocked_val_camera(f"{fn} {cam_key} {src_url}", region)
        ):
            val_leakage.append(fn)

        try:
            actual_dims[fn] = verify_image_decode(p)
        except Exception:
            corrupt_files.append(f"corrupt:{fn}")
            continue

        actual_md5 = md5_file(p)
        if actual_md5 in v2_md5s:
            md5_collisions_v2.append(fn)
        if actual_md5 in seen_new_md5s:
            md5_collisions_self.append(fn)
        seen_new_md5s.add(actual_md5)

        total_bytes += p.stat().st_size
        by_source[src] += 1
        by_region[region] += 1
        by_lighting[lighting] += 1
        if src == "bmd45_cctv":
            bmd_manifest_names.add(fn)
        md5_lines.append(f"{actual_md5}  new_v3  {fn}")
        new_filenames.append(fn)

    bmd_dim_mismatches: list[str] = []
    bmd_missing_coco: list[str] = []
    bmd_ann_stats = {}
    bmd_ann_path = METADATA_DIR / "v3_bmd45_annotations.json"
    if bmd_ann_path.exists():
        with open(bmd_ann_path, "r", encoding="utf-8") as f:
            bd = json.load(f)
        bmd_coco_names: set[str] = set()
        for im in bd.get("images", []):
            fn = im["file_name"]
            bmd_coco_names.add(fn)
            if fn not in actual_dims:
                bmd_dim_mismatches.append(f"missing_from_manifest:{fn}")
            elif (im["width"], im["height"]) != actual_dims[fn]:
                bmd_dim_mismatches.append(f"dim_mismatch:{fn}:{im['width']}x{im['height']}!={actual_dims[fn]}")
        bmd_missing_coco = sorted(bmd_manifest_names - bmd_coco_names)
        cats = {c["id"]: c["name"] for c in bd.get("categories", [])}
        box_counts = Counter(cats[a["category_id"]] for a in bd.get("annotations", []))
        bmd_ann_stats = {
            "images": len(bd.get("images", [])),
            "total_boxes": len(bd.get("annotations", [])),
            "boxes_per_class": dict(box_counts),
        }
    elif bmd_manifest_names:
        bmd_missing_coco = sorted(bmd_manifest_names)

    v2_count = len(v2_md5s)
    new_count = len(new_filenames)
    curated_total = v2_count + new_count
    repo_images_total = len(list(IMAGES_DIR.glob("*.jpg")))

    # Enforce all hygiene and count gates before publishing any manifest/report outputs.
    failures: list[str] = []
    if corrupt_files:
        failures.append(f"Corrupt/missing files ({len(corrupt_files)}): {corrupt_files[:5]}")
    if md5_collisions_v2:
        failures.append(f"v2 MD5 overlap ({len(md5_collisions_v2)}): {md5_collisions_v2[:5]}")
    if md5_collisions_self:
        failures.append(f"Self MD5 duplicates ({len(md5_collisions_self)}): {md5_collisions_self[:5]}")
    if val_leakage:
        failures.append(f"Val ATSC leakage ({len(val_leakage)}): {val_leakage[:5]}")
    if bmd_dim_mismatches:
        failures.append(f"BMD-45 COCO dimension mismatches ({len(bmd_dim_mismatches)}): {bmd_dim_mismatches[:5]}")
    if bmd_missing_coco:
        failures.append(f"BMD-45 manifest images missing COCO labels ({len(bmd_missing_coco)}): {bmd_missing_coco[:5]}")
    if curated_total < 10000:
        failures.append(f"Curated total {curated_total} < 10000")
    if failures:
        raise SystemExit("Verification failed:\n  - " + "\n  - ".join(failures))

    report = {
        "v2_curated_images": v2_count,
        "v3_new_collected_images": new_count,
        "v3_curated_total_images": curated_total,
        "repo_images_dir_total": repo_images_total,
        "new_images_size_mb": round(total_bytes / (1024 * 1024), 2),
        "hygiene": {
            "corrupt_or_missing": 0,
            "v2_md5_overlap": 0,
            "self_md5_duplicates": 0,
            "val_atsc_leakage": 0,
            "bmd45_dim_mismatches": 0,
        },
        "breakdown_by_source": dict(by_source.most_common()),
        "breakdown_by_lighting": dict(by_lighting),
        "top_regions": dict(by_region.most_common(25)),
        "bmd45_mapped_annotations": bmd_ann_stats,
    }

    atomic_write_text(
        METADATA_DIR / "v3_new_filenames.txt",
        "".join(f"{fn}\n" for fn in new_filenames),
    )
    v2_prefix = v2_manifest.read_text(encoding="utf-8") if v2_manifest.exists() else ""
    atomic_write_text(
        METADATA_DIR / "v3_md5_manifest.txt",
        v2_prefix + "".join(f"{line}\n" for line in md5_lines),
    )
    atomic_write_text(
        METADATA_DIR / "v3_collection_report.json",
        json.dumps(report, indent=2) + "\n",
    )

    print(json.dumps(report, indent=2))
    print(f"VERIFIED: curated_total={curated_total} (>= 10,000), 0 corrupt, 0 dupes, 0 leakage, 0 dim mismatches.")


if __name__ == "__main__":
    main()
