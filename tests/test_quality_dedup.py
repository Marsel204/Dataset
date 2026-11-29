"""Unit tests for quality_dedup filtering, deduplication, and val leakage guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from build_v3_manifest import verify_image_decode
from collect_bmd45 import load_bmd45_manifest_names, merge_and_write_coco
from quality_dedup import (
    DatasetRegistry,
    check_image_quality,
    compute_dhash,
    frame_motion_score,
    hamming_distance,
    is_blocked_val_camera,
    is_non_road_camera,
    resize_max_dim,
)


def make_sharp_synthetic(w: int = 640, h: int = 480) -> np.ndarray:
    rng = np.random.default_rng(7)
    img = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    # Add high-contrast road lines / blocks inside ROI
    img[150:220, 100:260] = (230, 230, 230)
    img[240:340, 320:500] = (30, 30, 30)
    return img


def test_quality_rejects_blank_and_blurry() -> None:
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    assert not check_image_quality(black).ok

    tiny = make_sharp_synthetic(320, 240)
    assert not check_image_quality(tiny, min_width=480, min_height=320).ok

    # Smooth gradient fog-covered lens
    y = np.linspace(100, 160, 480, dtype=np.uint8)[:, None]
    fog = np.repeat(np.repeat(y, 640, axis=1)[:, :, None], 3, axis=2)
    assert not check_image_quality(fog).ok

    sharp = make_sharp_synthetic()
    assert check_image_quality(sharp).ok


def test_dhash_and_motion() -> None:
    a = make_sharp_synthetic()
    b = a.copy()
    assert hamming_distance(compute_dhash(a), compute_dhash(b)) == 0
    assert frame_motion_score(a, b) == 0.0

    b[160:260, 160:320] = 0
    assert frame_motion_score(a, b) > 2.0


def test_val_camera_blocklist() -> None:
    assert is_blocked_val_camera("TUGU MUDA 3", "Semarang")
    assert is_blocked_val_camera("Exit Tol Srondol 361", "Semarang")
    assert is_blocked_val_camera("Pasteur_original", "Bandung")
    assert is_blocked_val_camera("jackson_junction", "")
    assert not is_blocked_val_camera("Kyai Saleh", "Semarang")
    assert not is_blocked_val_camera("Simpang Gedebage", "Bandung")
    assert is_non_road_camera("Gerbang Masuk Kantor")
    assert not is_non_road_camera("Simpang Slamet Riyadi")


def test_registry_dedup(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir()
    reg = DatasetRegistry(
        images_dir=img_dir,
        metadata_dir=meta_dir,
        manifest_csv=meta_dir / "v3_collected_manifest.csv",
    )

    img = make_sharp_synthetic()
    ok1, reason1 = reg.try_save(img, "cam_a_1.jpg", "test", "cam:a", "TestCity")
    assert ok1 and reason1 == "saved"

    # Exact duplicate rejected
    ok2, reason2 = reg.try_save(img, "cam_a_2.jpg", "test", "cam:a", "TestCity")
    assert not ok2 and reason2 in ("duplicate_md5", "near_duplicate_camera")

    # Blocked validation camera rejected inside try_save
    ok_blk, reason_blk = reg.try_save(
        img,
        "vid_wm_pasteur_001.jpg",
        "wikimedia",
        "wm:pasteur",
        "Bandung",
        source_url="https://example.org/pasteur.webm",
    )
    assert not ok_blk and reason_blk == "blocked_val_camera"

    # Resizing preserves aspect ratio
    big = make_sharp_synthetic(1920, 1080)
    resized = resize_max_dim(big, max_dim=1280)
    assert resized.shape[:2] == (720, 1280)


def test_truncated_jpeg_rejected(tmp_path: Path) -> None:
    img = make_sharp_synthetic()
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    trunc = tmp_path / "trunc.jpg"
    trunc.write_bytes(buf.tobytes()[: len(buf) // 2])
    with pytest.raises(Exception):
        verify_image_decode(trunc)


def test_merge_and_write_coco_preserves_existing(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    (img_dir / "a.jpg").write_bytes(b"x")
    ann_out = tmp_path / "coco.json"
    n_imgs, n_anns = merge_and_write_coco(
        ann_out,
        [{"file_name": "a.jpg", "width": 640, "height": 480, "boxes": [{"category_id": 3, "bbox": [1, 2, 3, 4], "area": 12}]}],
        img_dir,
    )
    assert (n_imgs, n_anns) == (1, 1)
    # Rerunning with zero new records keeps existing annotations intact, backfills registered
    # manifest JPEGs, and skips unregistered orphan JPEGs that lack a CSV manifest row.
    ok, buf = cv2.imencode(".jpg", make_sharp_synthetic(640, 480))
    assert ok
    (img_dir / "bmd45_tr_999.jpg").write_bytes(buf.tobytes())
    (img_dir / "bmd45_tr_orphan.jpg").write_bytes(buf.tobytes())
    candidates = [
        {
            "split_dir": "BMD-45-Train",
            "file_name": "images_000/999.png",
            "orig_width": 1280,
            "orig_height": 960,
            "boxes": [{"category_id": 4, "bbox": [100.0, 200.0, 40.0, 80.0], "area": 3200.0}],
        },
        {
            "split_dir": "BMD-45-Train",
            "file_name": "images_000/orphan.png",
            "orig_width": 1280,
            "orig_height": 960,
            "boxes": [{"category_id": 2, "bbox": [10.0, 20.0, 30.0, 40.0], "area": 1200.0}],
        },
    ]
    manifest_csv = tmp_path / "manifest.csv"
    manifest_csv.write_text(
        "filename,source\nbmd45_tr_999.jpg,bmd45_cctv\nother_cam.jpg,us_iowa_dot\n",
        encoding="utf-8",
    )
    allowed = load_bmd45_manifest_names(manifest_csv)
    assert allowed == {"bmd45_tr_999.jpg"}
    n_imgs2, n_anns2 = merge_and_write_coco(
        ann_out,
        [],
        img_dir,
        candidates=candidates,
        allowed_filenames=allowed,
    )
    assert (n_imgs2, n_anns2) == (2, 2)
    data2 = json.loads(ann_out.read_text())
    assert {im["file_name"] for im in data2["images"]} == {"a.jpg", "bmd45_tr_999.jpg"}
    backfilled_ann = [a for a in data2["annotations"] if a["category_id"] == 4][0]
    assert backfilled_ann["bbox"] == [50.0, 100.0, 20.0, 40.0]
