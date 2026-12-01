"""Shared quality filtering, deduplication, and dataset manifest utilities."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = REPO_ROOT / "images"
METADATA_DIR = REPO_ROOT / "metadata"

# Camera tokens from metadata/val_atsc_filenames.txt that must never be collected
# into new training data to guarantee zero validation camera leakage.
VAL_ATSC_BLOCK_TOKENS = (
    "jackson_junction",
    "jackson junction",
    "pasteur",
    "ycd_bh9um0m",
    "311",
    "milo",
    "316",
    "kalibanteng",
    "327",
    "jrakah",
    "333",
    "tugumuda",
    "tugu muda",
    "349",
    "361",
    "srondol",
    "362",
    "sukun",
    "3636",
    "4145",
    "7860",
    "8887",
    "gajahmada",
    "gajah mada",
)

NON_ROAD_CAMERA_TOKENS = (
    "gerbang masuk",
    "lobby",
    "kantor",
    "ruang",
    "pendopo",
    "aula",
    "halaman",
    "indoor",
    "koridor",
    "parkir motor",
    "parkir mobil",
    "dalam gedung",
)


def is_blocked_val_camera(name: str, city: str = "") -> bool:
    """Return True if camera name/city overlaps with unseen ATSC validation cameras."""
    norm = re.sub(r"[\s\-_/]+", " ", f"{city} {name}".lower()).strip()
    if any(tok in norm for tok in ("jackson junction", "pasteur", "ycd bh9um0m")):
        return True
    if "semarang" in norm or "semar" in norm:
        for tok in VAL_ATSC_BLOCK_TOKENS:
            clean_tok = tok.replace("_", " ")
            if re.search(rf"(?:^|\b){re.escape(clean_tok)}(?:\b|$)", norm):
                return True
    return False


def is_non_road_camera(name: str) -> bool:
    """Return True for obvious indoor/building-gate cameras rather than road traffic."""
    low = name.lower()
    return any(tok in low for tok in NON_ROAD_CAMERA_TOKENS)


def sanitize_slug(text: str, max_len: int = 48) -> str:
    """Convert arbitrary camera/source label into a safe filename slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return (slug[:max_len].strip("_")) or "cam"


def compute_dhash(bgr_img: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def hamming_distance(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (a ^ b).bit_count()


def frame_motion_score(bgr_a: np.ndarray, bgr_b: np.ndarray) -> float:
    """Return mean normalized pixel difference in the central road ROI (0..255)."""
    h, w = bgr_a.shape[:2]
    if bgr_b.shape[:2] != (h, w):
        bgr_b = cv2.resize(bgr_b, (w, h), interpolation=cv2.INTER_AREA)
    y0, y1 = int(h * 0.14), int(h * 0.86)
    x0, x1 = int(w * 0.05), int(w * 0.95)
    ga = cv2.cvtColor(bgr_a[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(bgr_b[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(np.mean(np.abs(ga.astype(np.float32) - gb.astype(np.float32))))


@dataclass
class QualityResult:
    ok: bool
    reason: str
    width: int = 0
    height: int = 0
    roi_mean: float = 0.0
    roi_std: float = 0.0
    roi_lap: float = 0.0
    roi_grad: float = 0.0


def check_image_quality(
    bgr_img: np.ndarray | None,
    min_width: int = 480,
    min_height: int = 320,
    min_roi_mean: float = 15.0,
    max_roi_mean: float = 240.0,
    min_roi_std: float = 13.0,
    min_roi_grad: float = 13.0,
    min_roi_lap: float = 55.0,
) -> QualityResult:
    """Reject corrupt, low-res, black/dead, saturated, or fog/rain-blurred frames."""
    if bgr_img is None or bgr_img.ndim != 3 or bgr_img.shape[2] != 3:
        return QualityResult(False, "invalid_image")

    h, w = bgr_img.shape[:2]
    if w < min_width or h < min_height:
        return QualityResult(False, f"too_small:{w}x{h}", w, h)

    aspect = w / float(h)
    if aspect < 0.5 or aspect > 2.6:
        return QualityResult(False, f"bad_aspect:{aspect:.2f}", w, h)

    # Crop outer OSD timestamp/banner regions before measuring scene sharpness/contrast.
    roi = bgr_img[int(h * 0.14) : int(h * 0.86), int(w * 0.05) : int(w * 0.95)]
    if roi.size == 0:
        return QualityResult(False, "empty_roi", w, h)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_mean = float(gray.mean())
    roi_std = float(gray.std())
    if roi_mean < min_roi_mean:
        return QualityResult(False, f"too_dark:{roi_mean:.1f}", w, h, roi_mean, roi_std)
    if roi_mean > max_roi_mean:
        return QualityResult(False, f"overexposed:{roi_mean:.1f}", w, h, roi_mean, roi_std)
    if roi_std < min_roi_std:
        return QualityResult(False, f"low_contrast:{roi_std:.1f}", w, h, roi_mean, roi_std)

    near_black = float((gray < 10).mean())
    if near_black > 0.88:
        return QualityResult(False, f"mostly_black:{near_black:.2f}", w, h, roi_mean, roi_std)

    roi_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    roi_grad = float(np.sqrt(gx * gx + gy * gy).mean())

    if roi_grad < min_roi_grad:
        return QualityResult(False, f"blur_or_fog:{roi_grad:.1f}", w, h, roi_mean, roi_std, roi_lap, roi_grad)
    if roi_lap < min_roi_lap:
        return QualityResult(False, f"low_laplacian:{roi_lap:.1f}", w, h, roi_mean, roi_std, roi_lap, roi_grad)

    return QualityResult(True, "ok", w, h, roi_mean, roi_std, roi_lap, roi_grad)


def resize_max_dim(bgr_img: np.ndarray, max_dim: int = 1280) -> np.ndarray:
    """Downscale image preserving aspect ratio when max(w, h) exceeds max_dim."""
    h, w = bgr_img.shape[:2]
    m = max(w, h)
    if m <= max_dim:
        return bgr_img
    scale = max_dim / float(m)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    return cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


@dataclass
class DatasetRegistry:
    """Thread-safe deduplication and manifest writer for newly collected images."""

    images_dir: Path = IMAGES_DIR
    metadata_dir: Path = METADATA_DIR
    manifest_csv: Path = METADATA_DIR / "v3_collected_manifest.csv"
    seen_md5s: set[str] = field(default_factory=set)
    seen_filenames: set[str] = field(default_factory=set)
    global_hashes: list[int] = field(default_factory=list)
    camera_hashes: dict[str, list[int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing()

    def _load_existing(self) -> None:
        for mf_name in ("md5_manifest.txt", "v3_md5_manifest.txt"):
            manifest_path = self.metadata_dir / mf_name
            if manifest_path.exists():
                with open(manifest_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            self.seen_md5s.add(parts[0])
                        if len(parts) >= 3:
                            self.seen_filenames.add(parts[-1])

        for txt in ("train_filenames.txt", "val_filenames.txt", "val_atsc_filenames.txt"):
            p = self.metadata_dir / txt
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        name = line.strip()
                        if name:
                            self.seen_filenames.add(name)

        # Also hash existing images in images_dir so we never duplicate raw repo images.
        if self.images_dir.exists():
            for p in self.images_dir.iterdir():
                if not p.is_file():
                    continue
                self.seen_filenames.add(p.name)
                h = hashlib.md5()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""):
                        h.update(chunk)
                self.seen_md5s.add(h.hexdigest())

        if self.manifest_csv.exists():
            with open(self.manifest_csv, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fn = row.get("filename", "")
                    md5 = row.get("md5", "")
                    cam = row.get("camera_key", "")
                    dh_hex = row.get("dhash", "")
                    if fn:
                        self.seen_filenames.add(fn)
                    if md5:
                        self.seen_md5s.add(md5)
                    if dh_hex:
                        dh = int(dh_hex, 16)
                        self.global_hashes.append(dh)
                        if cam:
                            self.camera_hashes.setdefault(cam, []).append(dh)
        else:
            with open(self.manifest_csv, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "filename",
                        "source",
                        "camera_key",
                        "city_region",
                        "width",
                        "height",
                        "md5",
                        "dhash",
                        "lighting",
                        "source_url",
                    ]
                )

    def count_collected(self) -> int:
        with self._lock:
            return len(self.global_hashes)

    def try_save(
        self,
        bgr_img: np.ndarray,
        filename: str,
        source: str,
        camera_key: str,
        city_region: str,
        source_url: str = "",
        max_dim: int = 1280,
        jpeg_quality: int = 85,
        min_width: int = 480,
        min_height: int = 320,
        global_min_hamming: int = 4,
        camera_min_hamming: int = 8,
    ) -> tuple[bool, str]:
        """Validate quality, check val camera exclusion, MD5 & perceptual dHash dedup, and save JPEG."""
        if is_blocked_val_camera(f"{filename} {camera_key} {source_url}", city_region):
            return False, "blocked_val_camera"

        q = check_image_quality(bgr_img, min_width=min_width, min_height=min_height)
        if not q.ok:
            return False, q.reason

        out_img = resize_max_dim(bgr_img, max_dim=max_dim)
        dhash_val = compute_dhash(out_img)
        ok_enc, buf = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok_enc:
            return False, "jpeg_encode_failed"

        jpg_bytes = buf.tobytes()
        md5_hex = hashlib.md5(jpg_bytes).hexdigest()
        lighting = "night_or_dark" if q.roi_mean < 75.0 else "day_or_lit"
        h, w = out_img.shape[:2]

        with self._lock:
            if filename in self.seen_filenames or (self.images_dir / filename).exists():
                return False, "duplicate_filename"
            if md5_hex in self.seen_md5s:
                return False, "duplicate_md5"

            cam_list = self.camera_hashes.get(camera_key, [])
            for prev_h in cam_list:
                if hamming_distance(dhash_val, prev_h) < camera_min_hamming:
                    return False, "near_duplicate_camera"

            # Global near-duplicate check against recent + all hashes (fast bitwise xor).
            for prev_h in self.global_hashes:
                if hamming_distance(dhash_val, prev_h) < global_min_hamming:
                    return False, "near_duplicate_global"

            out_path = self.images_dir / filename
            with open(out_path, "wb") as f:
                f.write(jpg_bytes)

            self.seen_filenames.add(filename)
            self.seen_md5s.add(md5_hex)
            self.global_hashes.append(dhash_val)
            self.camera_hashes.setdefault(camera_key, []).append(dhash_val)

            with open(self.manifest_csv, "a", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        filename,
                        source,
                        camera_key,
                        city_region,
                        w,
                        h,
                        md5_hex,
                        f"{dhash_val:016x}",
                        lighting,
                        source_url,
                    ]
                )

        return True, "saved"


def grab_stream_frames_ffmpeg(
    url: str,
    tmp_prefix: str,
    duration_sec: int = 6,
    fps: float = 0.5,
    extra_headers: str | None = None,
    timeout_sec: int = 18,
) -> list[np.ndarray]:
    """Capture a short snippet from a live HLS/FLV stream via ffmpeg and return BGR frames."""
    pattern = f"{tmp_prefix}_%02d.jpg"
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if extra_headers:
        cmd.extend(["-headers", extra_headers])
    if url.startswith("http"):
        cmd.extend(["-rw_timeout", "7000000"])
    cmd.extend(["-t", str(duration_sec), "-i", url, "-vf", f"fps={fps}", "-q:v", "2", pattern])

    frames: list[np.ndarray] = []
    try:
        subprocess.run(cmd, capture_output=True, timeout=timeout_sec, check=False)
        idx = 1
        while True:
            p = Path(f"{tmp_prefix}_{idx:02d}.jpg")
            if not p.exists():
                break
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(img)
            try:
                p.unlink()
            except OSError:
                pass
            idx += 1
    except (subprocess.TimeoutExpired, OSError):
        for leftover in Path(tmp_prefix).parent.glob(f"{Path(tmp_prefix).name}_*.jpg"):
            try:
                leftover.unlink()
            except OSError:
                pass
    return frames
