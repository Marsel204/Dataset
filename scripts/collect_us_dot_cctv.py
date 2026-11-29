"""Collect live daytime HD traffic CCTV frames from Caltrans and Iowa DOT."""

from __future__ import annotations

import argparse
import concurrent.futures
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests

from quality_dedup import (
    DatasetRegistry,
    frame_motion_score,
    grab_stream_frames_ffmpeg,
    sanitize_slug,
)

UA = {"User-Agent": "Mozilla/5.0 (compatible; TrafficDatasetCollector/1.0)"}


@dataclass(frozen=True)
class DotCamera:
    source: str
    region: str
    cam_id: str
    name: str
    stream_url: str | None = None
    image_url: str | None = None


def discover_caltrans(districts: tuple[int, ...] = (10, 11, 12)) -> list[DotCamera]:
    cams: list[DotCamera] = []
    for d in districts:
        url = f"https://cwwp2.dot.ca.gov/data/d{d}/cctv/cctvStatusD{d}.json"
        try:
            r = requests.get(url, timeout=15, headers=UA)
            if not r.ok:
                continue
            for item in r.json().get("data", []):
                c = item.get("cctv", {})
                if c.get("inService") != "true":
                    continue
                stream = (c.get("imageData", {}).get("streamingVideoURL") or "").strip()
                if not stream:
                    continue
                loc = c.get("location", {})
                name = (loc.get("locationName") or f"d{d}_{c.get('index', '')}").strip()
                cid = f"ct_d{d}_{sanitize_slug(str(c.get('index', name)), 24)}"
                cams.append(DotCamera("us_caltrans_hls", f"California-D{d}", cid, name, stream_url=stream))
        except Exception as exc:
            print(f"[caltrans d{d}] discovery error: {exc}")
    return cams


def discover_iowa_dot() -> list[DotCamera]:
    cams: list[DotCamera] = []
    url = (
        "https://services.arcgis.com/8lRhdTsQyJpO52F1/arcgis/rest/services/"
        "Traffic_Cameras_View/FeatureServer/0/query?where=1%3D1&outFields=*&f=json&resultRecordCount=1500"
    )
    try:
        r = requests.get(url, timeout=20, headers=UA)
        r.raise_for_status()
        for feat in r.json().get("features", []):
            a = feat.get("attributes", {})
            img_u = (a.get("ImageURL") or "").strip() or None
            vid_u = (a.get("VideoURL") or "").strip() or None
            if not img_u and not vid_u:
                continue
            desc = (a.get("Desc_") or a.get("device_id") or "iowa").strip()
            did = sanitize_slug(str(a.get("device_id") or feat.get("id") or desc), 28)
            cams.append(
                DotCamera(
                    "us_iowa_dot",
                    "Iowa-DOT",
                    f"ia_{did}",
                    desc,
                    stream_url=vid_u,
                    image_url=img_u,
                )
            )
    except Exception as exc:
        print(f"[iowa] discovery error: {exc}")
    return cams


def collect_dot_camera(
    cam: DotCamera,
    registry: DatasetRegistry,
    round_idx: int,
    tmp_dir: Path,
    max_per_cam: int = 2,
) -> tuple[int, dict[str, int]]:
    stats: dict[str, int] = {}
    frames: list[np.ndarray] = []

    if cam.stream_url:
        prefix = str(tmp_dir / f"{cam.cam_id}_{uuid.uuid4().hex[:8]}")
        frames = grab_stream_frames_ffmpeg(
            cam.stream_url,
            prefix,
            duration_sec=8,
            fps=0.25,
            timeout_sec=18,
        )

    if not frames and cam.image_url:
        try:
            r = requests.get(cam.image_url, timeout=10, headers=UA)
            if r.ok and len(r.content) > 5000:
                arr = np.frombuffer(r.content, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    frames = [img]
        except Exception:
            pass

    saved = 0
    prev_kept = None
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    slug = sanitize_slug(cam.name, 32)
    src_url = cam.stream_url or cam.image_url or ""

    for idx, frame in enumerate(frames):
        if saved >= max_per_cam:
            break
        if prev_kept is not None and frame_motion_score(prev_kept, frame) < 2.0:
            stats["static_frame"] = stats.get("static_frame", 0) + 1
            continue
        fname = f"{cam.source}_{cam.cam_id}_{slug}_r{round_idx}_f{idx}_{stamp}.jpg"
        ok, reason = registry.try_save(
            frame,
            filename=fname,
            source=cam.source,
            camera_key=f"{cam.source}:{cam.cam_id}",
            city_region=cam.region,
            source_url=src_url,
            min_width=640,
            min_height=360,
            camera_min_hamming=7,
        )
        stats[reason] = stats.get(reason, 0) + 1
        if ok:
            saved += 1
            prev_kept = frame
    return saved, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect daytime HD US DOT CCTV frames.")
    parser.add_argument("--target", type=int, default=1600, help="Target new images from US DOT cameras.")
    parser.add_argument("--rounds", type=int, default=3, help="Sweep rounds across cameras.")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent workers.")
    args = parser.parse_args()

    registry = DatasetRegistry()
    tmp_dir = Path("/tmp/collect_us_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    caltrans_cams = discover_caltrans((10, 11, 12))
    iowa_cams = discover_iowa_dot()
    cams = caltrans_cams + iowa_cams
    print(f"Discovered {len(caltrans_cams)} Caltrans + {len(iowa_cams)} Iowa DOT = {len(cams)} cameras.")

    total_saved = 0
    dead_cams: set[str] = set()

    for r_idx in range(1, args.rounds + 1):
        if total_saved >= args.target:
            break
        active = [c for c in cams if c.cam_id not in dead_cams]
        print(f"[Round {r_idx}/{args.rounds}] Polling {len(active)} cameras (saved: {total_saved})...")
        round_saved = 0
        agg_stats: dict[str, int] = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(collect_dot_camera, cam, registry, r_idx, tmp_dir): cam
                for cam in active
            }
            for fut in concurrent.futures.as_completed(futs):
                cam = futs[fut]
                try:
                    n_saved, st = fut.result()
                    round_saved += n_saved
                    total_saved += n_saved
                    if not st and r_idx == 1:
                        dead_cams.add(cam.cam_id)
                    for k, v in st.items():
                        agg_stats[k] = agg_stats.get(k, 0) + v
                except Exception as exc:
                    agg_stats[f"err:{type(exc).__name__}"] = agg_stats.get(f"err:{type(exc).__name__}", 0) + 1

        print(f"  Round {r_idx} saved {round_saved} images | stats={agg_stats}")
        if total_saved >= args.target or r_idx == args.rounds:
            break
        time.sleep(15)

    print(f"Finished US DOT CCTV collection: +{total_saved} images.")


if __name__ == "__main__":
    main()
