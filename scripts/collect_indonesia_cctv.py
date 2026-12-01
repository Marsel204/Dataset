"""Collect live Indonesian ATCS and toll-road CCTV frames via HLS/FLV streams."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import requests

from quality_dedup import (
    DatasetRegistry,
    frame_motion_score,
    grab_stream_frames_ffmpeg,
    is_blocked_val_camera,
    is_non_road_camera,
    sanitize_slug,
)

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


@dataclass(frozen=True)
class CameraStream:
    source: str
    city: str
    cam_id: str
    name: str
    url: str
    headers: str | None = None


def discover_surakarta() -> list[CameraStream]:
    cams: list[CameraStream] = []
    try:
        r = requests.get("https://ccroom-dishub.surakarta.go.id/index.php/cctv", timeout=15, headers=UA)
        r.raise_for_status()
        matches = re.findall(
            r'data-id="([^"]+)"\s+data-name="([^"]*)"\s+data-stream-url="([^"]+)"',
            r.text,
        )
        seen: set[str] = set()
        for cid, name, url in matches:
            if cid in seen or not url or is_non_road_camera(name):
                continue
            seen.add(cid)
            cams.append(CameraStream("id_surakarta_atcs", "Surakarta", f"ska_{cid}", name or cid, url))
    except Exception as exc:
        print(f"[surakarta] discovery error: {exc}")
    return cams


def discover_bandung() -> list[CameraStream]:
    cams: list[CameraStream] = []
    headers = {**UA, "X-Requested-With": "XMLHttpRequest"}
    try:
        r = requests.post("https://atcs-dishub.bandung.go.id/ajax/lokasi", timeout=15, headers=headers)
        r.raise_for_status()
        locs = r.json()
        cid_to_loc: dict[str, str] = {}
        for loc in locs:
            r2 = requests.post(
                "https://atcs-dishub.bandung.go.id/ajax/cctv-list",
                data={"id": loc["id_lokasi"]},
                timeout=12,
                headers=headers,
            )
            if not r2.ok:
                continue
            for cid in re.findall(r"showStreamingModal\((\d+)\)", r2.text):
                cid_to_loc[cid] = loc.get("nama_lokasi", "Bandung")

        for cid, loc_name in cid_to_loc.items():
            if is_blocked_val_camera(loc_name, "Bandung"):
                continue
            try:
                r3 = requests.post(
                    "https://atcs-dishub.bandung.go.id/ajax/cctv-info",
                    data={"id": cid},
                    timeout=10,
                    headers=headers,
                )
                if not r3.ok:
                    continue
                info = r3.json()
                src = (info.get("src") or "").strip()
                name = (info.get("name") or loc_name).strip()
                if not src or is_non_road_camera(name) or is_blocked_val_camera(name, "Bandung"):
                    continue
                cams.append(CameraStream("id_bandung_atcs", "Bandung", f"bdg_{cid}", name, src))
            except Exception:
                continue
    except Exception as exc:
        print(f"[bandung] discovery error: {exc}")
    return cams


def discover_salatiga() -> list[CameraStream]:
    cams: list[CameraStream] = []
    try:
        r = requests.get("https://cctv.salatiga.go.id/", timeout=15, headers=UA)
        r.raise_for_status()
        m = re.search(r"cams:\s*(\[.*?\])\s*,\s*\n", r.text, re.S)
        rows = json.loads(m.group(1)) if m else []
        for row in rows:
            url = (row.get("tautan") or "").strip()
            name = (row.get("nama") or row.get("id") or "salatiga").strip()
            if not url or is_non_road_camera(name) or is_blocked_val_camera(name, "Salatiga"):
                continue
            cams.append(
                CameraStream(
                    "id_salatiga_atcs",
                    "Salatiga",
                    f"slt_{row.get('id', sanitize_slug(name))}",
                    name,
                    url,
                    headers="Referer: https://cctv.salatiga.go.id/\r\n",
                )
            )
    except Exception as exc:
        print(f"[salatiga] discovery error: {exc}")
    return cams


def discover_jasamarga() -> list[CameraStream]:
    cams: list[CameraStream] = []
    try:
        r = requests.get(
            "https://raw.githubusercontent.com/SkyUnik/CCTV-Jakarta/main/docs/data/cameras.json",
            timeout=15,
            headers=UA,
        )
        r.raise_for_status()
        for row in r.json().get("cameras", []):
            url = (row.get("streamUrl") or "").strip()
            name = (row.get("name") or row.get("id") or "tol").strip()
            if not url or is_blocked_val_camera(name, "Jakarta"):
                continue
            cams.append(
                CameraStream(
                    "id_jasamarga_tol",
                    row.get("highwayId") or "Jakarta-Toll",
                    f"jm_{sanitize_slug(str(row.get('id', name)), 32)}",
                    name,
                    url,
                )
            )
    except Exception as exc:
        print(f"[jasamarga] discovery error: {exc}")
    return cams


def discover_yogyakarta() -> list[CameraStream]:
    cams: list[CameraStream] = []
    headers = {**UA, "X-Requested-With": "XMLHttpRequest"}
    try:
        r = requests.get("https://cctv.jogjakota.go.id/home/getdata", timeout=15, headers=headers)
        r.raise_for_status()
        rows = r.json()
        for row in rows:
            cat = str(row.get("cctv_category") or "")
            if cat not in ("1", "33", "34"):
                continue
            url = (row.get("cctv_link") or "").strip()
            name = (row.get("cctv_title") or row.get("cctv_id") or "jogja").strip()
            if not url or is_non_road_camera(name) or is_blocked_val_camera(name, "Yogyakarta"):
                continue
            cid = str(row.get("cctv_id") or sanitize_slug(name))
            cams.append(
                CameraStream(
                    "id_yogyakarta_atcs",
                    "Yogyakarta",
                    f"yk_{cid}",
                    name,
                    url,
                    headers="Referer: https://cctv.jogjakota.go.id/\r\n",
                )
            )
    except Exception as exc:
        print(f"[yogyakarta] discovery error: {exc}")
    return cams


def collect_camera_once(
    cam: CameraStream,
    registry: DatasetRegistry,
    round_idx: int,
    tmp_dir: Path,
    max_per_round: int = 2,
) -> tuple[int, dict[str, int]]:
    prefix = str(tmp_dir / f"{cam.cam_id}_{uuid.uuid4().hex[:8]}")
    frames = grab_stream_frames_ffmpeg(
        cam.url,
        prefix,
        duration_sec=6,
        fps=0.5,
        extra_headers=cam.headers,
        timeout_sec=16,
    )
    stats: dict[str, int] = {}
    saved = 0
    prev_kept = None
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    for idx, frame in enumerate(frames):
        if saved >= max_per_round:
            break
        if prev_kept is not None and frame_motion_score(prev_kept, frame) < 2.2:
            stats["static_frame"] = stats.get("static_frame", 0) + 1
            continue
        slug = sanitize_slug(cam.name, 36)
        fname = f"{cam.source}_{cam.cam_id}_{slug}_r{round_idx}_f{idx}_{stamp}.jpg"
        ok, reason = registry.try_save(
            frame,
            filename=fname,
            source=cam.source,
            camera_key=f"{cam.source}:{cam.cam_id}",
            city_region=cam.city,
            source_url=cam.url,
            min_width=480,
            min_height=320,
            camera_min_hamming=7,
        )
        stats[reason] = stats.get(reason, 0) + 1
        if ok:
            saved += 1
            prev_kept = frame
    return saved, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Indonesian ATCS/toll CCTV frames.")
    parser.add_argument("--target", type=int, default=1200, help="Target new images from Indonesia CCTV.")
    parser.add_argument("--rounds", type=int, default=5, help="Sweep rounds across cameras.")
    parser.add_argument("--round-delay", type=int, default=20, help="Seconds to wait between rounds.")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent ffmpeg workers.")
    args = parser.parse_args()

    registry = DatasetRegistry()
    tmp_dir = Path("/tmp/collect_id_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cams = (
        discover_surakarta()
        + discover_bandung()
        + discover_salatiga()
        + discover_yogyakarta()
        + discover_jasamarga()
    )
    print(f"Discovered {len(cams)} Indonesian CCTV streams.")

    total_saved = 0
    dead_cams: set[str] = set()

    for r_idx in range(1, args.rounds + 1):
        if total_saved >= args.target:
            break
        active = [c for c in cams if c.cam_id not in dead_cams]
        print(f"[Round {r_idx}/{args.rounds}] Polling {len(active)} cameras (saved so far: {total_saved})...")
        round_saved = 0
        agg_stats: dict[str, int] = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(collect_camera_once, cam, registry, r_idx, tmp_dir): cam
                for cam in active
            }
            for fut in concurrent.futures.as_completed(futs):
                cam = futs[fut]
                try:
                    n_saved, st = fut.result()
                    round_saved += n_saved
                    total_saved += n_saved
                    if not st:
                        # Stream produced 0 decoded frames on round 1 -> drop from later rounds.
                        if r_idx == 1:
                            dead_cams.add(cam.cam_id)
                    for k, v in st.items():
                        agg_stats[k] = agg_stats.get(k, 0) + v
                except Exception as exc:
                    agg_stats[f"err:{type(exc).__name__}"] = agg_stats.get(f"err:{type(exc).__name__}", 0) + 1

        print(f"  Round {r_idx} saved {round_saved} images | stats={agg_stats}")
        if total_saved >= args.target or r_idx == args.rounds:
            break
        time.sleep(args.round_delay)

    print(f"Finished Indonesian CCTV collection: +{total_saved} images.")


if __name__ == "__main__":
    main()
