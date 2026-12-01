"""Collect sampled frames from open-license traffic/intersection videos on Wikimedia Commons."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import uuid
from pathlib import Path

import cv2
import requests

from quality_dedup import DatasetRegistry, frame_motion_score, sanitize_slug

UA = {"User-Agent": "TrafficDatasetCollector/1.0 (https://github.com/Marsel204/Dataset)"}

SEARCH_QUERIES = [
    'filetype:video "intersection" traffic',
    'filetype:video "traffic" highway cars',
    'filetype:video "road traffic"',
    'filetype:video "bus" traffic street',
    'filetype:video "hanoi" OR "bangkok" OR "lagos" OR "chiang mai" traffic',
    'filetype:video "Tjumeno" OR "Caton Farm Road" OR "Saint Petersburg" intersection',
    'filetype:video "Yogyakarta" OR "Malioboro" OR "TransJakarta" traffic',
    'filetype:video "bus" intersection traffic',
    'filetype:video "truck" OR "lorry" highway traffic',
]

SKIP_TITLE_TOKENS = (
    "weeknummer",
    "nieuws",
    "open beelden",
    "batavia",
    "djawa",
    "inside transjakarta",
    "kin wikipedia",
    "190",
    "191",
    "192",
    "193",
    "194",
    "195",
    "196",
    "197",
    "198",
    "199",
    "hospital",
    "stretcher",
    "brutality",
    "drama",
    "mrt train",
    "railway",
    "film di djawa",
    "lapd",
    "police",
    "sheriff",
    "deputy",
    "trooper",
    "cop",
    "officer",
    "bodycam",
    "shoot",
    "gun",
    "suspect",
    "carjacker",
    "thief",
    "chase",
    "pursuit",
    "arrest",
    "suicide",
    "stampede",
    "protest",
    "fire",
    "crash test",
    "nhtsa",
    "collision",
    "rhd lht",
    "slot-based",
    "animation",
    "diagram",
    "autonomous",
    "cdc",
    "deputies",
    "nypd",
    "fleeing",
    "marshal",
    "1896",
    "1903",
    "turn of the century",
    "simulation",
    "más carriles",
)


def discover_wikimedia_videos(max_videos: int = 80) -> list[dict]:
    titles: list[str] = []
    seen: set[str] = set()
    for q in SEARCH_QUERIES:
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": q,
                    "srnamespace": 6,
                    "srlimit": 50,
                    "format": "json",
                },
                timeout=15,
                headers=UA,
            )
            if not r.ok:
                continue
            for item in r.json().get("query", {}).get("search", []):
                title = item.get("title", "")
                low = title.lower()
                if not title or title in seen:
                    continue
                if any(tok in low for tok in SKIP_TITLE_TOKENS):
                    continue
                if not low.endswith((".webm", ".ogv", ".mp4", ".mpg", ".mov")):
                    continue
                seen.add(title)
                titles.append(title)
        except Exception as exc:
            print(f"[wikimedia] search error for {q}: {exc}")

    titles = titles[:max_videos]
    videos: list[dict] = []
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime",
                    "format": "json",
                },
                timeout=15,
                headers=UA,
            )
            if not r.ok:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            for page in pages.values():
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                size_bytes = int(info.get("size") or 0)
                url = info.get("url") or ""
                if not url or size_bytes <= 0 or size_bytes > 120 * 1024 * 1024:
                    continue
                videos.append({"title": page.get("title", ""), "url": url, "size": size_bytes})
        except Exception as exc:
            print(f"[wikimedia] imageinfo error: {exc}")
    return videos


def sample_video(
    vid: dict,
    registry: DatasetRegistry,
    tmp_dir: Path,
    max_frames_per_video: int = 20,
) -> int:
    title = vid["title"]
    url = vid["url"]
    slug = sanitize_slug(re.sub(r"^File:", "", title).rsplit(".", 1)[0], 36)
    ext = url.rsplit(".", 1)[-1].split("?")[0].lower()
    if ext not in ("webm", "ogv", "mp4", "mpg", "mov"):
        ext = "webm"
    vid_path = tmp_dir / f"{slug}_{uuid.uuid4().hex[:6]}.{ext}"
    frame_pattern = str(tmp_dir / f"{slug}_%04d.jpg")

    saved = 0
    try:
        with requests.get(url, stream=True, timeout=30, headers=UA) as r:
            if not r.ok:
                return 0
            with open(vid_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        f.write(chunk)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-t",
                "90",
                "-i",
                str(vid_path),
                "-vf",
                "fps=0.35",
                "-q:v",
                "2",
                frame_pattern,
            ],
            capture_output=True,
            timeout=60,
            check=False,
        )

        prev_kept = None
        for p in sorted(tmp_dir.glob(f"{slug}_*.jpg")):
            if saved >= max_frames_per_video:
                break
            img = cv2.imread(str(p))
            if img is None:
                continue
            if prev_kept is not None and frame_motion_score(prev_kept, img) < 3.0:
                continue
            fname = f"vid_wm_{slug}_{p.stem.split('_')[-1]}.jpg"
            ok, _ = registry.try_save(
                img,
                filename=fname,
                source="wikimedia_traffic_video",
                camera_key=f"wm:{slug}",
                city_region="Wikimedia-Open",
                source_url=url,
                min_width=480,
                min_height=320,
                camera_min_hamming=8,
            )
            if ok:
                saved += 1
                prev_kept = img
    except Exception as exc:
        print(f"[wikimedia] failed {title}: {exc}")
    finally:
        if vid_path.exists():
            try:
                vid_path.unlink()
            except OSError:
                pass
        for p in tmp_dir.glob(f"{slug}_*.jpg"):
            try:
                p.unlink()
            except OSError:
                pass
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample frames from Wikimedia Commons traffic videos.")
    parser.add_argument("--target", type=int, default=400, help="Target frames from Wikimedia videos.")
    parser.add_argument("--max-videos", type=int, default=80, help="Max candidate videos to inspect.")
    args = parser.parse_args()

    registry = DatasetRegistry()
    tmp_dir = Path("/tmp/collect_wm_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    videos = discover_wikimedia_videos(max_videos=args.max_videos)
    print(f"Discovered {len(videos)} candidate Wikimedia traffic videos.")

    total_saved = 0
    for idx, vid in enumerate(videos, 1):
        if total_saved >= args.target:
            break
        n = sample_video(vid, registry, tmp_dir)
        total_saved += n
        if n > 0:
            print(f"  [{idx}/{len(videos)}] {vid['title']} -> +{n} frames (total: {total_saved})")

    print(f"Finished Wikimedia video sampling: +{total_saved} images.")


if __name__ == "__main__":
    main()
