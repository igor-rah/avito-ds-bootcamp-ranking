#!/usr/bin/env python3
"""Download dataset files from the public Yandex Disk folder with curl resume."""

import json
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

PUBLIC_KEY = "https://disk.yandex.ru/d/j5Z5loitHyjUjg"
API_BASE = "https://cloud-api.yandex.net/v1/disk/public/resources"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PRIORITY = [
    "README.md",
    "pack_submission.py",
    "packed_sample_submission.csv",
    "test.csv.gz",
    "train.csv.gz",
    "sample_submission.csv",
]


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_download_url(item_path: str) -> str:
    dl_meta_url = (
        f"{API_BASE}/download?public_key={urllib.parse.quote(PUBLIC_KEY, safe='')}"
        f"&path={urllib.parse.quote(item_path, safe='')}"
    )
    return fetch_json(dl_meta_url)["href"]


def download_with_curl(item_path: str, dst: Path, expected_size: int) -> None:
    for attempt in range(1, 10):
        url = get_download_url(item_path)
        cur = dst.stat().st_size if dst.exists() else 0
        if cur > expected_size:
            dst.unlink()
            cur = 0
        cmd = [
            "curl",
            "-L",
            "--http1.1",
            "--connect-timeout", "20",
            "--speed-time", "25",
            "--speed-limit", "5000",
            "-o", str(dst),
        ]
        if cur > 0:
            cmd.extend(["-C", "-"])
        cmd.append(url)
        print(f"Attempt {attempt} for {dst.name} (have {cur / (1024*1024):.2f}/{expected_size / (1024*1024):.2f} MB)...", flush=True)
        res = subprocess.run(cmd, check=False)
        cur = dst.stat().st_size if dst.exists() else 0
        if cur == expected_size:
            print(f"OK {dst.name}: {cur / (1024 * 1024):.2f} MB", flush=True)
            return
        print(f"Incomplete {dst.name}: {cur}/{expected_size} bytes (rc={res.returncode})", flush=True)
    raise RuntimeError(f"Failed to download {dst.name} completely")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta_url = f"{API_BASE}?public_key={urllib.parse.quote(PUBLIC_KEY, safe='')}&limit=100"
    meta = fetch_json(meta_url)
    items = {
        item["name"]: item
        for item in meta.get("_embedded", {}).get("items", [])
        if item.get("type") == "file"
    }
    ordered = [n for n in PRIORITY if n in items] + [n for n in items if n not in PRIORITY]
    for name in ordered:
        item = items[name]
        dst = DATA_DIR / name
        expected_size = item.get("size", 0)
        if dst.exists() and dst.stat().st_size == expected_size:
            print(f"Skipping {name} (already complete: {expected_size} bytes)", flush=True)
            continue
        download_with_curl(item["path"], dst, expected_size)


if __name__ == "__main__":
    main()
