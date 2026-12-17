"""Download the SkillCorner open data this project needs into data/ (nothing is committed to the repo).

  data/matches/<id>/<id>_match.json   from github.com/SkillCorner/opendata          (~30 KB each)
  data/matches/<id>/<id>_dynamic_events.csv   same repository, for the corners (~5 MB each)
  data/pose/<id>.jsonl.zip            from huggingface.co/datasets/SkillCorner/opendata-bodypose  (~600 MB each)

The two matches are the only ones in the Analytics Cup 2.0 dataset with body pose.
Pose archives are checked against the SHA-256 published by Hugging Face.

  python scripts/download_data.py                    # everything
  python scripts/download_data.py --pose-from DIR    # link pose zips you already have instead of downloading
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MATCH_IDS = (1925299, 1996435)
GH = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches/{m}/{m}_match.json"
EV = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data/matches/{m}/{m}_dynamic_events.csv"
HF = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main/raw/{m}.jsonl.zip"
SHA256 = {
    1925299: "0415665098d594fb5681815000f7a6312037788a3237910a9f41bb8de5c336a0",
    1996435: "64bcab2be9776172d062521d9a97e0e6f391fc9cacb331f9e42a6fe88cf8434b",
}


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "hip-check-analytics-cup"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as fh:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if total > 1 << 24:
                print(f"\r  {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    if total > 1 << 24:
        print()
    tmp.replace(dest)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose-from", type=Path, help="folder that already holds <id>.jsonl.zip (symlinked, not copied)")
    ap.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check of the pose archives")
    a = ap.parse_args()

    for m in MATCH_IDS:
        mj = DATA / "matches" / str(m) / f"{m}_match.json"
        if not mj.exists():
            print(f"match.json {m}")
            fetch(GH.format(m=m), mj)
        ev = mj.with_name(f"{m}_dynamic_events.csv")
        if not ev.exists():
            print(f"dynamic events {m}")
            fetch(EV.format(m=m), ev)

        pz = DATA / "pose" / f"{m}.jsonl.zip"
        if not pz.exists():
            pz.parent.mkdir(parents=True, exist_ok=True)
            if a.pose_from:
                src = (a.pose_from / f"{m}.jsonl.zip").resolve()
                if not src.exists():
                    sys.exit(f"missing {src}")
                try:
                    os.symlink(src, pz)
                except OSError:  # e.g. Windows without symlink rights
                    shutil.copy2(src, pz)
            else:
                print(f"body pose {m} (about 600 MB)")
                fetch(HF.format(m=m), pz)
        if not a.no_verify:
            got = sha256(pz)
            if got != SHA256[m]:
                sys.exit(f"{pz} checksum mismatch ({got}); delete it and download again")
            print(f"{pz.name}: checksum ok")
    print(f"data ready in {DATA}")


if __name__ == "__main__":
    main()
