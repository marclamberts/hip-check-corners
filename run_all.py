"""Run the whole Hip Check 3.0 (corners) pipeline, from the raw SkillCorner files to every table and figure.

  python run_all.py                 # everything (about 10-15 min, most of it reading the pose archives)
  python run_all.py --from 01       # resume at a step, reusing earlier outputs
  python run_all.py --only 03       # one step (or several: --only sc 09)

Run scripts/download_data.py first.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MATCH_IDS = ("1925299", "1996435")

STEPS = [
    ("extract", "whole-match torso table per match", ["pipeline/extract_full.py", MATCH_IDS[0]]),
    ("extract", None, ["pipeline/extract_full.py", MATCH_IDS[1]]),
    ("01", "find corners, label every defender, box control", ["corners/01_corners.py"]),
    ("02", "figures: vision explainer, worked corner, corner log", ["corners/02_figures.py"]),
    ("03", "animated corner", ["corners/03_gif.py"]),
    ("04", "Excel workbook", ["corners/04_workbook.py"]),
    ("05", "hypothesis tests and Figure 2", ["corners/05_outcomes.py"]),
    ("06", "player corner cards (four most-used markers)", ["corners/06_player_cards.py"]),
    ("07", "corner leaderboard", ["corners/07_leaderboard.py"]),
    ("08", "glossary", ["corners/08_glossary.py"]),
    ("09", "SkillCorner-style charts: bar, scatter, summary table", ["corners/09_skillcorner_charts.py"]),
    ("10", "robustness: adjusted model, threshold sweep, angle, shuffle test", ["corners/10_robustness.py"]),
    ("11", "shoulder checks in the 2 s before the strike (H5)", ["corners/11_scanning.py"]),
    ("sc", "every figure again in SkillCorner style -> figures/skillcorner/", ["corners/skillcorner_set.py"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--from", dest="start", help="step key to start from (extract, 01 ... 11, sc)")
    g.add_argument("--only", nargs="+", help="run only these step keys")
    a = ap.parse_args()

    for mid in MATCH_IDS:
        need = (ROOT / "data" / "pose" / f"{mid}.jsonl.zip",
                ROOT / "data" / "matches" / str(mid) / f"{mid}_dynamic_events.csv")
        if not all(p.exists() for p in need):
            sys.exit("data/ is incomplete: run  python scripts/download_data.py  first")
    for d in ("data/derived", "results", "figures"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)

    keys = [k for k, _, _ in STEPS]
    if a.start and a.start not in keys or a.only and not set(a.only) <= set(keys):
        sys.exit(f"unknown step; choose from {sorted(set(keys), key=keys.index)}")
    started = a.start is None
    t_all = time.time()
    for key, label, cmd in STEPS:
        started = started or key == a.start
        if not started or (a.only and key not in a.only):
            continue
        t0 = time.time()
        print(f"\n== [{key}] {label or ''} {' '.join(cmd[1:])}".rstrip(), flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        print(f"   done in {time.time() - t0:.0f}s", flush=True)
    print(f"\nAll steps finished in {(time.time() - t_all) / 60:.1f} min. Tables in results/, figures in figures/.")


if __name__ == "__main__":
    main()
