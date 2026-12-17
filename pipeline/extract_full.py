"""Whole-match compact body table: every pose frame (25 fps) x every outfield player.

Columns: pose_frame, period, player_id, x, y (midHip when pose, else tracking xy), torso_yaw (deg,
NaN without pose), poss_group (home/away/None), poss_player, ball_x, ball_y.

python3 -I pipeline/extract_full.py MATCH_ID -> data/derived/full_<id>.parquet
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pose_geometry as pg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POSE = ROOT / "data" / "pose"
OUT = ROOT / "data" / "derived"
MATCHES = ROOT / "data" / "matches"


def run(mid: int) -> Path:
    m = json.loads((MATCHES / str(mid) / f"{mid}_match.json").read_text())
    gk = {p["id"] for p in m["players"] if p["player_role"]["acronym"] == "GK"}
    cols = {k: [] for k in ("pose_frame", "period", "player_id", "x", "y", "torso_yaw", "poss_group", "poss_player",
                            "ball_x", "ball_y")}
    zf = zipfile.ZipFile(POSE / f"{mid}.jsonl.zip")
    t0 = time.time()
    with zf.open(zf.namelist()[0]) as fh:
        for line in fh:
            f = json.loads(line)
            if f.get("period") is None:
                continue
            pos, b = f.get("possession") or {}, f.get("ball_data") or {}
            for p in f["player_data"]:
                if p["player_id"] in gk:
                    continue
                j = p.get("joints")
                if j:
                    c, fa = pg.centre(j), pg.facing(j)
                    x, y, yw = c[0], c[1], float(np.degrees(np.arctan2(fa[1], fa[0])))
                else:
                    x, y, yw = p["x"], p["y"], np.nan
                cols["pose_frame"].append(f["frame"])
                cols["period"].append(f["period"])
                cols["player_id"].append(p["player_id"])
                cols["x"].append(x)
                cols["y"].append(y)
                cols["torso_yaw"].append(yw)
                cols["poss_group"].append(pos.get("group"))
                cols["poss_player"].append(pos.get("player_id"))
                cols["ball_x"].append(b.get("x"))
                cols["ball_y"].append(b.get("y"))
    df = pd.DataFrame(cols)
    for c in ("x", "y", "torso_yaw", "ball_x", "ball_y"):
        df[c] = df[c].astype("float32")
    path = OUT / f"full_{mid}.parquet"
    df.to_parquet(path, index=False)
    print(f"{mid}: {len(df):,} rows, pose {df.torso_yaw.notna().mean():.0%}, {time.time() - t0:.0f}s -> {path}")
    return path


if __name__ == "__main__":
    run(int(sys.argv[1]))
