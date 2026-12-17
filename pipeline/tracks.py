"""Frame-by-player arrays from data/derived/full_<id>.parquet (extract_full.py).

arrays(mid) -> dict of numpy arrays indexed [pose frame, player]: smoothed x, y, speed, heading, torso yaw.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived"
MIDS = (1925299, 1996435)
FPS = 25


def circ_roll(deg: pd.DataFrame, w=5) -> np.ndarray:
    r = np.radians(deg)
    c = np.cos(r).rolling(w, center=True, min_periods=3).mean()
    s = np.sin(r).rolling(w, center=True, min_periods=3).mean()
    return np.degrees(np.arctan2(s, c)).values


def arrays(mid):
    f = pd.read_parquet(OUT / f"full_{mid}.parquet")
    idx = np.arange(f.pose_frame.min(), f.pose_frame.max() + 1)
    piv = {c: f.pivot_table(index="pose_frame", columns="player_id", values=c, aggfunc="first").reindex(idx)
           for c in ("x", "y", "torso_yaw")}
    players = piv["x"].columns
    x = piv["x"].rolling(5, center=True, min_periods=3).mean()
    y = piv["y"].rolling(5, center=True, min_periods=3).mean()
    vx, vy = x.diff(2).shift(-1) * FPS / 2, y.diff(2).shift(-1) * FPS / 2
    yaw = piv["torso_yaw"].reindex(columns=players)
    fr = f.drop_duplicates("pose_frame").set_index("pose_frame").reindex(idx)
    return dict(idx=idx, players=np.array(players), x=x.values, y=y.values, sp=np.hypot(vx, vy).values,
                hd=np.degrees(np.arctan2(vy, vx)).values, yaw=circ_roll(yaw), period=fr.period.values,
                poss_group=fr.poss_group.values, poss_player=fr.poss_player.values)
