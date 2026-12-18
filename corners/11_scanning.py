"""H5: do markers check their man in the 2 s before the corner is struck, and does it help?

For every outfield marker with a man at the strike, the same man is followed through the 50 pose frames (2 s)
before the strike, and the chest direction says whether he was in view (within 90 deg) at each frame:

  seen_share   share of frames with his man in view
  checks       times his man came back into view (out of view, then in view for at least 3 frames)
  last_seen_s  seconds since his man was last in view (0 if in view at the strike)

H5  Among men not goal-side at the strike, a marker who saw his man for more of the 2 s loses him less often
    (linear probability model, with and without the controls of 10_robustness.py; whole-corner resampling).
    Descriptive: ball-watchers who checked within the last second against those who did not.

python3 -I corners/11_scanning.py -> results/scanning.csv, results/scanning_tests.csv
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pipeline"))
_spec = importlib.util.spec_from_file_location("corners10", HERE / "10_robustness.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
C = R.C

RES = ROOT / "results"
BEFORE, MIN_RUN, MIN_VALID = 50, 3, 25     # 2 s window; a check lasts 3+ frames; need 1 s of pose in the window


def runs(mask):
    """(start, length) of each run of True in a boolean array."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.diff(m.astype(int))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(s, e - s))


def scan(angle):
    """Scanning measures from the chest-to-man angle (deg) over the window, oldest frame first, the strike last.
    nan frames (no pose) count as neither in nor out of view."""
    a = np.asarray(angle, float)
    ok = np.isfinite(a)
    inview = ok & (a <= C.VIEW)
    seen_share = float(inview[ok].mean()) if ok.any() else np.nan
    long_runs = [(s, n) for s, n in runs(inview) if n >= MIN_RUN]
    checks = sum(1 for s, _ in long_runs if s > 0 and ok[s - 1] and not inview[s - 1])
    seen = np.flatnonzero(inview)
    last = (len(a) - 1 - seen[-1]) / 25 if len(seen) else np.inf
    return dict(seen_share=seen_share, checks=checks, last_seen_s=float(last), valid=int(ok.sum()))


def collect(ctx):
    rows = []
    for c in ctx:
        A, k = c["A"], c["k"]
        col = {p: i for i, p in enumerate(A["players"])}
        for pid, p, fa in zip(c["def_ids"], c["def_pos"], c["def_face"]):
            if not np.isfinite(fa):
                continue
            lab, _, a_man, dist, j = C.label(p, fa, c["ball"], c["att_pos"])
            if lab == "free":
                continue
            man = c["att_ids"][j]
            if pid not in col or man not in col:
                continue
            di, ai = col[pid], col[man]
            t = np.arange(k - BEFORE + 1, k + 1)
            to_man = np.degrees(np.arctan2(A["y"][t, ai] - A["y"][t, di], A["x"][t, ai] - A["x"][t, di]))
            ang = np.abs(C.wrap(to_man - A["yaw"][t, di]))
            o = C.outcome(A, k, pid, man, c["goal_x"])
            rows.append(dict(cid=f"{c['mid']}-{c['corner']}", match_id=c["mid"], corner=c["corner"],
                             defender_id=int(pid), team=c["team"], delivery=c["delivery"], label=lab,
                             angle_to_man=a_man, **scan(ang), **o))
    D = pd.DataFrame(rows)
    for col_ in ("goal_side_at_strike", "man_goal_side"):
        D[col_] = D[col_].astype(float)
    return D


def tests(D, rng):
    out = []
    d = D[(D.goal_side_at_strike == 0) & (D.valid >= MIN_VALID)].dropna(subset=["sep0", "lead0", "seen_share"])
    y, W = d.man_goal_side.values, R.corner_weights(d.cid.values, rng)
    base = [np.ones(len(d)), d.seen_share.values]
    ctrl = [d.sep0.values, d.lead0.values, (d.delivery == "crossed").astype(float).values]
    for spec, X in (("seen share, alone", np.column_stack(base)),
                    ("seen share + distance, lead, delivery", np.column_stack(base + ctrl)),
                    ("seen share + the same + ball-watching at the strike",
                     np.column_stack(base + ctrl + [(d.label == "ball").astype(float).values]))):
        lo, hi = R.ci(R.ols(X, y, W)[:, 1])
        out.append(dict(check="H5 model", spec=f"0 to 100% of the 2 s seeing his man: {spec}",
                        estimate=R.ols(X, y)[1], lo=lo, hi=hi, n=len(d)))
    for lab in ("both", "ball"):
        g = d[d.label == lab]
        out.append(dict(check="H5 describe", spec=f"{lab}: mean share of the 2 s seeing his man",
                        estimate=g.seen_share.mean(), n=len(g)))
        out.append(dict(check="H5 describe", spec=f"{lab}: mean checks in the 2 s", estimate=g.checks.mean(),
                        n=len(g)))
    bw = d[d.label == "ball"]
    for name, g in (("checked within 1 s", bw[bw.last_seen_s <= 1]), ("no check within 1 s", bw[bw.last_seen_s > 1])):
        out.append(dict(check="H5 describe", spec=f"ball-watchers, {name}: his man gets goal-side",
                        estimate=g.man_goal_side.mean() if len(g) else np.nan, n=len(g)))
    return out


def main():
    rng = np.random.default_rng(13)
    D = collect(R.contexts())
    D.to_csv(RES / "scanning.csv", index=False)
    T = pd.DataFrame(tests(D, rng))
    T.to_csv(RES / "scanning_tests.csv", index=False)
    print(f"{len(D)} markers, {(D.valid >= MIN_VALID).sum()} with at least 1 s of pose in the 2 s before the strike")
    with pd.option_context("display.width", 160, "display.max_colwidth", 80):
        print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
