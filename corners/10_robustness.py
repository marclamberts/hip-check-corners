"""Robustness checks for H1 and H2 (ball-watching against sees ball and man).

1. Adjusted model. Linear probability model for "his man gets goal-side within 1.5 s" (H2 sample: men not
   goal-side at the strike), with ball-watching plus the distance to his man at the strike, how far the man
   is from being goal-side (lead0), crossed or short, and, in a second version, the defending team.
2. Threshold sweep. H1 and H2 again for every combination of view cone (70, 90, 110 deg), man radius
   (4, 6, 8 m), goal-side margin (0.25, 0.5, 1 m) and window (1, 1.5, 2 s): 81 settings.
3. Angle dose-response. The angle between chest and man as a number, not a label: change in the chance his
   man gets goal-side per 45 deg, with and without the controls in 1.
4. Shuffle test. Labels shuffled within each corner, 10,000 times: how often a gap as large as observed
   appears by chance (one-sided p).

Intervals resample whole corners, as in 05_outcomes.py.

python3 -I corners/10_robustness.py -> results/robustness.csv, results/threshold_sweep.csv
"""
from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pipeline"))
_spec = importlib.util.spec_from_file_location("corners01", HERE / "01_corners.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

RES = ROOT / "results"
B, PERM = 4000, 10000
VIEWS, RADII, MARGINS, WINDOWS = (70.0, 90.0, 110.0), (4.0, 6.0, 8.0), (0.25, 0.5, 1.0), (25, 38, 50)


# ---------- small statistics helpers (tested in tests/test_robustness.py) ----------

def corner_weights(cid, rng, n=B):
    """Bootstrap weights for resampling whole corners: (n, rows) counts of how often each row's corner is drawn."""
    codes, uniq = pd.factorize(pd.Series(cid))
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n)
    return W[:, codes].astype(float)


def weighted_gap(y, g, W):
    """Mean of y where g is True minus mean where g is False, for each row of weights W (nan if a group is empty)."""
    y, g = np.asarray(y, float), np.asarray(g, bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (W[:, g] @ y[g]) / W[:, g].sum(1)
        b = (W[:, ~g] @ y[~g]) / W[:, ~g].sum(1)
    return a - b


def ols(X, y, W=None):
    """OLS coefficients; with W (n, rows) returns one fit per row of weights (weighted least squares)."""
    if W is None:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    out = np.full((len(W), X.shape[1]), np.nan)
    for i, w in enumerate(W):
        s = w > 0
        Xs, ys, ws = X[s], y[s], np.sqrt(w[s])
        if np.linalg.matrix_rank(Xs * ws[:, None]) == X.shape[1]:
            out[i] = np.linalg.lstsq(Xs * ws[:, None], ys * ws, rcond=None)[0]
    return out


def shuffle_p(y, g, cid, rng, n=PERM):
    """One-sided p: share of within-corner label shuffles whose gap is at least the observed gap."""
    y, g = np.asarray(y, float), np.asarray(g, bool)
    obs = y[g].mean() - y[~g].mean()
    groups = [np.flatnonzero(np.asarray(cid) == c) for c in pd.unique(pd.Series(cid))]
    hits = 0
    for _ in range(n):
        gp = g.copy()
        for ix in groups:
            gp[ix] = rng.permutation(g[ix])
        hits += (y[gp].mean() - y[~gp].mean()) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def ci(draws):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# ---------- corner contexts and relabelling ----------

def contexts():
    """Everything needed to relabel each corner: defenders with pose in the box, attackers in the box, tracks."""
    out = []
    for mid in C.MIDS:
        m, team, names, tn, gk, on = C.meta(mid)
        A = C.arrays(mid)
        f = pd.read_parquet(ROOT / "data" / "derived" / f"full_{mid}.parquet",
                            columns=["pose_frame", "ball_x", "ball_y"])
        b = f.drop_duplicates("pose_frame").set_index("pose_frame").reindex(A["idx"])
        A["bx"], A["by"] = b.ball_x.values, b.ball_y.values
        L = m["pitch_length"] / 2
        for n, c in enumerate(C.find_corners(mid, A, m), 1):
            sides = C.setup(mid, A, c, team, {}, on)          # outfield only: keepers are left out of H1 to H4
            sign = np.sign(c["flag_x"])
            inbox = lambda p: (p[:, 0] * sign > L - C.BOX_L) & (np.abs(p[:, 1]) < C.BOX_W)  # noqa: E731
            am, dm = inbox(sides["att"]["pos"]), inbox(sides["def"]["pos"])
            out.append(dict(mid=mid, corner=n, A=A, k=c["k"], goal_x=sign * L, delivery=c["delivery"],
                            ball=np.array([c["flag_x"], c["flag_y"]]),
                            team=tn[[t for t in tn if t != c["att_team"]][0]],
                            att_pos=sides["att"]["pos"][am], att_ids=np.array(sides["att"]["ids"])[am],
                            def_ids=np.array(sides["def"]["ids"])[dm], def_pos=sides["def"]["pos"][dm],
                            def_face=sides["def"]["face"][dm]))
    return out


def relabel(ctx, view=C.VIEW, radius=C.MAN_RADIUS, margin=0.5, window=C.CROSS_WINDOW):
    rows = []
    for c in ctx:
        for pid, p, fa in zip(c["def_ids"], c["def_pos"], c["def_face"]):
            if not np.isfinite(fa):
                continue
            lab, _, a_man, dist, j = C.label(p, fa, c["ball"], c["att_pos"], view, radius)
            if lab == "free":
                continue
            o = C.outcome(c["A"], c["k"], pid, c["att_ids"][j], c["goal_x"], margin, window)
            rows.append(dict(cid=f"{c['mid']}-{c['corner']}", team=c["team"], delivery=c["delivery"], label=lab,
                             angle_to_man=a_man, **o))
    D = pd.DataFrame(rows)
    for col in ("goal_side_at_strike", "man_goal_side"):
        D[col] = D[col].astype(float)
    return D.dropna(subset=["goal_side_at_strike"])


def h1_h2(D, rng, n=B):
    """Point estimates and corner-resampled 95% intervals for the H1 and H2 gaps."""
    out = {}
    for key, d, col in (("H1", D, "goal_side_at_strike"), ("H2", D[D.goal_side_at_strike == 0], "man_goal_side")):
        d = d[d.label.isin(["ball", "both"])]
        g, y = (d.label == "ball").values, d[col].values
        est = y[g].mean() - y[~g].mean()
        lo, hi = ci(weighted_gap(y, g, corner_weights(d.cid.values, rng, n)))
        out[key] = (est, lo, hi, int(g.sum()), int((~g).sum()))
    return out


# ---------- the four checks ----------

def design(d, angle=False, teams=False):
    cols = [np.ones(len(d)), (d.angle_to_man / 45.0).values if angle else (d.label == "ball").astype(float).values,
            d.sep0.values, d.lead0.values, (d.delivery == "crossed").astype(float).values]
    names = ["const", "per 45 deg" if angle else "ball-watching", "distance to man", "lead0", "crossed"]
    if teams:
        for t in sorted(d.team.unique())[1:]:
            cols.append((d.team == t).astype(float).values)
            names.append(f"team {t}")
    return np.column_stack(cols), names


def adjusted(D, rng):
    rows = []
    d = D[(D.goal_side_at_strike == 0) & D.label.isin(["ball", "both"])].dropna(subset=["sep0", "lead0"])
    y = d.man_goal_side.values
    W = corner_weights(d.cid.values, rng)
    for spec, teams in (("adjusted: distance, lead, delivery", False), ("adjusted: + defending team", True)):
        X, _ = design(d, teams=teams)
        est = ols(X, y)[1]
        lo, hi = ci(ols(X, y, W)[:, 1])
        rows.append(dict(check="1 adjusted model", spec=spec, estimate=est, lo=lo, hi=hi, n=len(d)))
    return rows


def dose(D, rng):
    rows = []
    d = D[D.goal_side_at_strike == 0].dropna(subset=["sep0", "lead0", "angle_to_man"])
    y = d.man_goal_side.values
    W = corner_weights(d.cid.values, rng)
    X, _ = design(d, angle=True)
    for spec, Xs in (("angle only", X[:, :2]), ("angle + distance, lead, delivery", X)):
        est = ols(Xs, y)[1]
        lo, hi = ci(ols(Xs, y, W)[:, 1])
        rows.append(dict(check="3 angle dose-response", spec=f"per 45 deg, {spec}", estimate=est, lo=lo, hi=hi,
                         n=len(d)))
    bins = pd.cut(d.angle_to_man, [0, 45, 90, 135, 180], include_lowest=True)
    for b, g in d.groupby(bins, observed=True):
        rows.append(dict(check="3 angle dose-response", spec=f"angle {int(b.left)} to {int(b.right)} deg: share",
                         estimate=g.man_goal_side.mean(), n=len(g)))
    return rows


def shuffles(D, rng):
    rows = []
    for key, d, col in (("H1", D, "goal_side_at_strike"), ("H2", D[D.goal_side_at_strike == 0], "man_goal_side")):
        d = d[d.label.isin(["ball", "both"])]
        g, y = (d.label == "ball").values, d[col].values
        rows.append(dict(check="4 shuffle test", spec=f"{key}: one-sided p, labels shuffled within corners",
                         estimate=y[g].mean() - y[~g].mean(), p=shuffle_p(y, g, d.cid.values, rng), n=len(d)))
    return rows


def sweep(ctx, rng):
    rows = []
    for v, r, mg, w in itertools.product(VIEWS, RADII, MARGINS, WINDOWS):
        D = relabel(ctx, v, r, mg, w)
        res = h1_h2(D, rng, n=1000)
        row = dict(view=v, radius=r, margin=mg, window_s=round(w / 25, 1))
        for k, (est, lo, hi, nb, nn) in res.items():
            row.update({f"{k}_gap": est, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_n_ball": nb, f"{k}_n_both": nn})
        rows.append(row)
    S = pd.DataFrame(rows)
    out = []
    for k in ("H1", "H2"):
        out.append(dict(check="2 threshold sweep", spec=f"{k}: settings with a positive gap",
                        estimate=float((S[f"{k}_gap"] > 0).mean()), n=len(S)))
        out.append(dict(check="2 threshold sweep", spec=f"{k}: settings whose 95% interval excludes 0",
                        estimate=float((S[f"{k}_lo"] > 0).mean()), n=len(S)))
        out.append(dict(check="2 threshold sweep", spec=f"{k}: gap, smallest to largest",
                        estimate=float(S[f"{k}_gap"].median()), lo=float(S[f"{k}_gap"].min()),
                        hi=float(S[f"{k}_gap"].max()), n=len(S)))
    return S, out


def main():
    rng = np.random.default_rng(11)
    ctx = contexts()
    D = relabel(ctx)
    base = h1_h2(D, rng)
    rows = [dict(check="0 baseline", spec=f"{k}: ball-watching minus sees both", estimate=e, lo=lo, hi=hi, n=nb + nn)
            for k, (e, lo, hi, nb, nn) in base.items()]
    rows += adjusted(D, rng) + dose(D, rng) + shuffles(D, rng)
    S, srows = sweep(ctx, rng)
    rows += srows
    T = pd.DataFrame(rows)
    T.to_csv(RES / "robustness.csv", index=False)
    S.to_csv(RES / "threshold_sweep.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_colwidth", 60):
        print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
