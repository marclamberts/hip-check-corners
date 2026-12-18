"""Hypothesis tests and the results figure.

H1  Ball-watching markers are more often already beaten at the strike (his man goal-side).
H2  Among men not yet goal-side, a ball-watcher's man gets goal-side more often within 1.5 s.
H3  A ball-watcher's man gains more separation in 1 s (adjusted for separation at the strike).
H4  Facing the wrong way costs the defending team space near goal (pitch control with a turn penalty).

Each test compares ball-watching with sees-ball-and-man. Intervals: 4,000 resamples of whole corners, because
the defenders at one corner are not independent.

python3 -I corners/05_outcomes.py -> results/outcomes.csv, figures/05_results.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import hc_style as H  # noqa: E402
from hc_style import S  # noqa: E402

RES = ROOT / "results"
RNG = np.random.default_rng(7)
B = 4000
COL = {"both": H.STEEL, "ball": S.CORAL, "man": S.INK, "neither": S.MUTED}
NAME = {"both": "Sees ball and man", "ball": "Ball-watching", "man": "Man-watching", "neither": "Sees neither"}
COLS = {"H1": "goal_side_at_strike", "H2": "man_goal_side", "H3": "sep_gain"}


def load():
    D = pd.read_csv(RES / "corner_defenders.csv")
    D = D[(~D.keeper) & D.label.isin(list(COL))].copy()
    for c in ("goal_side_at_strike", "man_goal_side"):
        D[c] = D[c].astype(float)
    D["cid"] = D.match_id.astype(str) + "-" + D.corner.astype(str)
    return D


def gap(d, col):
    return d[d.label == "ball"][col].mean() - d[d.label == "both"][col].mean()


def adj_gap(d):
    """Ball-watching minus sees-both in separation gain, adjusted for separation at the strike (OLS)."""
    d = d[d.label.isin(["ball", "both"])].dropna(subset=["sep_gain", "sep0"])
    X = np.c_[np.ones(len(d)), (d.label == "ball").astype(float), d.sep0]
    return float(np.linalg.lstsq(X, d.sep_gain.values, rcond=None)[0][1])


def stats(D):
    return {"H1": gap(D, "goal_side_at_strike"),
            "H2": gap(D[D.goal_side_at_strike == 0], "man_goal_side"),
            "H3": adj_gap(D)}


def boot(D):
    ids = D.cid.unique()
    groups = {c: g for c, g in D.groupby("cid")}
    draws = []
    for _ in range(B):
        d = pd.concat([groups[c] for c in RNG.choice(ids, len(ids))], ignore_index=True)
        draws.append(stats(d))
    return pd.DataFrame(draws)


def figure(D, T):
    fig, ax, fx, fy = H.page(12.0, 6.75, "Ball-watching markers lose their man",
                             "Every outfield defender marking a man when a corner is struck, two A-League matches. "
                             "Left: how often his man is goal-side of him. Right: escapes by the angle between chest and man")
    a = H.plot_axes(fig, 2.45, 1.45, 4.5, 2.95, grid="x")
    keys = ["both", "man", "ball", "neither"]
    for i, k in enumerate(keys):
        d = D[D.label == k]
        y = len(keys) - 1 - i
        g0, g1 = d.goal_side_at_strike.mean(), d.man_goal_side.mean()
        a.plot([g0, g1], [y, y], color=COL[k], linewidth=2.2, solid_capstyle="round", zorder=2)
        a.scatter([g0], [y], s=55, facecolor=S.CANVAS, edgecolor=COL[k], linewidth=2, zorder=3)
        a.scatter([g1], [y], s=70, color=COL[k], zorder=3)
        a.text(-0.03, y, f"{NAME[k]}  (n = {len(d)})", ha="right", va="center", fontsize=9, color=S.INK,
               family=S.SANS, transform=a.get_yaxis_transform())
        a.text(g1 + 0.03, y, f"{g1:.0%}", va="center", fontsize=9, color=COL[k], family=S.SANS)
    a.set_xlim(0, 1)
    a.set_ylim(-0.6, len(keys) - 0.4)
    a.set_yticks([])
    a.set_xticks([0, 0.25, 0.5, 0.75, 1])
    a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    H.label(a, "his man goal-side of him")
    H.bold(ax.text(fx(0.75), 1 - fy(1.95), "WHO GETS GOAL-SIDE", transform=ax.transAxes, fontsize=9.5,
                   color=S.INK, family=S.SANS, va="center"), 0.4)
    ax.text(fx(0.75), 1 - fy(2.2), "open dot = at the strike, filled = within 1.5 s", transform=ax.transAxes,
            fontsize=8.5, color=S.MUTED, family=S.SANS, va="center")

    b = H.plot_axes(fig, 7.95, 1.45, 3.55, 2.95, grid="y")
    nn = D[(D.goal_side_at_strike == 0)].dropna(subset=["angle_to_man"])
    bins = pd.cut(nn.angle_to_man, [0, 45, 90, 135, 180], include_lowest=True)
    g = nn.groupby(bins, observed=False).man_goal_side.agg(["mean", "size"]).reset_index(drop=True)
    for i, (v, n) in enumerate(zip(g["mean"], g["size"])):
        col = H.STEEL if i < 2 else S.CORAL
        b.bar(i, v, width=0.62, color=col)
        b.text(i, v + 0.025, f"{v:.0%}", ha="center", fontsize=9.5, color=col, family=S.SANS)
    b.axvline(1.5, color=S.INK, linewidth=0.9, linestyle=(0, (3, 3)))
    b.text(1.56, 0.66, "edge of view", fontsize=8, color=S.INK, family=S.SANS)
    b.set_xticks(range(4))
    b.set_xticklabels([f"{lab}\nn = {n}" for lab, n in zip(("0-45°", "45-90°", "90-135°", "135-180°"), g["size"])],
                      fontsize=8)
    b.set_ylim(0, 0.75)
    b.set_yticks([0, 0.25, 0.5, 0.75])
    b.set_yticklabels(["0%", "25%", "50%", "75%"])
    H.label(b, "angle between chest and man")
    H.bold(ax.text(fx(7.95), 1 - fy(1.95), "THE FURTHER BEHIND, THE MORE ESCAPE", transform=ax.transAxes,
                   fontsize=9.5, color=S.CORAL, family=S.SANS, va="center"), 0.4)
    ax.text(fx(7.95), 1 - fy(2.2), "men not goal-side at the strike: share who get there in 1.5 s",
            transform=ax.transAxes, fontsize=8.5, color=S.MUTED, family=S.SANS, va="center")
    h2 = T.loc["H2"]
    ax.text(fx(0.75), fy(0.8),
            f"Men not yet goal-side at the strike: a ball-watcher's man escapes {h2.ball:.0%} of the time, "
            f"against {h2.both:.0%} ({100 * h2.estimate:+.0f} points, 95% CI {100 * h2.lo:+.0f} to "
            f"{100 * h2.hi:+.0f}, resampling whole corners). Robustness: corners/10_robustness.py.",
            transform=ax.transAxes, fontsize=8, color=S.MUTED, family=S.SANS, va="center")
    return H.save(fig, "05_results")


def main():
    D = load()
    est, bt = stats(D), boot(D)
    nn = D[D.goal_side_at_strike == 0]
    rows = []
    for k, lab in (("H1", "man goal-side at the strike"), ("H2", "man gets goal-side within 1.5 s (not at strike)"),
                   ("H3", "separation gain in 1 s, adjusted (m)")):
        src, col = (nn if k == "H2" else D), COLS[k]
        rows.append(dict(test=k, outcome=lab, ball=src[src.label == "ball"][col].mean(),
                         both=src[src.label == "both"][col].mean(), n_ball=int((src.label == "ball").sum()),
                         n_both=int((src.label == "both").sum()), estimate=est[k], lo=bt[k].quantile(0.025),
                         hi=bt[k].quantile(0.975), p_le0=float((bt[k] <= 0).mean())))
    sw = pd.read_csv(RES / "turn_penalty_sweep.csv")
    z = sw[sw.beta_ms.round() == 74].zone_def_loss_pp
    rows.append(dict(test="H4", outcome="zone control lost at 74 ms (pp; lo/hi = min/max over corners)",
                     estimate=z.mean(), lo=z.min(), hi=z.max(), n_ball=len(z)))
    T = pd.DataFrame(rows).set_index("test")
    T.to_csv(RES / "outcomes.csv")
    print(T.round(3).to_string())
    figure(D, T)


if __name__ == "__main__":
    main()
