"""Corner leaderboard: every defender with at least 3 corners marking a man.

Ranked by how often he sees ball and man, shrunk toward the all-marker rate (a prior worth 5 readings), so a
2 of 3 does not outrank a 4 of 6 by luck alone. Bars show his raw mix of labels; right: how often his man got
goal-side within 1.5 s.

python3 -I corners/07_leaderboard.py [MIN_READINGS] -> figures/07_leaderboard.png, results/leaderboard.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import hc_style as H  # noqa: E402
from hc_style import S  # noqa: E402

RES = ROOT / "results"
COL = {"both": H.STEEL, "man": S.INK, "ball": S.CORAL, "neither": S.MUTED}
NAME = {"both": "Sees ball and man", "man": "Man-watching", "ball": "Ball-watching", "neither": "Sees neither"}
PRIOR = 5.0


def table(min_n):
    D = pd.read_csv(RES / "corner_defenders.csv")
    D = D[(~D.keeper) & D.label.isin(list(COL))]
    base = (D.label == "both").mean()
    g = D.groupby(["defender", "team"])
    T = g.size().rename("n").to_frame()
    for k in COL:
        T[k] = g.label.apply(lambda s, k=k: int((s == k).sum()))
    T["goal_side"] = g.man_goal_side.apply(lambda s: s.astype(float).mean())
    T["sees_both"] = T.both / T.n
    T["sees_both_shrunk"] = (T.both + PRIOR * base) / (T.n + PRIOR)
    T = T[T.n >= min_n].sort_values(["sees_both_shrunk", "n"], ascending=False).reset_index()
    T.insert(0, "rank", range(1, len(T) + 1))
    return T, base


def figure(T, base, min_n):
    n = len(T)
    fig, ax, fx, fy = H.page(12.0, 6.75, "Who sees ball and man at corners",
                             f"Defenders with at least {min_n} corners marking a man, two A-League matches. Ranked by "
                             "how often he sees both, shrunk toward the average so small samples do not top it by luck")
    top, bottom = 4.85, 1.2
    a = H.plot_axes(fig, 4.0, bottom, 4.6, top - bottom, grid=None)
    a.spines["left"].set_visible(False)
    a.spines["bottom"].set_visible(False)
    a.set_xticks([])
    a.set_yticks([])
    for i, r in T.iterrows():
        y = n - 1 - i
        left = 0.0
        for k in COL:
            w = r[k] / r.n
            if w:
                a.barh(y, w, left=left, color=COL[k], height=0.66, edgecolor=S.CANVAS, linewidth=1)
                if w >= 0.15:
                    a.text(left + w / 2, y, f"{r[k]}", ha="center", va="center", fontsize=7.6,
                           color="white" if k != "neither" else S.INK, family=S.SANS)
                left += w
        a.text(-0.03, y, f"{r['rank']}", ha="right", va="center", fontsize=8.6, color=S.MUTED, family=S.SANS,
               transform=a.get_yaxis_transform())
        a.text(-0.1, y, r.defender, ha="right", va="center", fontsize=9, color=S.INK, family=S.SANS,
               transform=a.get_yaxis_transform())
        ax.text(fx(0.75), fy(bottom + (y + 0.7) * (top - bottom) / (n + 0.6)), r.team, va="center", fontsize=8,
                color=S.MUTED, family=S.SANS, transform=ax.transAxes)
        a.text(1.06, y, f"{r.n}", ha="center", va="center", fontsize=8.8, color=S.INK, family=S.SANS)
        H.bold(a.text(1.3, y, f"{r.sees_both_shrunk:.0%}", ha="center", va="center", fontsize=9, color=H.STEEL,
                      family=S.SANS), 0.3)
        gs = r.goal_side
        a.text(1.58, y, "n/a" if pd.isna(gs) else f"{gs:.0%}", ha="center", va="center", fontsize=8.8,
               color=S.CORAL if gs >= 0.6 else S.INK, family=S.SANS)
    a.axvline(base, color=S.INK, linewidth=0.8, linestyle=(0, (2, 2)), zorder=0)
    a.set_xlim(0, 1)
    a.set_ylim(-0.7, n - 0.1)
    for x_, t in ((1.06, "CORNERS"), (1.3, "SEES BOTH\n(shrunk)"), (1.58, "HIS MAN\nGOAL-SIDE")):
        H.bold(a.text(x_, n + 0.05, t, ha="center", va="bottom", fontsize=7.6, color=S.MUTED, family=S.SANS,
                      linespacing=1.2), 0.25)
    H.bold(a.text(0, n + 0.05, "WHAT HE SAW AT EACH CORNER", ha="left", va="bottom", fontsize=7.6, color=S.MUTED,
                  family=S.SANS), 0.25)
    x = 0.75
    for k in COL:
        ax.add_patch(Circle((fx(x + 0.06), fy(0.74)), fx(0.055), transform=ax.transAxes, color=COL[k]))
        ax.text(fx(x + 0.17), fy(0.74), NAME[k], transform=ax.transAxes, fontsize=8, color=S.INK, family=S.SANS,
                va="center")
        x += 0.42 + 0.068 * len(NAME[k])
    ax.text(1 - fx(0.32), fy(0.74), f"Dashed line = all markers ({base:.0%} see both). His man goal-side = within 1.5 s. "
            "Two matches: a shortlist for video, not a rating.", transform=ax.transAxes, fontsize=7.8, color=S.MUTED, family=S.SANS,
            va="center", ha="right")
    return H.save(fig, "07_leaderboard")


def main(argv):
    min_n = int(argv[1]) if len(argv) > 1 else 3
    T, base = table(min_n)
    T.to_csv(RES / "leaderboard.csv", index=False)
    print(T.round(2).to_string(index=False))
    figure(T, base, min_n)


if __name__ == "__main__":
    main(sys.argv)
