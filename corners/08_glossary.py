"""Glossary: every term used in the corner figures, cards and leaderboard, with two small diagrams
(what is in view, and what goal-side means).

python3 -I corners/08_glossary.py -> figures/08_glossary.png
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, Rectangle, Wedge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hc_style as H  # noqa: E402
from hc_style import S  # noqa: E402

W, HGT = 12.0, 8.4
UP = HGT - 6.75                      # everything below the header moves up by this
TERMS = [
    ("The strike", "The frame the corner is kicked: the first moment the ball leaves the corner area faster "
                   "than 8 m/s. Every label is read at this frame."),
    ("Chest direction", "The way his chest points, from body pose: at right angles to the line through his "
                        "shoulders and hips. Drawn as a bar (shoulders) and an arrow (chest)."),
    ("In view", "Within 90 degrees either side of where his chest points: the half of the pitch he can see "
                "without turning."),
    ("His man", "The attacker nearest to him at the strike, if one is within 6 m."),
    ("Marker", "An outfield defender who has a man at the strike. Goalkeepers are left out."),
    ("Sees ball and man", "Ball and his man are both in view."),
    ("Ball-watching", "Ball in view, his man out of view (usually behind him)."),
    ("Man-watching", "His man in view, ball out of view."),
    ("Sees neither", "Neither ball nor man in view."),
    ("No attacker within 6 m", "Nobody to mark at the strike, so no label. Counted apart."),
    ("Goal-side", "Nearer to the centre of the goal. His man is goal-side when he is more than 0.5 m nearer "
                  "the goal centre than the defender is: the defender has lost the inside position."),
    ("Goal-side within 1.5 s", "His man gets goal-side at any moment in the 1.5 s after the strike: the time "
                               "a cross takes to arrive."),
    ("Crossed / short", "Crossed: the ball is inside the penalty box within 1.5 s. Otherwise short."),
    ("Separation gain", "How much the gap between him and his man grows in the first second (metres)."),
    ("Zone control", "Share of the zone from the six-yard box to the penalty spot that the defenders would "
                     "reach first (pitch control)."),
    ("Turn penalty", "Extra time a player needs to move toward a spot behind his chest. 74 ms, measured from "
                     "open play in the two matches."),
    ("Shrunk share", "Leaderboard only: his share pulled toward the all-marker average, as if he had 5 extra "
                     "average readings, so a small sample cannot top the table by luck."),
]


def diagram_view(fig):
    a = fig.add_axes([0.75 / W, (2.95 + UP) / HGT, 3.1 / W, 1.95 / HGT])
    a.set_xlim(-4, 4)
    a.set_ylim(-2.2, 2.9)
    a.set_aspect("equal")
    a.axis("off")
    a.add_patch(Wedge((0, 0), 2.7, 0, 180, facecolor=H.STEEL, alpha=0.14, edgecolor="none"))
    a.plot([-2.7, 2.7], [0, 0], color=H.STEEL, linewidth=0.8, linestyle=(0, (2, 2)))
    a.plot([-0.75, 0.75], [0, 0], color=S.INK, linewidth=3, solid_capstyle="round", zorder=5)
    a.annotate("", (0, 1.25), (0, 0), arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=1.3), zorder=5)
    a.add_patch(Circle((0, 0), 0.28, facecolor=H.STEEL, edgecolor=S.INK, linewidth=1, zorder=6))
    a.add_patch(Circle((-1.6, 1.6), 0.2, facecolor="white", edgecolor=S.INK, linewidth=1, zorder=6))
    a.text(-1.6, 2.05, "ball: in view", ha="center", fontsize=7.8, color=S.INK, family=S.SANS)
    a.add_patch(Circle((1.5, -1.3), 0.24, facecolor=S.CORAL, edgecolor=S.INK, linewidth=0.8, zorder=6))
    a.text(1.5, -1.95, "his man: out of view", ha="center", fontsize=7.8, color=S.INK, family=S.SANS)
    a.text(2.75, 0.15, "90°", fontsize=7.6, color=H.STEEL, family=S.SANS)
    a.text(-2.75, 0.15, "90°", fontsize=7.6, color=H.STEEL, family=S.SANS, ha="right")
    return a


def diagram_goalside(fig):
    a = fig.add_axes([0.75 / W, (0.55 + UP) / HGT, 3.1 / W, 1.85 / HGT])
    a.set_xlim(-4, 4)
    a.set_ylim(-0.6, 4.3)
    a.set_aspect("equal")
    a.axis("off")
    a.plot([-4, 4], [4, 4], color=S.INK, linewidth=1)
    a.add_patch(Rectangle((-1.2, 4.0), 2.4, 0.22, facecolor=S.INK, edgecolor="none"))
    g = np.array([0, 4.0])
    a.scatter(*g, s=16, color=S.INK, zorder=6)
    d, m = np.array([-0.9, 0.6]), np.array([0.9, 1.9])
    for p, col in ((d, H.STEEL), (m, S.CORAL)):
        a.plot(*zip(p, g), color=col, linewidth=1.2, linestyle=(0, (3, 2)), zorder=3)
        a.add_patch(Circle(p, 0.26, facecolor=col, edgecolor=S.INK, linewidth=0.9, zorder=6))
    a.text(-1.4, 0.35, f"defender\n{np.linalg.norm(d - g):.1f} m", ha="right", va="center", fontsize=7.8,
           color=S.INK, family=S.SANS, linespacing=1.15)
    a.text(1.4, 1.75, f"his man\n{np.linalg.norm(m - g):.1f} m", ha="left", va="center", fontsize=7.8,
           color=S.INK, family=S.SANS, linespacing=1.15)
    a.text(0.18, 3.55, "goal centre", fontsize=7.4, color=S.MUTED, family=S.SANS)
    return a


def main():
    fig, ax, fx, fy = H.page(W, HGT, "Glossary",
                             "The words used in the Hip Check 3.0 figures, player cards and leaderboard")
    diagram_view(fig)
    diagram_goalside(fig)
    H.bold(ax.text(fx(0.75), fy(5.12 + UP), "IN VIEW", transform=ax.transAxes, fontsize=7.8, color=S.MUTED,
                   family=S.SANS), 0.25)
    H.bold(ax.text(fx(0.75), fy(2.68 + UP), "GOAL-SIDE: HIS MAN IS NEARER THE GOAL", transform=ax.transAxes,
                   fontsize=7.8, color=S.MUTED, family=S.SANS), 0.25)
    cols, colw, top, line, gap = (4.35, 8.15), 56, 5.12 + UP, 0.158, 0.1
    split = 9
    for c, chunk in enumerate((TERMS[:split], TERMS[split:])):
        y = top
        for term, text in chunk:
            H.bold(ax.text(fx(cols[c]), fy(y), term, transform=ax.transAxes, fontsize=8.8, color=S.INK,
                           family=S.SANS, va="top"), 0.4)
            y -= line + 0.02
            for ln in textwrap.wrap(text.replace(" s", "\u00a0s").replace(" m", "\u00a0m").replace(" ms", "\u00a0ms"), colw):
                ax.text(fx(cols[c]), fy(y), ln, transform=ax.transAxes, fontsize=8, color=S.INK, family=S.SANS,
                        va="top")
                y -= line
            y -= gap
        print(f"column {c + 1} ends at y={y:.2f} in")
    return H.save(fig, "08_glossary")


if __name__ == "__main__":
    main()
