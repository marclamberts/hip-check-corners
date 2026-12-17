"""The corner results as skillcornerviz's standard plots (github.com/SkillCorner/skillcornerviz, MIT), redrawn in
plain matplotlib with the same parameters, so nothing extra has to be installed:

  sc_bar_sees_both.png    bar_plot.plot_bar_chart    grey bars, top three in PHYSICAL PITCH green, bold values
  sc_scatter.png          scatter_plot.plot_scatter  sees both vs his man goal-side, dashed sample averages
  sc_summary_table.png    summary_table (percentiles) green >= 80th, red <= 20th, percentile bars, rules

python3 -I corners/09_skillcorner_charts.py [MIN_READINGS] -> figures/skillcorner/
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HIPCHECK_STYLE"] = "skillcorner"
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import hc_style as H  # noqa: E402
from hc_style import S  # noqa: E402

RES = ROOT / "results"
DPI = 300
SRC = ("Data: SkillCorner, A-League 2024/25 tracking + body pose (2 matches). Markers at the corner strike, at least "
       "{n} corners. Analysis: Marc Lamberts.")
STROKE_W = [pe.withStroke(linewidth=1.5, foreground="white")]


def table(min_n):
    D = pd.read_csv(RES / "corner_defenders.csv")
    D = D[(~D.keeper) & D.label.isin(["both", "ball", "man", "neither"])]
    g = D.groupby(["defender", "team"])
    T = g.size().rename("n").to_frame()
    for k in ("both", "ball", "man", "neither"):
        T[k] = g.label.apply(lambda s, k=k: (s == k).mean())
    T["goal_side"] = g.man_goal_side.apply(lambda s: s.astype(float).mean())
    base = (D.label == "both").mean()
    T["both_shrunk"] = (T.both * T.n + 5 * base) / (T.n + 5)
    return T[T.n >= min_n].reset_index(), D


def finish(fig, name, min_n):
    fig.text(0.01, 0.012, SRC.format(n=min_n), fontsize=5.5, color=S.MUTED, family=S.SANS, ha="left")
    H.OUT.mkdir(parents=True, exist_ok=True)
    p = H.OUT / f"{name}.png"
    fig.savefig(p, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(p)


def bar(T, min_n, top=3):
    T = T.sort_values("both_shrunk")
    fig, ax = plt.subplots(figsize=(8, 5.2))
    fig.patch.set_facecolor("white")
    hi = set(T.nlargest(top, "both_shrunk").defender)
    cols = [S.PRIMARY if d in hi else S.BASE for d in T.defender]
    ax.barh(range(len(T)), T.both_shrunk * 100, color=cols, edgecolor=None, lw=0.5, zorder=3, height=0.8)
    ax.set_yticks(range(len(T)))
    ax.set_yticklabels([f"{d} | {t}" for d, t in zip(T.defender, T.team)])
    for lab, d in zip(ax.get_yticklabels(), T.defender):
        lab.set_fontweight("bold" if d in hi else "normal")
        lab.set_color(S.INK)
    for i, (d, v) in enumerate(zip(T.defender, T.both_shrunk * 100)):
        on = d in hi
        ax.text(v - 0.8, i, f"{v:.0f} %", ha="right", va="center", fontsize=7, fontweight="bold",
                color="white" if on else S.INK, zorder=6,
                path_effects=[pe.withStroke(linewidth=0.75, foreground=S.INK if on else S.BASE)])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_color("none")
    ax.spines["left"].set_color(S.INK)
    ax.spines["left"].set_zorder(10)
    ax.tick_params(axis="both", labelsize=7, colors=S.INK)
    ax.grid(color=S.INK, axis="both", linestyle="--", linewidth=0.5, alpha=0.25, zorder=1)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    ax.set_xlim(0, 70)
    ax.set_xlabel("Sees ball and man at the corner strike (shrunk toward the average)", fontweight="bold",
                  fontsize=7, color=S.INK)
    ax.set_title("Who sees ball and man at corners", fontweight="normal", color=S.INK, fontsize=11)
    plt.tight_layout()
    finish(fig, "sc_bar_sees_both", min_n)


def scatter(T, min_n, highlight=("P. Kikianis", "F. Talladira", "B. Vriends", "J. Yull")):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.patch.set_facecolor("white")
    x, y = T.both * 100, T.goal_side * 100
    base = ~T.defender.isin(highlight)
    ax.scatter(x[base], y[base], c=S.BASE, edgecolor="white", alpha=0.5, lw=0.5, s=100, zorder=3)
    ax.scatter(x[~base], y[~base], c=S.PRIMARY, edgecolor="white", alpha=1, lw=0.5, s=100, zorder=5)
    # labels: highlighted players plus the extremes, bold, white stroke (scatter_plot annotation style)
    lab = T[~base | (T.both >= 0.99) | (T.both == 0)].copy()
    lab["dup"] = lab.groupby([lab.both.round(3), lab.goal_side.round(3)]).cumcount()
    for r in lab.itertuples():
        ax.annotate(r.defender, (r.both * 100, r.goal_side * 100), xytext=(9, 4 - 10 * r.dup),
                    textcoords="offset points", fontsize=6, fontweight="bold", color=S.INK, zorder=6, ha="left",
                    path_effects=STROKE_W)
    ax.axvline(x.mean(), color=S.INK, alpha=0.6, lw=1, linestyle="--", zorder=3, label="Sample Average")
    ax.axhline(y.mean(), color=S.INK, alpha=0.6, lw=1, linestyle="--", zorder=3)
    for s in ("top", "right", "left"):
        ax.spines[s].set_color("none")
    ax.spines["bottom"].set_color(S.INK)
    ax.tick_params(axis="x", labelsize=7, colors=S.INK)
    ax.tick_params(axis="y", labelsize=7, colors=S.INK, length=0)
    ax.grid(axis="both", color=S.INK, alpha=0.2, lw=0.5, linestyle="--")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    ax.set_xlim(-8, 112)
    ax.set_ylim(-8, 112)
    ax.set_xlabel("Sees ball and man at the strike", fontweight="bold", fontsize=7, color=S.INK)
    ax.set_ylabel("His man goal-side within 1.5 s", fontweight="bold", fontsize=7, color=S.INK)
    for tx, ty, t, ha, va in ((110, 110, "Sees both, still beaten", "right", "top"),
                              (-6, 110, "Ball-watching, beaten", "left", "top"),
                              (110, -6, "Sees both, holds his man", "right", "bottom"),
                              (-6, -6, "Ball-watching, holds his man", "left", "bottom")):
        ax.text(tx, ty, t, fontsize=6, color=S.INK, ha=ha, va=va, path_effects=STROKE_W)
    lg = ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6, facecolor="white", edgecolor="white",
                   framealpha=0.6, labelcolor=S.INK)
    lg.set_zorder(10)
    ax.set_title("Seeing ball and man against losing him", weight="bold", color=S.INK, pad=15, fontsize=11)
    plt.tight_layout()
    finish(fig, "sc_scatter", min_n)


def summary(T, min_n):
    cols = [("both", "Sees ball and man", True), ("ball", "Ball-watching", False), ("man", "Man-watching", None),
            ("goal_side", "His man goal-side", False)]
    T = T.sort_values("both_shrunk", ascending=False).reset_index(drop=True)
    n = len(T)
    fs = 7 if n <= 9 else (6.5 if n <= 12 else 6)
    fig, ax = plt.subplots(figsize=(10, 0.5 + 0.235 * (n + 1)))
    fig.patch.set_facecolor("white")
    ax.set_xlim(-0.5, 3.4 + 3 * len(cols))
    ax.set_ylim(n + 0.2, -1.4)
    ax.axis("off")
    xs = [4.4 + 3 * j for j in range(len(cols))]
    ax.text(-0.4, -0.7, "Player", fontsize=fs, fontweight="bold", color=S.INK, va="center")
    ax.text(3.0, -0.7, "Corners", fontsize=fs, fontweight="bold", color=S.INK, va="center", ha="center")
    for x, (_, name, _) in zip(xs, cols):
        ax.text(x, -0.7, name, fontsize=fs, fontweight="bold", color=S.INK, va="center", ha="center")
    ax.plot([-0.5, xs[-1] + 1.5], [-0.2, -0.2], color=S.INK, lw=1.5)
    ax.plot([-0.5, xs[-1] + 1.5], [n - 0.2 + 0.2, n - 0.2 + 0.2], color=S.INK, lw=1.5)
    for i, r in T.iterrows():
        y = i + 0.3
        ax.text(-0.4, y, f"{r.defender}  ·  {r.team}", fontsize=fs, fontweight="bold", color=S.INK, va="center")
        ax.text(3.0, y, f"{r.n}", fontsize=fs, color=S.INK, va="center", ha="center")
        for x, (k, _, up) in zip(xs, cols):
            v = r[k]
            pct = T[k].rank(pct=True, method="average")[i] * 100
            good = pct if up else (100 - pct if up is False else 50)
            col = S.PRIMARY if good >= 80 else (S.RED if good <= 20 else S.INK)
            bc = col if col != S.INK else S.DARK
            ax.add_patch(Rectangle((x - 1, i - 0.05), 2 * pct / 100, 0.7, fc=bc, edgecolor="black", lw=0.3,
                                   alpha=0.1))
            ax.text(x, y, "n/a" if pd.isna(v) else f"{v * 100:.0f} %", fontsize=fs, va="center", ha="center",
                    color=col, fontweight="bold" if col != S.INK else "normal")
        if i < n - 1:
            ax.plot([-0.5, xs[-1] + 1.5], [i + 0.8] * 2, color=S.DARK, lw=0.5, alpha=0.5)
    ax.set_title("Corner markers: summary table", fontweight="bold", color=S.INK, fontsize=11, loc="left")
    fig.text(0.99, 0.012, "Green = best 20 % of these markers, red = worst 20 %. Bar = percentile.", fontsize=5.5,
             color=S.MUTED, family=S.SANS, ha="right")
    finish(fig, "sc_summary_table", min_n)


def main(argv):
    min_n = int(argv[1]) if len(argv) > 1 else 3
    plt.rcParams["font.family"] = S.SANS
    T, _ = table(min_n)
    bar(T, min_n)
    scatter(T, min_n)
    summary(T, min_n)


if __name__ == "__main__":
    main(sys.argv)
