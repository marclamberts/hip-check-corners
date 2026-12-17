"""Corner card per defender: what he saw at every corner he defended, and whether his man got goal-side.

Top: four tiles (corners marking a man, sees ball and man, ball-watching, his man goal-side within 1.5 s), each
against all markers. Bottom: one small box diagram per corner, as it was when the corner was struck.

python3 -I corners/06_player_cards.py ["Name" ...] -> figures/06_card_<name>.png
Default: the four defenders with the most corner readings.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import hc_style as H  # noqa: E402
from hc_style import S  # noqa: E402


def mod(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C01 = mod("c01", "01_corners.py")
F02 = mod("f02", "02_figures.py")
RES = ROOT / "results"
W, HGT = 12.0, 6.75


def slug(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def scenes(rows):
    """Rebuild each corner the player defended: {(match, corner): (sides, ball, sign, L, names)}."""
    out = {}
    C = pd.read_csv(RES / "corners.csv")
    for mid, g in rows.groupby("match_id"):
        m, team, names, tn, gk, on = C01.meta(mid)
        A = C01.arrays(mid)
        f = pd.read_parquet(ROOT / "data" / "derived" / f"full_{mid}.parquet", columns=["pose_frame", "ball_x", "ball_y"])
        b = f.drop_duplicates("pose_frame").set_index("pose_frame").reindex(A["idx"])
        A["bx"], A["by"] = b.ball_x.values, b.ball_y.values
        found = {c["pf"]: c for c in C01.find_corners(mid, A, m)}
        for n in g.corner:
            pf = int(C[(C.match_id == mid) & (C.corner == n)].pose_frame.iloc[0])
            c = found[pf]
            sides = C01.setup(mid, A, c, team, {}, on)       # goalkeepers are not needed for the card
            out[(mid, n)] = (sides, np.array([c["flag_x"], c["flag_y"]]), np.sign(c["flag_x"]),
                             m["pitch_length"] / 2, names)
    return out


def tile(ax, fx, fy, x, w, value, label, ref, col):
    ax.add_patch(FancyBboxPatch((fx(x), fy(4.32)), fx(w), fy(0.72), boxstyle="round,pad=0,rounding_size=0.008",
                                transform=ax.transAxes, facecolor="white", edgecolor=S.HAIR, linewidth=0.8,
                                alpha=0.7))
    H.bold(ax.text(fx(x + 0.18), fy(4.8), value, transform=ax.transAxes, fontsize=19, color=col, family=S.SANS,
                   va="center"), 0.6)
    ax.text(fx(x + 0.18), fy(4.5), label, transform=ax.transAxes, fontsize=8.4, color=S.INK, family=S.SANS,
            va="center")
    ax.text(fx(x + w - 0.15), fy(4.8), ref, transform=ax.transAxes, fontsize=8, color=S.MUTED, family=S.SANS,
            va="center", ha="right")


def mini(fig, ax, fx, fy, x0, y0, w, h, r, scene, pid):
    sides, ball, sign, L, names = scene
    lim = (-22, 22, L - 18.5, L + 1.2)
    pa = fig.add_axes([x0 / W, y0 / HGT, w / W, h / HGT])
    pa.set_xlim(lim[0], lim[1])
    pa.set_ylim(lim[2], lim[3])
    pa.set_aspect("equal")
    pa.axis("off")
    F02.draw_box(pa, L)
    for lab, s in (("att", sides["att"]), ("def", sides["def"])):
        for q, p, fa in zip(s["ids"], s["pos"], s["face"]):
            v = F02.to_view(p, sign)[0]
            if not (lim[0] < v[0] < lim[1] and lim[2] < v[1] < lim[3]) or q == pid:
                continue
            man = lab == "att" and r.man_id == q
            pa.scatter(*v, s=26 if man else 10, color=H.ATT if lab == "att" else S.MUTED2,
                       edgecolor=S.INK if man else "none", linewidth=0.7, alpha=1 if man else 0.6, zorder=4 if man else 3)
    i = list(sides["def"]["ids"]).index(pid)
    v = F02.to_view(sides["def"]["pos"][i], sign)[0]
    fa = sides["def"]["face"][i]
    col = F02.COL[r.label]
    if pd.notna(r.man_id):
        j = list(sides["att"]["ids"]).index(int(r.man_id))
        mv = F02.to_view(sides["att"]["pos"][j], sign)[0]
        pa.plot(*zip(v, mv), color=col, linewidth=1.1, linestyle=(0, (2, 1.5)), zorder=4)
    u = F02.to_view(F02.unit(fa), 1)[0] * sign
    n = np.array([-u[1], u[0]])
    pa.plot(*zip(v - n * 1.5, v + n * 1.5), color=S.INK, linewidth=2.4, zorder=6, solid_capstyle="round")
    pa.annotate("", v + u * 3.0, v, arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=1.0), zorder=6)
    pa.scatter(*v, s=40, color=col, edgecolor=S.INK, linewidth=0.9, zorder=7)
    bv = np.clip(F02.to_view(ball, sign)[0], [lim[0] + 0.8, lim[2]], [lim[1] - 0.8, lim[3] - 0.6])
    pa.scatter(*bv, s=22, facecolor="white", edgecolor=S.INK, linewidth=0.9, zorder=7)
    # caption
    H.bold(ax.text(fx(x0), fy(y0 + h + 0.12), f"{r.attacking} {r.minute:.0f}'  ·  {r.delivery}",
                   transform=ax.transAxes, fontsize=8.4, color=S.INK, family=S.SANS, va="center"), 0.25)
    if pd.isna(r.man_goal_side):
        gs = ""
    elif r.goal_side_at_strike:
        gs = "his man already goal-side at the strike"
    else:
        gs = "his man got goal-side" if r.man_goal_side else "kept goal-side"
    ax.text(fx(x0), fy(y0 - 0.1), f"{F02.SHORT[r.label]}" + (f"  ·  {gs}" if gs else ""), transform=ax.transAxes,
            fontsize=8, color=col if r.label != "free" else S.MUTED, family=S.SANS, va="center")


def card(name, D, C):
    rows = D[D.defender == name].merge(C[["match_id", "corner", "attacking"]], on=["match_id", "corner"])
    rows = rows.sort_values(["match_id", "minute"]).head(6)
    team = rows.team.iloc[0]
    mk = rows[rows.label != "free"]
    allm = D[(~D.keeper) & (D.label != "free")]
    fig, ax, fx, fy = H.page(W, HGT, f"{name} at corners",
                             f"{team}  ·  every corner he defended in the two matches, as it was when the ball was "
                             "struck. Bar = shoulders, arrow = chest, dashed line = his man")
    share = lambda d, k: (d.label == k).mean() if len(d) else np.nan  # noqa: E731
    gs = lambda d: d.man_goal_side.astype(float).mean() if d.man_goal_side.notna().any() else np.nan  # noqa: E731
    tiles = [(f"{len(mk)} of {len(rows)}", "corners marking a man", "", S.INK),
             (f"{share(mk, 'both'):.0%}", "sees ball and man", f"all markers {share(allm, 'both'):.0%}", H.STEEL),
             (f"{share(mk, 'ball'):.0%}", "ball-watching", f"all markers {share(allm, 'ball'):.0%}", S.CORAL),
             (f"{gs(mk):.0%}" if np.isfinite(gs(mk)) else "n/a", "his man goal-side within 1.5 s",
              f"all markers {gs(allm):.0%}", S.INK)]
    tw, gap = 2.55, 0.27
    for i, (v, lab, ref, col) in enumerate(tiles):
        tile(ax, fx, fy, 0.75 + i * (tw + gap), tw, v, lab, ref, col)
    sc = scenes(rows)
    pid = int(rows.defender_id.iloc[0])
    h = 1.2
    w = h * 44 / 19.7                                   # box view drawn at equal aspect
    gapx = (W - 0.75 - 0.32 - 3 * w) / 2
    for i, r in enumerate(rows.itertuples()):
        x0 = 0.75 + (i % 3) * (w + gapx)
        y0 = 2.82 - (i // 3) * 1.68
        mini(fig, ax, fx, fy, x0, y0, w, h, r, sc[(r.match_id, r.corner)], pid)
    x = 0.75
    for k in ("both", "ball", "man", "neither", "free"):
        ax.add_patch(Circle((fx(x + 0.06), fy(0.7)), fx(0.05), transform=ax.transAxes, color=F02.COL[k]))
        ax.text(fx(x + 0.16), fy(0.7), F02.SHORT[k], transform=ax.transAxes, fontsize=7.8, color=S.INK,
                family=S.SANS, va="center")
        x += 0.4 + 0.066 * len(F02.SHORT[k])
    ax.text(1 - fx(0.32), fy(0.7), f"{H.ATT_NAME} = attackers, white ring = ball. Two matches: clips to watch, not a rating.",
            transform=ax.transAxes, fontsize=7.8, color=S.MUTED, family=S.SANS, va="center", ha="right")
    return H.save(fig, f"06_card_{slug(name)}")


def main(argv):
    D = pd.read_csv(RES / "corner_defenders.csv")
    D = D[~D.keeper]
    C = pd.read_csv(RES / "corners.csv")
    names = argv[1:] or (D[D.label != "free"].groupby("defender").size().sort_values(ascending=False)
                         .head(4).index.tolist())
    for nm in names:
        if nm not in set(D.defender):
            sys.exit(f"no corner readings for {nm!r}")
        card(nm, D, C)


if __name__ == "__main__":
    main(sys.argv)
