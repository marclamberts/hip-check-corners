"""Animated GIF of one corner: what each defender sees, from 2 s before the delivery to 2.5 s after.

Every frame relabels each defender in his box (sees ball and man / ball-watching / man-watching / neither)
against the ball's current position and the nearest attacker within 6 m. Same view as 02_corner_example.png.

python3 -I corners/03_gif.py [MATCH_ID CORNER_NO] -> figures/03_corner_example.gif
"""
from __future__ import annotations

import importlib.util
import io
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from PIL import Image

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


C20 = mod("c20", "01_corners.py")
F21 = mod("f21", "02_figures.py")
PRE, POST, STEP = 50, 62, 2          # pose frames at 25 fps: -2.0 s to +2.5 s, drawn every 2nd frame
CHECK = bool(os.environ.get("HIPCHECK_CHECK_FRAMES"))


def main(argv):
    row = F21.pick_example(argv)
    mid = int(row.match_id)
    m, team, names, tn, gk, on = C20.meta(mid)
    A = C20.arrays(mid)
    f = pd.read_parquet(ROOT / "data" / "derived" / f"full_{mid}.parquet", columns=["pose_frame", "ball_x", "ball_y"])
    b = f.drop_duplicates("pose_frame").set_index("pose_frame").reindex(A["idx"])
    A["bx"], A["by"] = b.ball_x.values, b.ball_y.values
    c = [c for c in C20.find_corners(mid, A, m) if c["pf"] == int(row.pose_frame)][0]
    ks = list(range(c["k"] - PRE, c["k"] + POST + 1, STEP))
    pfs = [int(A["idx"][k]) for k in ks]
    gks = C20.goalkeepers(mid, pfs, gk)
    bx = pd.Series(A["bx"]).interpolate(limit=25).values
    by = pd.Series(A["by"]).interpolate(limit=25).values
    L, sign = m["pitch_length"] / 2, np.sign(c["flag_x"])
    path = F21.to_view(np.stack([bx[ks], by[ks]], 1), sign)
    hw = float(np.clip(np.nanmax(np.abs(path[:, 0])) + 1.5, 27, 35))    # keep the ball in view
    lim = (-hw, hw, L - 19, max(L + 1.5, float(np.nanmax(path[:, 1])) + 1.2))

    images = []
    for k, pf in zip(ks, pfs):
        cc = dict(c, k=k, pf=pf)
        sides = C20.setup(mid, A, cc, team, gks, on)
        ball = np.array([bx[k], by[k]])
        ib = lambda p: (p[:, 0] * sign > L - C20.BOX_L) & (np.abs(p[:, 1]) < C20.BOX_W)  # noqa: E731
        att_in = sides["att"]["pos"][ib(sides["att"]["pos"])]
        t = (k - c["k"]) / 25

        fig, ax, fx, fy = H.page(11.4, 6.4, f"{row.defending} defending a corner, {row.attacking} {row.minute:.0f}'",
                                 "What each defender in the box can see, frame by frame. Bar = shoulders, "
                                 "arrow = chest, dashed line = his man", dpi=110)
        pa = fig.add_axes([0.75 / 11.4, 1.2 / 6.4, 9.9 / 11.4, 3.55 / 6.4])
        pa.set_xlim(lim[0], lim[1])
        pa.set_ylim(lim[2], lim[3])
        pa.axis("off")
        F21.draw_box(pa, L)
        counts = dict.fromkeys(("both", "ball", "man", "neither"), 0)
        for lab, s in (("att", sides["att"]), ("def", sides["def"])):
            for pid, p, fa in zip(s["ids"], s["pos"], s["face"]):
                v = F21.to_view(p, sign)[0]
                if not (lim[0] < v[0] < lim[1] and lim[2] < v[1] < lim[3]):
                    continue
                if lab == "att":
                    pa.scatter(*v, s=55, color=H.ATT, edgecolor=S.INK, linewidth=0.7, zorder=5)
                    continue
                key = None
                if np.isfinite(fa) and pid not in gk and ib(p[None])[0]:
                    key, _, _, _, j = C20.label(p, fa, ball, att_in)
                    if key in counts:
                        counts[key] += 1
                        mv = F21.to_view(att_in[j], sign)[0]
                        pa.plot(*zip(v, mv), color=F21.COL[key], linewidth=1.3, linestyle=(0, (2, 1.5)), zorder=4)
                col = F21.COL.get(key, "white")
                pa.scatter(*v, s=55, color=col, edgecolor=S.INK, linewidth=0.9, zorder=5)
                if np.isfinite(fa):
                    u = F21.to_view(F21.unit(fa), 1)[0] * sign
                    n = np.array([-u[1], u[0]])
                    pa.plot(*zip(v - n * 1.1, v + n * 1.1), color=S.INK, linewidth=2.4, zorder=6,
                            solid_capstyle="round")
                    pa.annotate("", v + u * 2.0, v, arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=0.9), zorder=6)
        i = ks.index(k)
        if i:
            pa.plot(path[: i + 1, 0], path[: i + 1, 1], color=S.MUTED, linewidth=1, linestyle=(0, (1, 2)), zorder=7)
        bv = F21.to_view(ball, sign)[0]
        pa.scatter(*bv, s=60, facecolor="white", edgecolor=S.INK, linewidth=1.2, zorder=8)

        # clock and live tally
        clock = "ball struck" if k == c["k"] else (f"{t:+.1f} s".replace("-", "−"))
        H.bold(ax.text(fx(0.75), 1 - fy(1.62), clock.upper() if k == c["k"] else clock, transform=ax.transAxes,
                       fontsize=11, color=S.CORAL if k >= c["k"] else S.INK, family=S.SANS, va="center"), 0.45)
        x = 2.4
        for key in ("both", "ball", "man", "neither"):
            ax.add_patch(Circle((fx(x + 0.06), 1 - fy(1.62)), fx(0.06), transform=ax.transAxes, color=F21.COL[key]))
            lab = f"{F21.SHORT[key]}  {counts[key]}"
            ax.text(fx(x + 0.18), 1 - fy(1.62), lab, transform=ax.transAxes, fontsize=8.5, color=S.INK,
                    family=S.SANS, va="center")
            x += 0.45 + 0.072 * len(lab)
        ax.text(fx(0.75), fy(0.85), f"{H.ATT_NAME} dots = attackers, white ring = ball (dotted = its path). A defender sees something when it is "
                "within 90° of his chest; his man = nearest attacker within 6 m.", transform=ax.transAxes,
                fontsize=7.8, color=S.MUTED, family=S.SANS, va="center")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, facecolor=S.CANVAS)
        plt.close(fig)
        buf.seek(0)
        images.append(Image.open(buf).convert("RGB").copy())

    pal = images[PRE // STEP].quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in images]
    durs = [80] * len(frames)
    durs[PRE // STEP] = 1400                # hold on the delivery
    durs[-1] = 1600
    H.OUT.mkdir(parents=True, exist_ok=True)
    out = H.OUT / "03_corner_example.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    for tag, i in (("pre", 0), ("strike", PRE // STEP), ("flight", PRE // STEP + 10), ("end", len(images) - 1)) if CHECK else ():
        images[i].save(ROOT / "results" / f"check_corner_{tag}.png")
    print(out, f"{len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv)
