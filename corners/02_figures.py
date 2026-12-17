"""Corner figures: what defenders see at the delivery (explainer), and one corner worked through.

python3 -I corners/02_figures.py [MATCH_ID CORNER_NO]
  -> figures/01_corner_vision.png, figures/02_corner_example.png, figures/04_corner_log.png
Default example: the crossed corner with the most ball-watchers (ties: larger zone loss).
"""
from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Wedge

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "pipeline"))
import hc_style as H  # noqa: E402
from hc_style import S  # noqa: E402
from pitch_control import control  # noqa: E402

spec = importlib.util.spec_from_file_location("corners", HERE / "01_corners.py")
C20 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C20)

RES = ROOT / "results"
COL = {"both": H.STEEL, "ball": S.CORAL, "man": S.INK, "neither": S.MUTED, "free": S.MUTED2}
SHORT = {"both": "Sees ball and man", "ball": "Ball-watching", "man": "Man-watching", "neither": "Sees neither",
         "free": "No attacker within 6 m"}
# key, title, chest deg, ball deg, man deg, rule, meaning   (sketch: ball direction up-left, as from the flag)
PANELS = [
    ("both", "SEES BALL AND MAN", 110, 150, 70, "Ball and his man both within 90° of the chest.",
     "Open body shape, usually goal-side of the man and side-on to the flag: he can track the run and attack the ball."),
    ("ball", "BALL-WATCHING", 150, 150, -40, "Ball in front of the chest, his man behind the shoulders.",
     "The classic corner problem: the attacker can start his run on the blind side and arrive first."),
    ("man", "MAN-WATCHING", -20, 150, -20, "His man in front, the ball behind the shoulders.",
     "Locked onto the attacker, so he is late to read the flight of the ball and to step into it."),
    ("neither", "SEES NEITHER", 270, 150, 40, "Ball and his man both behind the shoulders.",
     "Usually still moving into position as the ball is struck, or turned by a block or a screen."),
]


def unit(d):
    r = np.radians(d)
    return np.array([np.cos(r), np.sin(r)])


def sketch(fig, left, bottom, size, chest, ball, man, col):
    a = fig.add_axes([left / 12.0, bottom / 6.75, size / 12.0, size / 6.75])
    a.set_xlim(-2.3, 2.3)
    a.set_ylim(-2.1, 2.3)
    a.set_aspect("equal")
    a.axis("off")
    a.add_patch(Wedge((0, 0), 1.75, chest - 90, chest + 90, color=col, alpha=0.12, linewidth=0))
    f = unit(chest)
    lat = np.array([-f[1], f[0]])
    a.plot(*zip(-lat * 0.55, lat * 0.55), color=S.INK, linewidth=5, solid_capstyle="round", zorder=3)
    a.add_patch(Circle(f * 0.07, 0.17, color=S.INK, zorder=4))
    a.add_patch(FancyArrowPatch(f * 0.25, f * 0.95, arrowstyle="-|>", mutation_scale=10, color=S.INK, linewidth=1.5,
                                zorder=4))
    # ball direction (from the flag) and the man
    b = unit(ball)
    a.add_patch(FancyArrowPatch(b * 2.05, b * 1.0, arrowstyle="-|>", mutation_scale=10, color=S.MUTED,
                                linewidth=1.1, linestyle=(0, (3, 2))))
    a.add_patch(Circle(b * 2.15, 0.13, facecolor="white", edgecolor=S.INK, linewidth=1, zorder=4))
    a.text(*(b * 2.15 + np.array([0.0, -0.33])), "ball", ha="center", va="center", fontsize=7.5, color=S.MUTED,
           family=S.SANS)
    mpos = unit(man) * 1.25
    a.add_patch(Circle(mpos, 0.22, color=H.ATT, zorder=3))
    a.text(*(mpos + np.array([0.0, 0.42])), "his man", ha="center", va="center", fontsize=7.5, color=S.MUTED,
           family=S.SANS)
    a.text(0, -1.95, "defender", ha="center", va="center", fontsize=7.5, color=S.MUTED, family=S.SANS)


def vision_figure():
    D = pd.read_csv(RES / "corner_defenders.csv")
    C = pd.read_csv(RES / "corners.csv")
    D = D[~D.keeper]
    marking = D[D.label != "free"]
    n_c = int((C.defenders_with_pose > 0).sum())
    fig, ax, fx, fy = H.page(12.0, 6.75, "What defenders see at the corner delivery",
                             "Every outfield defender in his box at the moment the corner is struck, by what is in "
                             "front of his shoulders: the ball, the attacker he is marking, both or neither")
    W, GAP, X0 = 2.55, 0.27, 0.75
    for i, (key, title, chest, ball, man, rule, meaning) in enumerate(PANELS):
        x = X0 + i * (W + GAP)
        col = COL[key]
        ax.plot([fx(x), fx(x + W)], [1 - fy(1.6)] * 2, color=col, linewidth=3, transform=ax.transAxes,
                solid_capstyle="butt")
        H.bold(ax.text(fx(x), 1 - fy(1.82), title, transform=ax.transAxes, fontsize=10, color=col, family=S.SANS,
                       va="center"), 0.45)
        sketch(fig, x + 0.1, 2.72, 2.3, chest, ball, man, col)
        H.bold(ax.text(fx(x), fy(2.62), "\n".join(textwrap.wrap(rule, 40)), transform=ax.transAxes, fontsize=8.6,
                       color=S.INK, family=S.SANS, va="top", linespacing=1.35), 0.3)
        ax.text(fx(x), fy(2.08), "\n".join(textwrap.wrap(meaning, 42)), transform=ax.transAxes, fontsize=8.4,
                color=S.INK, family=S.SANS, va="top", linespacing=1.35)
        n = int((marking.label == key).sum())
        ax.plot([fx(x), fx(x + W)], [fy(1.42)] * 2, color=S.HAIR, linewidth=1, transform=ax.transAxes)
        ax.text(fx(x), fy(1.2), f"{n} of {len(marking)} markers", transform=ax.transAxes, fontsize=8.2,
                color=S.MUTED, family=S.SANS, va="center")
        H.bold(ax.text(fx(x + W), fy(1.2), f"{n / len(marking):.0%}", transform=ax.transAxes, fontsize=11,
                       color=col, family=S.SANS, va="center", ha="right"), 0.4)
    ax.text(fx(X0), fy(0.82), "\n".join(textwrap.wrap(f"Shaded = in view (within 90° of the chest). {H.ATT_NAME} dot = the nearest attacker within 6 m. "
            + f"{len(marking)} readings of defenders with an attacker within 6 m, at {n_c} corners in "
            f"two matches. A further {int((D.label == 'free').sum())} had no attacker that close. "
            "Descriptive only: too few corners to link to goals.", 200)),
            transform=ax.transAxes, fontsize=8, color=S.MUTED, family=S.SANS, va="center", linespacing=1.4)
    return H.save(fig, "01_corner_vision")


def to_view(p, sign):
    """Pitch xy -> view coordinates with the goal at the top, as seen from the edge of the box."""
    p = np.atleast_2d(p)
    return np.stack([-sign * p[:, 1], sign * p[:, 0]], 1)


def draw_box(a, L):
    for (x0, y0, w, h) in ((-20.16, L - 16.5, 40.32, 16.5), (-9.16, L - 5.5, 18.32, 5.5)):
        a.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor=S.INK, linewidth=1, zorder=2))
    a.plot([-27, 27], [L, L], color=S.INK, linewidth=1.2, zorder=2)
    a.plot([-3.66, 3.66], [L + 0.25, L + 0.25], color=S.INK, linewidth=4, solid_capstyle="butt", zorder=2)
    a.scatter([0], [L - 11], s=8, color=S.INK, zorder=2)
    a.add_patch(Rectangle((-9.16, L - 12), 18.32, 12, fill=False, edgecolor=S.CORAL, linewidth=0.9,
                          linestyle=(0, (3, 2)), zorder=2))


def pick_example(argv):
    C = pd.read_csv(RES / "corners.csv")
    if len(argv) == 3:
        return C[(C.match_id == int(argv[1])) & (C.corner == int(argv[2]))].iloc[0]
    C = C[C.delivery == "crossed"] if (C.delivery == "crossed").any() else C
    return C.sort_values(["n_ball", "zone_def_loss_pp"], ascending=False).iloc[0]


def example_figure(row):
    mid = int(row.match_id)
    beta = C20.TURN_PENALTY_S
    m, team, names, tn, gk, on = C20.meta(mid)
    A = C20.arrays(mid)
    f = pd.read_parquet(ROOT / "data" / "derived" / f"full_{mid}.parquet", columns=["pose_frame", "ball_x", "ball_y"])
    b = f.drop_duplicates("pose_frame").set_index("pose_frame").reindex(A["idx"])
    A["bx"], A["by"] = b.ball_x.values, b.ball_y.values
    c = [c for c in C20.find_corners(mid, A, m) if c["pf"] == int(row.pose_frame)][0]
    sides = C20.setup(mid, A, c, team, C20.goalkeepers(mid, [c["pf"]], gk), on)
    L, sign = m["pitch_length"] / 2, np.sign(c["flag_x"])
    ball = np.array([c["flag_x"], c["flag_y"]])
    hs, vs = np.arange(-20.16, 20.16 + 1e-9, 0.25), np.arange(L - 16.5, L + 1e-9, 0.25)
    hh, vv = np.meshgrid(hs, vs)                       # rows = view y (toward goal), cols = view x
    xy = np.stack([sign * vv.ravel(), -sign * hh.ravel()], 1)
    pc0 = control(xy, ball, sides["att"], sides["def"], 0.0)
    pc1 = control(xy, ball, sides["att"], sides["def"], beta)
    diff = (100 * (pc1 - pc0)).reshape(hh.shape)
    D = pd.read_csv(RES / "corner_defenders.csv")
    D = D[(D.match_id == mid) & (D.corner == int(row.corner))].set_index("defender_id")

    title = f"{row.defending} defending a corner, {row.attacking} {row.minute:.0f}'"
    n_ball = int(row.n_ball)
    fig, ax, fx, fy = H.page(12.0, 6.75, title,
                             f"The moment the corner is struck. Left: what each defender can see. Right: the space the "
                             f"{1000 * beta:.0f} ms turn penalty hands to the attackers when defenders face the wrong way")
    W, Hh, B0 = 5.1, 3.25, 1.55
    view_lim = (-27, 27, L - 19, L + 1.5)
    placed = []
    for i in range(2):
        x0 = 0.75 + i * (W + 0.55)
        pa = fig.add_axes([x0 / 12, B0 / 6.75, W / 12, Hh / 6.75])
        pa.set_xlim(view_lim[0], view_lim[1])
        pa.set_ylim(view_lim[2], view_lim[3])
        pa.set_aspect("auto")
        pa.axis("off")
        if i == 1:
            vmax = max(np.abs(diff).max(), 0.5)
            cm = LinearSegmentedColormap.from_list("d", [H.STEEL, H.MID, S.CORAL])
            pa.imshow(diff, origin="lower", extent=(hs.min(), hs.max(), vs.min(), vs.max()), cmap=cm, norm=TwoSlopeNorm(0, -vmax, vmax),
                      interpolation="bilinear", aspect="auto", zorder=1)
        draw_box(pa, L)
        # the ball at the flag
        bv = to_view(ball, sign)[0]
        bv = np.clip(bv, [view_lim[0] + 0.6, view_lim[2]], [view_lim[1] - 0.6, view_lim[3] - 0.4])
        pa.scatter(*bv, s=40, facecolor="white", edgecolor=S.INK, linewidth=1, zorder=6)
        for lab, s in (("att", sides["att"]), ("def", sides["def"])):
            for pid, p, fa in zip(s["ids"], s["pos"], s["face"]):
                v = to_view(p, sign)[0]
                if not (view_lim[0] < v[0] < view_lim[1] and view_lim[2] < v[1] < view_lim[3]):
                    continue
                if lab == "att":
                    pa.scatter(*v, s=46, color=H.ATT, edgecolor=S.INK, linewidth=0.7, zorder=5)
                    continue
                key = D.label.get(pid) if pid in D.index else None
                colr = COL.get(key, "white")
                pa.scatter(*v, s=46, color=colr if i == 0 else "white", edgecolor=S.INK, linewidth=0.9, zorder=5)
                if np.isfinite(fa):
                    u = to_view(unit(fa), 1)[0] * np.array([sign, sign])
                    n = np.array([-u[1], u[0]])
                    pa.plot(*zip(v - n * 1.1, v + n * 1.1), color=S.INK, linewidth=2.2, zorder=6,
                            solid_capstyle="round")
                    pa.annotate("", v + u * 2.0, v, arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=0.9), zorder=6)
                if i == 0 and key in ("both", "ball", "man", "neither"):
                    r = D.loc[pid]
                    j = [k for k, q in zip(sides["att"]["ids"], sides["att"]["pos"]) if names[k] == r.man]
                    if j:
                        q = sides["att"]["pos"][sides["att"]["ids"].index(j[0])]
                        mv = to_view(q, sign)[0]
                        pa.plot(*zip(v, mv), color=colr, linewidth=1.2, linestyle=(0, (2, 1.5)), zorder=4)
                if i == 0 and pid in D.index and not D.loc[pid].keeper:
                    nm = names[pid].split(" ")[-1]
                    w = 0.75 * len(nm)
                    for dx, dy in ((0.9, -1.0), (0.9, 1.0), (-0.9 - w, -1.0), (-0.9 - w, 1.0), (0.9, -2.2), (0.9, 2.2)):
                        bx0, by0 = v[0] + dx, v[1] + dy
                        if not any(bx0 < u0 + uw and u0 < bx0 + w and abs(by0 - u1) < 1.0 for u0, u1, uw in placed):
                            break
                    placed.append((bx0, by0, w))
                    pa.text(bx0, by0, nm, fontsize=6.8, color=S.INK, family=S.SANS, zorder=7, va="center",
                            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        head = "WHAT EACH DEFENDER SEES" if i == 0 else "SPACE LOST TO HIP DIRECTION"
        H.bold(ax.text(fx(x0), fy(B0 + Hh + 0.28), head, transform=ax.transAxes, fontsize=9.5,
                       color=S.INK if i == 0 else S.CORAL, family=S.SANS, va="center"), 0.4)
        if i == 1:
            ax.text(fx(x0 + W), fy(B0 + Hh + 0.28), f"largest change {np.abs(diff).max():.1f} pp", transform=ax.transAxes,
                    fontsize=8.5, color=S.MUTED, family=S.SANS, va="center", ha="right")
    # legend for the left panel
    lx = 0.75
    for k in ("both", "ball", "man", "neither", "free"):
        ax.add_patch(Circle((fx(lx + 0.06), fy(1.1)), fx(0.06), transform=ax.transAxes, color=COL[k]))
        ax.text(fx(lx + 0.18), fy(1.1), SHORT[k], transform=ax.transAxes, fontsize=8, color=S.INK, family=S.SANS,
                va="center")
        lx += 0.42 + 0.068 * len(SHORT[k])
    ax.add_patch(Circle((fx(lx + 0.06), fy(1.1)), fx(0.06), transform=ax.transAxes, color=H.ATT))
    ax.text(fx(lx + 0.18), fy(1.1), "Attacker", transform=ax.transAxes, fontsize=8, color=S.INK, family=S.SANS,
            va="center")
    ax.text(fx(0.75), fy(0.82), "\n".join(textwrap.wrap(
            f"{n_ball} of {int(row.n_both + row.n_ball + row.n_man + row.n_neither)} markers are ball-watching. Bar = shoulders, "
            f"arrow = chest, dashed line = his man. Right: {H.ACC_NAME} = attackers' control gained once turning costs time. "
            f"Dashed {H.ACC_NAME} box = six-yard box out to the penalty spot, where the defenders lose "
            f"{row.zone_def_loss_pp:.1f} pp of control.", 190)), transform=ax.transAxes, fontsize=8, color=S.MUTED,
            family=S.SANS, va="center", linespacing=1.4)
    return H.save(fig, "02_corner_example")


def log_figure():
    """One row per corner: delivery, what each defender in the box saw, first touch."""
    C = pd.read_csv(RES / "corners.csv").sort_values(["match_id", "minute"]).reset_index(drop=True)
    keys = ["both", "ball", "man", "neither", "free"]
    fig, ax, fx, fy = H.page(12.0, 6.75, "Every corner, defender by defender",
                             "One row per corner in the two matches: delivery type, what each outfield defender in "
                             "the box could see when it was struck, and who touched the ball first")
    a = H.plot_axes(fig, 4.2, 1.3, 5.3, 3.6, grid="x")
    n = len(C)
    for i, r in C.iterrows():
        y = n - 1 - i
        left = 0
        for k in keys:
            v = r[f"n_{k}"]
            if v:
                a.barh(y, v, left=left, color=COL[k], height=0.62, edgecolor=S.CANVAS, linewidth=1)
                left += v
        if left == 0:
            a.text(0.1, y, "no pose for this corner", va="center", fontsize=7.8, color=S.MUTED, family=S.SANS)
        lab = f"{r.attacking} v {r.defending}  {r.minute:.0f}'"
        a.text(-0.35, y, lab, ha="right", va="center", fontsize=8.2, color=S.INK, family=S.SANS)
        dcol = S.INK if r.delivery == "crossed" else S.MUTED
        a.text(11.6, y, r.delivery, va="center", fontsize=8.2, color=dcol, family=S.SANS)
        ft = {"attack": "attackers", "defence": "defenders"}.get(r.first_touch, "none recorded")
        a.text(13.6, y, ft, va="center", fontsize=8.2, family=S.SANS,
               color=S.CORAL if r.first_touch == "attack" else (H.STEEL if r.first_touch == "defence" else S.MUTED))
    a.set_xlim(0, 11)
    a.set_ylim(-0.6, n - 0.4)
    a.set_yticks([])
    a.set_xticks(range(0, 12, 2))
    for x_, t in ((11.6, "DELIVERY"), (13.6, "FIRST TOUCH")):
        H.bold(a.text(x_, n - 0.1, t, fontsize=8, color=S.MUTED, family=S.SANS, va="bottom"), 0.3)
    H.bold(a.text(-0.35, n - 0.1, "CORNER", ha="right", fontsize=8, color=S.MUTED, family=S.SANS, va="bottom"), 0.3)
    x = 0.75
    for k in keys:
        ax.add_patch(Circle((fx(x + 0.06), fy(0.78)), fx(0.06), transform=ax.transAxes, color=COL[k]))
        ax.text(fx(x + 0.18), fy(0.78), SHORT[k], transform=ax.transAxes, fontsize=8.2, color=S.INK,
                family=S.SANS, va="center")
        x += 0.45 + 0.07 * len(SHORT[k])
    cr = C[C.delivery == "crossed"]
    ax.text(1 - fx(0.32), fy(0.78), f"Bar length = defenders in the box. {len(cr)} crossed, {len(C) - len(cr)} short. Descriptive only.", transform=ax.transAxes, fontsize=8, color=S.MUTED,
            family=S.SANS, va="center", ha="right")
    return H.save(fig, "04_corner_log")


if __name__ == "__main__":
    vision_figure()
    log_figure()
    example_figure(pick_example(sys.argv))
