"""Hip Check 3.0 figure helpers: page (masthead, footer with SkillCorner x PySport logos), plot axes.

Two themes with one interface: WA Fog (default, figures/) and SkillCorner (HIPCHECK_STYLE=skillcorner,
figures/skillcorner/). Every figure script draws through this module, so the theme switch restyles all of them.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import numpy as np
from PIL import Image
from matplotlib.patches import Circle as _Circle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
THEME = os.environ.get("HIPCHECK_STYLE", "fog").lower()
if THEME == "skillcorner":
    import sc_style as S  # noqa: E402,F401
else:
    import wa_style_fog as S  # noqa: E402,F401

LOGOS = HERE / "logos"
OUT = HERE.parent / "figures" / ("skillcorner" if THEME == "skillcorner" else "")
EYEBROW = "Hip Check 3.0  ·  Defending corners"
SOURCE = ("Data: SkillCorner open data, A-League 2024/25 (tracking + body pose, 2 matches)  ·  "
          "Analysis: Waltzing Analytics  ·  Marc Lamberts | Created on " + __import__("datetime").date.today().strftime("%d-%m-%Y"))
# attackers get their own colour in the SkillCorner theme (red there already means ball-watching)
ATT, ATT_NAME, ACC_NAME = ("#4D5CFF", "Blue", "red") if THEME == "skillcorner" else (S.CORAL, "Coral", "coral")
MID = "#F4F4F2" if THEME == "skillcorner" else "#F3F5F6"   # neutral middle of diverging maps
STEEL, GREEN = ("#008000", "#005C00") if THEME == "skillcorner" else ("#4C7A93", "#5E8C6A")
# fixed series colours across the set
REL_COL = {"open_side": STEEL, "blind_side": S.CORAL, "square": S.MUTED, "turned": S.MUTED2}
REL_LAB = {"open_side": "Side-on, cut to the open side", "blind_side": "Side-on, cut to the blind side",
           "square": "Square", "turned": "Turned away"}


def bold(t, w=0.5, c=None):
    t.set_path_effects([pe.withStroke(linewidth=w, foreground=c or t.get_color())])
    return t


def page(figw, figh, title, subtitle, eyebrow=EYEBROW, dpi=200):
    fig, ax, fx, fy = S.setup_figure(figw, figh, dpi=dpi)
    S.draw_masthead(fig, ax, fx, fy, eyebrow, title, subtitle)
    for t in (ax.texts if THEME != "skillcorner" else []):  # Helvetica Neue bold renders regular: stroke the marks
        if t.get_text() == "WA":
            bold(t, 1.4, S.CORAL)
        elif t.get_text() == eyebrow.upper():
            bold(t, 0.5, S.CORAL)
        elif t.get_text() == "WALTZING ANALYTICS":
            bold(t, 0.5, S.INK)
    footer(fig, ax, fx, fy, figw, figh)
    fig._hc = (figw, figh)
    return fig, ax, fx, fy


def footer(fig, ax, fx, fy, figw, figh, source=SOURCE):
    if THEME == "skillcorner":
        return S.footer(fig, ax, fx, fy, source.replace("Data: SkillCorner open data", "Data: SkillCorner"))
    ax.plot([fx(0.5), 1 - fx(0.32)], [fy(0.50)] * 2, color=S.HAIR, linewidth=1, transform=ax.transAxes)
    ax.text(fx(0.5), fy(0.30), source, transform=ax.transAxes, ha="left", va="center", fontsize=7.4,
            color=S.MUTED, family=S.SANS)
    right, yc = figw - 0.32, 0.30
    marks = [(LOGOS / "pysport.png", 0.30), (LOGOS / "skillcorner.png", 0.115)]
    if not all(f.exists() for f, _ in marks):
        bold(ax.text(right / figw, yc / figh, "SKILLCORNER  ×  PYSPORT", transform=ax.transAxes, ha="right",
                     va="center", fontsize=9, color=S.INK, family=S.SANS), 0.5)
        return
    x = right
    for i, (f, h) in enumerate(marks):
        src = Image.open(f).convert("RGBA")
        px_h = round(h * fig.dpi)
        img = np.asarray(src.resize((round(px_h * src.width / src.height), px_h), Image.LANCZOS)) / 255.0
        w = h * img.shape[1] / img.shape[0]
        la = fig.add_axes([(x - w) / figw, (yc - h / 2) / figh, w / figw, h / figh])
        la.imshow(img, interpolation="none")
        la.axis("off")
        x -= w
        if i == 0:
            ax.text((x - 0.16) / figw, yc / figh, "×", transform=ax.transAxes, ha="center", va="center",
                    fontsize=10, color=S.MUTED, family=S.SANS)
            x -= 0.32


def legend_row(ax, fx, fy, items, y=1.72):
    x = 0.5
    for lab, col in items:
        ax.add_patch(_Circle((fx(x + 0.06), 1 - fy(y)), fx(0.06), transform=ax.transAxes, color=col))
        t = ax.text(fx(x + 0.2), 1 - fy(y), lab, transform=ax.transAxes, va="center", fontsize=9, color=S.INK,
                    family=S.SANS)
        x += 0.45 + 0.075 * len(lab)
    return t


def plot_axes(fig, left, bottom, width, height, grid="y"):
    """Axes placed in inches, Fog-styled."""
    figw, figh = fig._hc
    a = fig.add_axes([left / figw, bottom / figh, width / figw, height / figh])
    a.set_facecolor("none")
    if THEME == "skillcorner":
        return S.style_axes(a, grid)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(S.HAIR)
    a.tick_params(colors=S.MUTED, labelsize=9, length=0, pad=6)
    if grid:
        a.grid(axis=grid, color=S.HAIR, linewidth=0.7)
        a.set_axisbelow(True)
    return a


def label(a, xlab=None, ylab=None):
    if THEME == "skillcorner":                       # skillcornerviz axis labels: bold, TEXT_COLOR
        for lab, f in ((xlab, a.set_xlabel), (ylab, a.set_ylabel)):
            if lab:
                bold(f(lab, color=S.INK, fontsize=8.5, family=S.SANS, labelpad=8), 0.35)
        return
    if xlab:
        a.set_xlabel(xlab, color=S.MUTED, fontsize=9, family=S.SANS, labelpad=8)
    if ylab:
        a.set_ylabel(ylab, color=S.MUTED, fontsize=9, family=S.SANS, labelpad=8)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, facecolor=S.CANVAS)
    print(p)
    return p
