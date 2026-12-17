"""SkillCorner-style theme for the Hip Check figures, with the same interface as wa_style_fog.

Colours are SkillCorner's brand palette as published in skillcornerviz (github.com/SkillCorner/skillcornerviz,
src/skillcornerviz/utils/skillcorner_colors.py and constants.py): white ground, PITCH SHADOW #001400 text,
INNOVATION #D9D9D6 for base marks, PHYSICAL PITCH greens for the highlight, Red #FF1A1A for the contrast.
Font: Shentox (skillcornerviz's font) when it is installed, otherwise Helvetica Neue / Arial.

Selected with HIPCHECK_STYLE=skillcorner (see corners/hc_style.py).
"""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager

# skillcornerviz roles
CANVAS = "#FFFFFF"
INK = "#001400"          # TEXT_COLOR (PITCH SHADOW)
BASE = "#D9D9D6"         # BASE_COLOR (INNOVATION)
PRIMARY = "#00C800"      # PRIMARY_HIGHLIGHT_COLOR (PHYSICAL PITCH)
SECONDARY = "#008000"    # SECONDARY_HIGHLIGHT_COLOR (PHYSICAL PITCH 40% shadow)
DARK = "#0D401C"         # DARK_BASE_COLOR
RED = "#FF1A1A"          # secondary palette Red

# the names the figure scripts use
CORAL = RED              # the contrast colour: ball-watching, attackers
MUTED = "#6B736B"        # secondary text (a neutral grey between INK and BASE)
MUTED2 = "#A9ADA7"
HAIR = BASE
POS_COLOR = {"FWD": RED, "MID": SECONDARY, "DEF": DARK}

_FONTS = __import__("pathlib").Path(__file__).resolve().parent / "fonts"      # optional: Shentox / Roboto files
for _f in sorted(_FONTS.glob("*.[ot]tf")) if _FONTS.exists() else []:
    font_manager.fontManager.addfont(str(_f))
_installed = {f.name for f in font_manager.fontManager.ttflist}
SANS = next((f for f in ("Shentox", "Roboto", "Arial", "Helvetica Neue") if f in _installed), "DejaVu Sans")  # real bold first
SERIF = SANS             # SkillCorner titles are sans, not serif
plt.rcParams["font.sans-serif"] = [SANS, "Arial", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def _bold(t, w=0.5):
    t.set_path_effects([pe.withStroke(linewidth=w, foreground=t.get_color())])
    return t


def setup_figure(figw, figh, dpi=140):
    fig = plt.figure(figsize=(figw, figh), dpi=dpi)
    fig.patch.set_facecolor(CANVAS)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax, (lambda inches: inches / figw), (lambda inches: inches / figh)


def draw_masthead(fig, ax, fx, fy, eyebrow, title, subtitle, title_fontsize=23):
    """skillcornerviz plots carry only a plain title (bold, TEXT_COLOR): no eyebrow, wordmark or logo.
    A one-line grey description is kept under it so each figure reads on its own."""
    _bold(ax.text(fx(0.5), 1 - fy(0.62), title, transform=ax.transAxes, ha="left", va="center",
                  fontsize=17, color=INK, family=SANS), 0.6)
    ax.text(fx(0.5), 1 - fy(1.0), subtitle, transform=ax.transAxes, ha="left", va="center", fontsize=9,
            color=MUTED, family=SANS)


def footer(fig, ax, fx, fy, source):
    """No logos or rule (skillcornerviz has none): one small source line."""
    ax.text(fx(0.5), fy(0.3), source, transform=ax.transAxes, ha="left", va="center", fontsize=6.5,
            color=MUTED, family=SANS)


def style_axes(a, grid="y", left_spine=False):
    """formatting.standard_ax_formating + bar_plot grid: bottom spine TEXT_COLOR, others off, y ticks length 0,
    dashed grid lw 0.5 alpha 0.25, labels bold."""
    for s in ("top", "right", "left"):
        a.spines[s].set_color("none")
    a.spines["bottom"].set_color(INK)
    if left_spine:
        a.spines["left"].set_color(INK)
    for s in a.spines.values():
        s.set_zorder(10)
    a.tick_params(axis="x", colors=INK, labelsize=8, length=3, width=0.6)
    a.tick_params(axis="y", colors=INK, labelsize=8, length=0)
    if grid:
        a.grid(axis="both" if grid == "both" else grid, color=INK, linestyle="--", linewidth=0.5, alpha=0.25,
               zorder=1)
        a.set_axisbelow(True)
    return a
