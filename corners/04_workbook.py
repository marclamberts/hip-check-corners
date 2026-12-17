"""Corner results as an Excel workbook: Read me, Corner markers (per defender), Corners, Corner readings.

python3 -I corners/04_workbook.py -> results/hip_check_corners.xlsx
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "hip_check_corners.xlsx"
FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1A2226")
HEAD_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=10)
BODY = Font(name=FONT, size=10)
NOTE = Font(name=FONT, size=9, italic=True, color="78888D")


def sheet(wb, title, df, widths, formulas=None, notes=None, fmt=None):
    """Write df as a table, then add formula columns {header: template with {r} for the row}."""
    ws = wb.create_sheet(title)
    formulas = formulas or {}
    heads = list(df.columns) + list(formulas)
    for j, h in enumerate(heads, 1):
        c = ws.cell(1, j, h)
        c.fill, c.font = HEAD_FILL, HEAD_FONT
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                v = None
            elif isinstance(v, np.generic):
                v = v.item()
            ws.cell(i, j, v).font = BODY
        for j, f in enumerate(formulas.values(), len(df.columns) + 1):
            ws.cell(i, j, f.format(r=i)).font = BODY
    for h, f in (fmt or {}).items():
        j = heads.index(h) + 1
        for i in range(2, len(df) + 2):
            ws.cell(i, j).number_format = f
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 42
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(heads))}{len(df) + 1}"
    for k, n in enumerate(notes or [], len(df) + 3):
        ws.cell(k, 1, n).font = NOTE
    return ws


def readme(wb, C, D):
    ws = wb.active
    ws.title = "Read me"
    out = D[~D.keeper]
    marking = out[out.label != "free"]
    lines = [
        ("Hip Check 3.0: what defenders see at corners", True),
        ("SkillCorner open data, A-League 2024/25, the two matches with body pose (tracking 10 Hz, pose 25 fps).", False),
        ("", False),
        ("How it works", True),
        ("At the moment each corner is struck, every outfield defender in his own box is labelled by what is within "
         "90 degrees of his chest: the ball, the attacker he is marking (nearest within 6 m), both or neither.", False),
        ("Delivery: crossed if the ball is in the penalty box within 1.5 s, otherwise short.", False),
        ("Zone control: the defending team's share of the six-yard box out to the penalty spot in a pitch-control "
         "model, without and with a 74 ms turn penalty for facing the wrong way (measured in Hip Check 2.0).", False),
        ("", False),
        ("In numbers", True),
        (f"{len(C)} corners ({int((C.delivery == 'crossed').sum())} crossed), {len(marking)} readings of a defender "
         f"marking a man, {len(out) - len(marking)} with no attacker within 6 m.", False),
        (f"Sees ball and man {np.mean(marking.label == 'both'):.0%}, ball-watching {np.mean(marking.label == 'ball'):.0%}, "
         f"man-watching {np.mean(marking.label == 'man'):.0%}, sees neither {np.mean(marking.label == 'neither'):.0%}.",
         False),
        ("", False),
        ("Sheets", True),
        ("Corner markers: one row per defender, counts and shares (shares are formulas).", False),
        ("Corners: one row per corner.", False),
        ("Corner readings: one row per defender per corner, with angles to the ball and to his man.", False),
        ("", False),
        ("Caution: two matches only. Read player rows as clips to watch, not as ratings.", True),
    ]
    for i, (t, head) in enumerate(lines, 1):
        c = ws.cell(i, 1, t)
        c.font = Font(name=FONT, size=14 if i == 1 else 10, bold=head)
    ws.column_dimensions["A"].width = 130


def main():
    C = pd.read_csv(RES / "corners.csv")
    D = pd.read_csv(RES / "corner_defenders.csv")
    wb = Workbook()
    readme(wb, C, D)
    out = D[~D.keeper]
    g = out.groupby(["defender", "team"])
    M = out.drop_duplicates(["defender", "team", "match_id", "corner"]).groupby(["defender", "team"]).size()
    M = M.rename("corners").reset_index()
    for k in ("both", "ball", "man", "neither", "free"):
        M[k] = g.label.apply(lambda s, k=k: int((s == k).sum())).values
    M.insert(3, "marking", M[["both", "ball", "man", "neither"]].sum(1))
    M = M.sort_values(["marking", "defender"], ascending=[False, True])
    M.columns = ["Defender", "Team", "Corners", "Readings marking a man", "Sees ball and man", "Ball-watching",
                 "Man-watching", "Sees neither", "No attacker within 6 m"]
    sheet(wb, "Corner markers", M, [22, 18, 9, 11, 11, 11, 11, 11, 12],
          formulas={"Sees both %": '=IF(D{r}=0,"",E{r}/D{r})', "Ball-watching %": '=IF(D{r}=0,"",F{r}/D{r})'},
          fmt={"Sees both %": "0%", "Ball-watching %": "0%"},
          notes=["One reading = one defender in his own box when a corner is struck, with a torso reading. "
                 "Source: results/corner_defenders.csv."])
    Cs = C[["match_id", "corner", "minute", "attacking", "defending", "delivery", "ball_speed", "attackers_in_box",
            "defenders_in_box", "defenders_with_pose", "n_both", "n_ball", "n_man", "n_neither", "n_free",
            "first_touch", "zone_control_def_std", "zone_control_def_ori", "zone_def_loss_pp"]].copy()
    Cs.columns = ["Match", "Corner", "Minute", "Attacking", "Defending", "Delivery", "Ball speed (m/s)",
                  "Attackers in box", "Defenders in box", "Defenders with pose", "Sees ball and man", "Ball-watching",
                  "Man-watching", "Sees neither", "No attacker within 6 m", "First touch", "Zone control, standard",
                  "Zone control, with hips", "Zone control lost (pp)"]
    sheet(wb, "Corners", Cs, [10, 8, 8, 16, 16, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 11, 11, 11],
          fmt={"Zone control, standard": "0%", "Zone control, with hips": "0%", "Zone control lost (pp)": "0.00"},
          notes=["Zone = six-yard box out to the penalty spot. First touch = next player possession within 10 s "
                 "(blank = none recorded). Ball speed = fastest in the first 0.5 s, on the ground plane."])
    R = D[["match_id", "corner", "minute", "defender", "team", "keeper", "label_text", "angle_to_ball", "angle_to_man",
           "man", "man_distance"]].copy()
    R.columns = ["Match", "Corner", "Minute", "Defender", "Team", "Goalkeeper", "What he sees", "Angle to ball (deg)",
                 "Angle to man (deg)", "His man", "Distance to man (m)"]
    sheet(wb, "Corner readings", R, [10, 8, 8, 22, 18, 10, 24, 10, 10, 22, 10])
    wb.calculation.fullCalcOnLoad = True  # Excel computes every formula when the file opens
    wb.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
