"""Corners: can each defender see the ball and his man at the delivery?

1. Corners come from SkillCorner's dynamic events (stoppages labelled corner_for / corner_against); the
   delivery is the first frame after the stoppage where the ball leaves a corner flag area at > 8 m/s.
   Delivery type: crossed if the ball is inside the penalty box within 1.5 s, otherwise short.
2. Every defender in his own box at the delivery with a torso reading is labelled by what is in front of
   his shoulders (within 90 deg of the chest): the ball, his man (nearest attacker within 6 m), both or neither.
   Substitutes, which the tracking keeps frozen on the pitch after they leave, are dropped by playing time.
3. Defending team's control of the box, and of the zone from the six-yard box out to the penalty spot, in a
   time-to-intercept pitch-control model with and without the turn penalty from Hip Check 2.0 (74 ms for a
   half turn); goalkeepers are read from the pose archive.
4. Outcomes per defender: how far his man gets from him in 1 s, and whether the man gets goal-side
   (nearer the goal by 0.5 m) within 1.5 s. First touch: next player possession within 10 s.
5. Sensitivity: zone control lost for turn penalties from 0 to 200 ms.

Two matches: descriptive, a demonstration of the method, not a test.

python3 -I corners/01_corners.py -> results/corners.csv, results/corner_defenders.csv,
   results/turn_penalty_sweep.csv
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import pose_geometry as pg  # noqa: E402
from pitch_control import control  # noqa: E402
from tracks import MIDS, arrays  # noqa: E402

RES, MATCHES, POSE = ROOT / "results", ROOT / "data" / "matches", ROOT / "data" / "pose"
# Turn penalty for a full half turn, measured from 1,539 open-play cuts in Hip Check 2.0 (95% CI 12 to 132 ms)
TURN_PENALTY_S = 0.0743
CROSS_WINDOW = 38          # pose frames (1.5 s): a delivery that reaches the box by then is a cross
AFTER = 25                 # pose frames (1.0 s): separation outcome
SWEEP = (0.0, 0.025, 0.05, 0.0743, 0.1, 0.15, 0.2)   # turn penalties (s) for the sensitivity sweep
VIEW, MAN_RADIUS, BOX_L, BOX_W = 90.0, 6.0, 16.5, 20.16
LABELS = {"both": "Sees ball and man", "ball": "Sees the ball, man behind", "man": "Sees his man, ball behind",
          "neither": "Sees neither", "free": "No attacker within 6 m"}


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def meta(mid):
    m = json.loads((MATCHES / str(mid) / f"{mid}_match.json").read_text())
    team = {p["id"]: p["team_id"] for p in m["players"]}
    names = {p["id"]: p["short_name"] for p in m["players"]}
    tn = {m["home_team"]["id"]: m["home_team"]["short_name"], m["away_team"]["id"]: m["away_team"]["short_name"]}
    gk = {p["id"] for p in m["players"] if p["player_role"]["acronym"] == "GK"}
    # tracking keeps substituted players frozen on the pitch: keep only frames inside their playing time
    on = {p["id"]: [(q["start_frame"] * 2.5, q["end_frame"] * 2.5)
                    for q in ((p.get("playing_time") or {}).get("by_period") or [])] for p in m["players"]}
    return m, team, names, tn, gk, on


def find_corners(mid, A, m):
    """Delivery pose frames from corner stoppages in the dynamic events."""
    e = pd.read_csv(MATCHES / str(mid) / f"{mid}_dynamic_events.csv", low_memory=False)
    poss = e[e.event_type == "player_possession"][["frame_start", "team_id"]].assign(pf=lambda x: x.frame_start * 2.5)
    st = e[e.game_interruption_after.astype(str).str.startswith("corner")].copy()
    st["pf"] = (st.frame_end * 2.5).round().astype(int)
    st["att_team"] = np.where(st.game_interruption_after == "corner_for", st.team_id,
                              [t for t in st.team_id.map(lambda t: [x for x in (m["home_team"]["id"], m["away_team"]["id"])
                                                                    if x != t][0])])
    st = st.sort_values("pf")
    st = st[st.pf.diff().fillna(1e9) > 250]
    L, W = m["pitch_length"] / 2, m["pitch_width"] / 2
    bx = pd.Series(A["bx"]).interpolate(limit=10).values
    by = pd.Series(A["by"]).interpolate(limit=10).values
    sp = np.r_[0, np.hypot(np.diff(bx), np.diff(by)) * 25]
    bx2 = pd.Series(A["bx"]).interpolate(limit=25).values     # ball in flight can drop out for a few frames
    by2 = pd.Series(A["by"]).interpolate(limit=25).values
    sp2 = np.r_[0, np.hypot(np.diff(bx2), np.diff(by2)) * 25]
    pos = {f: i for i, f in enumerate(A["idx"])}
    out = []
    for r in st.itertuples():
        i0 = pos.get(r.pf)
        if i0 is None:
            continue
        for i in range(i0, min(i0 + 1500, len(bx) - 1)):
            if sp[i] > 8 and abs(bx[i - 1]) > L - 5 and abs(by[i - 1]) > W - 5:
                k = i - 1
                nxt = poss[(poss.pf > A["idx"][k] + 5) & (poss.pf < A["idx"][k] + 250)]
                first = None if nxt.empty else ("attack" if nxt.iloc[0].team_id == r.att_team else "defence")
                if out and A["idx"][k] - out[-1]["pf"] < 250:
                    break
                seg = slice(k, k + CROSS_WINDOW + 1)
                crossed = bool(np.any((np.abs(bx2[seg]) > L - BOX_L) & (np.abs(by2[seg]) < BOX_W)))
                out.append(dict(match_id=mid, k=k, pf=int(A["idx"][k]), period=int(A["period"][k]),
                                att_team=int(r.att_team), flag_x=float(bx[k]), flag_y=float(by[k]), first_touch=first,
                                delivery="crossed" if crossed else "short",
                                ball_speed=float(np.nanmax(sp2[k + 1: k + 13]))))
                break
    return out


def goalkeepers(mid, frames, gk):
    """{pf: {gk_id: (x, y, yaw or nan)}} streamed from the pose archive."""
    want, out = set(frames), {}
    lo, hi = min(want), max(want)
    zf = zipfile.ZipFile(POSE / f"{mid}.jsonl.zip")
    with zf.open(zf.namelist()[0]) as fh:
        for line in fh:
            pf = int(line[10:line.index(b",")])
            if pf > hi:
                break
            if pf < lo or pf not in want:
                continue
            f = json.loads(line)
            for p in f["player_data"]:
                if p["player_id"] in gk:
                    j = p.get("joints")
                    if j:
                        c, fa = pg.centre(j), pg.facing(j)
                        out.setdefault(pf, {})[p["player_id"]] = (c[0], c[1], float(np.degrees(np.arctan2(fa[1], fa[0]))))
                    elif p.get("x") is not None:
                        out.setdefault(pf, {})[p["player_id"]] = (p["x"], p["y"], np.nan)
    return out


def box_grid(sign, L, step=0.5):
    xs = np.arange(L - BOX_L, L + 1e-9, step) * sign
    ys = np.arange(-BOX_W, BOX_W + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys)
    return gx, gy, np.stack([gx.ravel(), gy.ravel()], 1)


def setup(mid, A, c, team, gks, on):
    """Attacking / defending sides at the delivery, with velocities and torso facing."""
    k = c["k"]
    sp, hd = np.nan_to_num(A["sp"][k]), np.radians(np.nan_to_num(A["hd"][k]))
    pos = np.stack([A["x"][k], A["y"][k]], 1)
    vel = np.stack([sp * np.cos(hd), sp * np.sin(hd)], 1)
    face = A["yaw"][k]
    ids = np.array(A["players"])
    live = lambda p: any(a <= c["pf"] <= b for a, b in on.get(p, []))  # noqa: E731
    ok = np.isfinite(pos).all(1) & np.array([live(p) for p in ids])
    att = np.array([team.get(p) == c["att_team"] for p in ids])
    sides = {}
    for lab, msk in (("att", att & ok), ("def", ~att & ok)):
        sides[lab] = dict(ids=list(ids[msk]), pos=pos[msk], vel=vel[msk], face=face[msk])
    for gid, (gx, gy, gyaw) in gks.get(c["pf"], {}).items():
        if not live(gid):
            continue
        lab = "att" if team.get(gid) == c["att_team"] else "def"
        s = sides[lab]
        s["ids"].append(gid)
        s["pos"] = np.vstack([s["pos"], [gx, gy]])
        s["vel"] = np.vstack([s["vel"], [0.0, 0.0]])
        s["face"] = np.r_[s["face"], gyaw]
    return sides


def label(fpos, face, ball, att_pos, view=VIEW, radius=MAN_RADIUS):
    to = lambda p: np.degrees(np.arctan2(p[1] - fpos[1], p[0] - fpos[0]))  # noqa: E731
    a_ball = abs(wrap(to(ball) - face))
    d = np.hypot(*(att_pos - fpos).T) if len(att_pos) else np.array([])
    if not len(d) or d.min() > radius:
        return "free", a_ball, np.nan, np.nan, None
    j = int(d.argmin())
    a_man = abs(wrap(to(att_pos[j]) - face))
    lab = {(True, True): "both", (True, False): "ball", (False, True): "man", (False, False): "neither"}[
        (a_ball <= view, a_man <= view)]
    return lab, a_ball, a_man, d.min(), j


def outcome(A, k, did, mid_, goal_x, margin=0.5, window=CROSS_WINDOW):
    """His man's separation from the defender at the strike and 1 s later, and whether the man gets
    nearer the goal than the defender within 1.5 s (goal-side). lead0: how much nearer the goal the man is than
    the defender at the strike (m; negative = defender nearer)."""
    col = {p: i for i, p in enumerate(A["players"])}
    if mid_ is None or did not in col or mid_ not in col:      # goalkeepers are not in the outfield arrays
        return dict(man_id=None, sep0=np.nan, sep_1s=np.nan, sep_gain=np.nan, lead0=np.nan,
                    goal_side_at_strike=np.nan, man_goal_side=np.nan)
    di, ai = col[did], col[mid_]
    g = np.array([goal_x, 0.0])

    def xy(i, t):
        return np.array([A["x"][t, i], A["y"][t, i]])
    s0 = float(np.linalg.norm(xy(ai, k) - xy(di, k)))
    s1 = float(np.linalg.norm(xy(ai, k + AFTER) - xy(di, k + AFTER)))
    lead = lambda t: np.linalg.norm(xy(di, t) - g) - np.linalg.norm(xy(ai, t) - g)  # noqa: E731
    ahead = lambda t: lead(t) > margin  # noqa: E731
    gs0 = bool(ahead(k))
    gs = any(ahead(t) for t in range(k + 1, k + window + 1))
    return dict(man_id=int(mid_), sep0=round(s0, 2), sep_1s=round(s1, 2), sep_gain=round(s1 - s0, 2),
                lead0=round(float(lead(k)), 2),
                goal_side_at_strike=gs0, man_goal_side=bool(gs))


def main():
    beta = TURN_PENALTY_S
    crows, drows, sweep = [], [], []
    for mid in MIDS:
        m, team, names, tn, gk, on = meta(mid)
        A = arrays(mid)
        f = pd.read_parquet(ROOT / "data" / "derived" / f"full_{mid}.parquet", columns=["pose_frame", "ball_x", "ball_y"])
        b = f.drop_duplicates("pose_frame").set_index("pose_frame").reindex(A["idx"])
        A["bx"], A["by"] = b.ball_x.values, b.ball_y.values
        cs = find_corners(mid, A, m)
        gks = goalkeepers(mid, [c["pf"] for c in cs], gk) if cs else {}
        L = m["pitch_length"] / 2
        for n, c in enumerate(cs, 1):
            sides = setup(mid, A, c, team, gks, on)
            sign = np.sign(c["flag_x"])
            ball = np.array([c["flag_x"], c["flag_y"]])
            gx, gy, xy = box_grid(sign, L)
            pc0 = control(xy, ball, sides["att"], sides["def"], 0.0)
            pc1 = control(xy, ball, sides["att"], sides["def"], beta)
            zone = (xy[:, 0] * sign > L - 12) & (np.abs(xy[:, 1]) < 9.16)  # six-yard box out to the penalty spot
            if any(np.isfinite(sides["def"]["face"])):
                for bt in SWEEP:
                    pcb = pc0 if bt == 0 else control(xy, ball, sides["att"], sides["def"], bt)
                    sweep.append(dict(match_id=mid, corner=n, delivery=c["delivery"], beta_ms=round(1000 * bt, 1),
                                      zone_def_loss_pp=float(100 * (pcb[zone].mean() - pc0[zone].mean()))))
            n_before = len(drows)
            inbox = lambda p: (p[:, 0] * sign > L - BOX_L) & (np.abs(p[:, 1]) < BOX_W)  # noqa: E731
            att_in = sides["att"]["pos"][inbox(sides["att"]["pos"])]
            att_ids = np.array(sides["att"]["ids"])[inbox(sides["att"]["pos"])]
            dmask = inbox(sides["def"]["pos"])
            n_pose = 0
            for pid, p, fa in zip(np.array(sides["def"]["ids"])[dmask], sides["def"]["pos"][dmask],
                                  sides["def"]["face"][dmask]):
                if not np.isfinite(fa):
                    continue
                n_pose += 1
                lab, ab, am, dm, j = label(p, fa, ball, att_in)
                out = outcome(A, c["k"], pid, None if j is None else att_ids[j], sign * L)
                drows.append(dict(match_id=mid, corner=n, minute=round(c["pf"] / 25 / 60, 1), defender=names[pid],
                                  defender_id=pid, team=tn[team[pid]], keeper=pid in gk, label=lab,
                                  label_text=LABELS[lab], angle_to_ball=round(ab, 1),
                                  angle_to_man=None if np.isnan(am) else round(am, 1),
                                  man=None if j is None else names[att_ids[j]],
                                  man_distance=None if np.isnan(dm) else round(dm, 2), x=float(p[0]), y=float(p[1]),
                                  delivery=c["delivery"], **out))
            crows.append(dict(match_id=mid, corner=n, minute=round(c["pf"] / 25 / 60, 1), pose_frame=c["pf"],
                              period=c["period"], attacking=tn[c["att_team"]],
                              defending=[v for t, v in tn.items() if t != c["att_team"]][0],
                              side="left" if c["flag_y"] > 0 else "right", attackers_in_box=len(att_in),
                              defenders_in_box=int(dmask.sum()), defenders_with_pose=n_pose,
                              delivery=c["delivery"], ball_speed=round(c["ball_speed"], 1),
                              first_touch=c["first_touch"],
                              box_def_loss_pp=float(100 * (pc1.mean() - pc0.mean())),
                              zone_control_def_std=float(1 - pc0[zone].mean()),
                              zone_control_def_ori=float(1 - pc1[zone].mean()),
                              zone_def_loss_pp=float(100 * (pc1[zone].mean() - pc0[zone].mean())),
                              **{f"n_{k}": sum(1 for r in drows[n_before:] if r["label"] == k and not r["keeper"])
                                 for k in LABELS}))
    C, D = pd.DataFrame(crows), pd.DataFrame(drows)
    C.to_csv(RES / "corners.csv", index=False)
    D.to_csv(RES / "corner_defenders.csv", index=False)
    pd.DataFrame(sweep).to_csv(RES / "turn_penalty_sweep.csv", index=False)
    print(C.drop(columns=["pose_frame", "period", "side", "box_def_loss_pp"]).round(3).to_string(index=False))
    print(f"\n{len(D)} defender readings at {len(C)} corners")
    print(D[~D.keeper].label_text.value_counts().to_string())


if __name__ == "__main__":
    main()
