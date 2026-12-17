"""Body-pose geometry for SkillCorner 29-joint pose data.

Conventions (checked on match 1925299):
- Pitch xy in metres, origin at centre. z is only reliable *within* a player
  (relative to the player's own joints), so every z feature here is relative.
- Torso facing direction in the xy plane = perpendicular to the left-minus-right
  shoulder and hip lines: d = (lSh - rSh) + (lHip - rHip), facing = (d_y, -d_x).
  This agrees with nose-minus-neck in 99.9% of frames and with running
  direction (>5 m/s) in 97%.
"""
from __future__ import annotations

import numpy as np

UPPER = ("lShoulder", "rShoulder", "lHip", "rHip", "neck", "midHip")


def xy(j: dict, k: str) -> np.ndarray:
    return np.asarray(j[k]["xyz"][:2], dtype=float)


def xyz(j: dict, k: str) -> np.ndarray:
    return np.asarray(j[k]["xyz"], dtype=float)


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * np.nan


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle between two 2D vectors, 0..180."""
    a, b = unit(a), unit(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def signed_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Signed angle from a to b, -180..180, positive = counter-clockwise."""
    return float(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))


def facing(j: dict) -> np.ndarray:
    d = xy(j, "lShoulder") - xy(j, "rShoulder") + xy(j, "lHip") - xy(j, "rHip")
    return unit(np.array([d[1], -d[0]]))


def head_facing(j: dict) -> np.ndarray:
    """Nose relative to the ear midpoint: noisier than the torso, smooth over frames."""
    return unit(xy(j, "nose") - (xy(j, "lEar") + xy(j, "rEar")) / 2)


def centre(j: dict) -> np.ndarray:
    return xy(j, "midHip")


def joint_angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at b formed by a-b-c, degrees (180 = straight)."""
    u, v = a - b, c - b
    cosv = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))


def posture(j: dict) -> dict:
    """Stance and posture features that do not depend on an opponent."""
    knee_l = joint_angle_3d(xyz(j, "lHip"), xyz(j, "lKnee"), xyz(j, "lAnkle"))
    knee_r = joint_angle_3d(xyz(j, "rHip"), xyz(j, "rKnee"), xyz(j, "rAnkle"))
    ankle_z = (xyz(j, "lAnkle")[2] + xyz(j, "rAnkle")[2]) / 2
    trunk = xyz(j, "neck") - xyz(j, "midHip")
    lean = float(np.degrees(np.arccos(np.clip(trunk[2] / (np.linalg.norm(trunk) + 1e-9), -1, 1))))
    return {
        "stance_width": float(np.linalg.norm(xy(j, "lAnkle") - xy(j, "rAnkle"))),
        "knee_flex": 180.0 - (knee_l + knee_r) / 2,  # 0 = straight legs
        "hip_height": float(xyz(j, "midHip")[2] - ankle_z),  # relative z only
        "trunk_lean": lean,  # 0 = upright
        "upper_err_cm": float(np.mean([j[k]["p90_mae_cm"] for k in UPPER])),
    }


def shield_features(cj: dict, d_pos: np.ndarray, ball: np.ndarray | None) -> dict:
    """Ball-carrier features relative to one opponent at d_pos (xy)."""
    c = centre(cj)
    to_d = d_pos - c
    face = facing(cj)
    out = {
        # 0 = facing the opponent, 180 = back turned to the opponent
        "c_back_angle": angle_deg(face, to_d),
    }
    # Arm bar: how far a wrist reaches out toward the opponent from the neck
    u = unit(to_d)
    neck = xy(cj, "neck")
    reach = [float((xy(cj, w) - neck) @ u) for w in ("lWrist", "rWrist")]
    out["c_arm_toward_d"] = max(reach)
    out["c_arm_span"] = max(float(np.linalg.norm(xy(cj, w) - neck)) for w in ("lWrist", "rWrist"))
    if ball is not None and np.all(np.isfinite(ball)):
        to_b = ball - c
        out["ball_dist_c"] = float(np.linalg.norm(to_b))
        # 180 = ball exactly on the far side of the carrier from the opponent
        out["ball_c_d_angle"] = angle_deg(to_b, to_d)
        # Is the carrier's body on the line between opponent and ball?
        db = ball - d_pos
        L2 = float(db @ db)
        if L2 > 1e-6:
            t = float((c - d_pos) @ db / L2)
            perp = float(np.linalg.norm(d_pos + np.clip(t, 0, 1) * db - c))
            out["body_on_line_t"] = t
            out["body_line_perp"] = perp
        out["ball_dist_d"] = float(np.linalg.norm(ball - d_pos))
    return out


def defender_features(dj: dict, c_pos: np.ndarray, own_goal: np.ndarray) -> dict:
    """Defender orientation relative to the carrier and own goal."""
    d = centre(dj)
    face = facing(dj)
    to_c = c_pos - d
    to_goal = own_goal - d
    return {
        "d_face_c_angle": angle_deg(face, to_c),  # 0 = square on to the carrier
        "d_face_c_signed": signed_angle_deg(to_c, face),
        # Goal-side: angle at the defender between carrier and own goal (180 = perfectly goal-side)
        "d_goalside_angle": angle_deg(to_c, to_goal),
        "d_head_c_angle": angle_deg(head_facing(dj), to_c),
    }
