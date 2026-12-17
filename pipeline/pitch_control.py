"""Time-to-intercept pitch control with an optional body-orientation (turn) penalty.

Standard model (Spearman 2018; the open Friends of Tracking implementation by Laurie Shaw):
a player keeps their current velocity for a reaction time t_r, then runs straight to the target at v_max,

    T_i(x) = t_r + |p_i + v_i * t_r - x| / v_max

and control of location x is integrated over time with a logistic arrival curve per player (control rates
lam_att, lam_def; the step is solved exactly for a constant rate over dt, so it stays stable in crowds).

Orientation-aware model (this project): the start is delayed by a turn penalty that grows with the angle
phi between the player's chest and the direction to x,

    D_i(x) = beta * (1 - cos phi) / 2          (0 in front of the chest, beta straight behind the back)
    T_i(x) = t_r + D_i(x) + |p_i + v_i * (t_r + D_i(x)) - x| / v_max

Players without a torso reading get D = 0, so beta = 0 or no pose gives back the standard model.
All units: metres, seconds, degrees for facing.
"""
from __future__ import annotations

import numpy as np

PARAMS = dict(t_r=0.7, v_max=5.0, sigma=0.45, lam_att=4.3, lam_def=4.3, ball_speed=15.0, dt=0.04, horizon=10.0)


def turn_share(phi_deg):
    """0 when the target is straight in front of the chest, 1 when it is straight behind the back."""
    return (1.0 - np.cos(np.radians(phi_deg))) / 2.0


def arrival_times(xy, pos, vel, face_deg, beta=0.0, p=PARAMS):
    """xy (N,2) targets; pos, vel (P,2); face_deg (P,) torso facing or NaN -> (N,P) times to intercept."""
    d = xy[:, None, :] - pos[None, :, :]
    delay = np.zeros(d.shape[:2])
    if beta:
        ang = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
        phi = np.abs((ang - face_deg[None, :] + 180.0) % 360.0 - 180.0)
        delay = np.where(np.isfinite(phi), beta * turn_share(phi), 0.0)
    t0 = p["t_r"] + delay
    q = pos[None, :, :] + vel[None, :, :] * t0[..., None]
    return t0 + np.linalg.norm(xy[:, None, :] - q, axis=-1) / p["v_max"]


def control(xy, ball, att, dfn, beta=0.0, p=PARAMS):
    """Probability the attacking team controls each target in xy.

    att / dfn: dicts with pos (P,2), vel (P,2), face (P,) in degrees (NaN = no pose).
    beta is applied to both teams (a body is a body); returns an (N,) array.
    """
    t_ball = np.linalg.norm(xy - np.asarray(ball)[None, :], axis=1) / p["ball_speed"]
    Ta = arrival_times(xy, att["pos"], att["vel"], att["face"], beta, p)
    Td = arrival_times(xy, dfn["pos"], dfn["vel"], dfn["face"], beta, p)
    k = np.pi / np.sqrt(3.0) / p["sigma"]
    ca = np.zeros(len(xy))   # probability the attackers have taken control by time t
    cd = np.zeros(len(xy))
    for t in np.arange(0.0, p["horizon"], p["dt"]):
        tt = (t_ball + t)[:, None]
        left = 1.0 - ca - cd
        if left.max() < 1e-4:
            break
        ra = p["lam_att"] / (1.0 + np.exp(-np.clip(k * (tt - Ta), -50, 50)))
        rd = p["lam_def"] / (1.0 + np.exp(-np.clip(k * (tt - Td), -50, 50)))
        ra, rd = ra.sum(1), rd.sum(1)
        # exact step for a constant hazard over dt: stable however many players arrive at once
        taken = left * (1.0 - np.exp(-(ra + rd) * p["dt"]))
        share = np.divide(ra, ra + rd, out=np.full_like(ra, 0.5), where=(ra + rd) > 0)
        ca, cd = ca + taken * share, cd + taken * (1.0 - share)
    return ca / np.clip(ca + cd, 1e-9, None)
