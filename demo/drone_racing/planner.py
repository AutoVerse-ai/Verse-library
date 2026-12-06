"""Gate-funnel pursuit: steer onto the estimated gate's axis and fly through it along its normal.

With axial coordinate a (negative before the gate) and the estimated opening centre c, the aim point is
c + min(a + look, post) n, with lookahead look = clip(0.5 |a|, 1, 4) m: far from the gate the drone cuts toward the
axis, near the gate it flies along it. A skipped gate is passed beside its frame: the axis is shifted sideways by the
frame's outer half-width plus ``clearance`` and ``extra`` (on the side the drone is already on); the racing agent
sets ``extra`` to k standard deviations of the gate estimate. When the drone is behind or
beside the gate's plane, it first flies to a point ``pre`` metres in front of the gate, offset sideways past the frame.
"""
import numpy as np

from quad import Command
from tracks import Gate

POST = 2.0  # m past the gate before the next gate takes over


def funnel_command(gate: Gate, center_est, p_est, v, speed: float, skip: bool, armed: bool, radius: float,
                   clearance: float = 0.6, pre: float = 3.0, extra: float = 0.0) -> Command:
    n, lat = gate.normal, gate.lateral
    c = np.array(center_est, float)
    rel = p_est - c
    a, side = rel @ n, rel @ lat
    if skip:
        s = 1.0 if side >= 0 else -1.0
        c = c + s * (gate.outer_half + radius + clearance + extra) * lat
        rel = p_est - c
        a = rel @ n
    if not armed:  # not yet in front of the gate: go to an entry point in front of it, beside the frame
        s = 1.0 if side >= 0 else -1.0
        target = c - pre * n + (0.0 if a < -0.5 else s * (gate.outer_half + radius + clearance)) * lat
    else:
        look = float(np.clip(0.5 * abs(a), 1.0, 4.0))
        target = c + min(a + look, POST) * n
    d = target - p_est
    dist = float(np.linalg.norm(d))
    direction = d / max(dist, 1e-6)
    v_des = speed * direction
    yaw = float(np.arctan2(d[1], d[0])) if np.hypot(d[0], d[1]) > 0.2 else float(np.arctan2(n[1], n[0]))
    # Pure pursuit: the velocity loop tracks v_des and the position command sits at the estimate (no position error).
    return Command(position=np.array(p_est, float), velocity=v_des, acceleration=np.zeros(3), yaw=yaw)


def predict_crossing(gate: Gate, center_est, p_est, v, a, speed: float, radius: float, horizon: float = 3.0,
                     dt: float = 0.05, skip: bool = False, extra: float = 0.0):
    """Where the drone will cross the gate plane if it commits now (or skips now, with ``skip``), all in the
    estimated frame: a rollout of this planner on the reduced model (acceleration lag tau) from the estimated state.
    Returns (lateral, vertical) offsets of the crossing from the estimated opening centre, or None if the drone does
    not reach the plane in time."""
    from quad import QuadParams, outer_force, G, E3

    P = QuadParams()
    p, v, a = np.array(p_est, float), np.array(v, float), np.array(a, float)
    c = np.asarray(center_est, float)
    d_prev = (p - c) @ gate.normal
    for _ in range(int(horizon / dt)):
        cmd = funnel_command(gate, c, p, v, speed, skip=skip, armed=True, radius=radius, extra=extra)
        a_cmd = outer_force(p, v, cmd, P) / P.mass - G * E3
        a = a + dt * (a_cmd - a) / P.tau
        p_new = p + dt * v + 0.5 * dt * dt * a
        v = v + dt * a
        d_new = (p_new - c) @ gate.normal
        if d_prev < 0 <= d_new:
            x = p + (p_new - p) * (-d_prev) / (d_new - d_prev)
            return float((x - c) @ gate.lateral), float((x - c) @ gate.up)
        p, d_prev = p_new, d_new
    return None
