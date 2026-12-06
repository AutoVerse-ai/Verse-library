"""Perception contract M(x, c): the gate estimates the detector may return in true state x on track c.

The detector sees the gate when its centre is inside the camera cone (half-angle ``fov``), closer than ``range``,
and viewed from the front within ``max_view`` of its normal. With d the distance and theta the viewing angle off
the gate's normal, it reports a standard deviation sigma(x, c) = (s0 + s1 d + s2 d^2) / cos(theta). Between
detections the drone keeps its best estimate so far; before the first detection it knows the gate from the map to
``sigma_map``.

The contract is the box M(x, c) = {centre + sigma(x, c) (w_lat lateral + w_vert up) : |w_lat|, |w_vert| <= beta}.
Verification takes every estimate in M: the agent's u_lat and u_vert range over [-beta, beta]. Simulation samples
one: w = alpha u with u ~ N(0, 1) per gate and axis, where alpha >= 1 is a miscalibration the policy does not know
(the detector reports sigma, the true spread is alpha sigma). A policy commits on k reported standard deviations,
so it is sound for the contract when k >= beta, and in simulation its coverage per axis is P(|u| < k / alpha).
The own-position estimate is off by sigma_own * e, with e fixed per run.
"""
from dataclasses import dataclass

import numpy as np

from tracks import Gate


@dataclass
class PerceptionParams:
    fov: float = np.deg2rad(55)  # camera half-angle
    range: float = 18.0  # m
    max_view: float = np.deg2rad(75)  # gate seen from the front within this angle of its normal
    s0: float = 0.02  # sigma_gate = (s0 + s1 d + s2 d^2) / cos(theta), metres
    s1: float = 0.01
    s2: float = 0.004
    sigma_map: float = 0.5  # prior gate-position uncertainty from the track map
    sigma_own: float = 0.05  # own-position uncertainty (VIO)


def sigma_gate(d: float, theta: float, P: PerceptionParams) -> float:
    return (P.s0 + P.s1 * d + P.s2 * d * d) / max(np.cos(theta), 0.25)


@dataclass
class Percept:
    detected: bool
    sigma: float  # current gate-estimate standard deviation (best so far)
    center_est: np.ndarray  # estimated opening centre
    pos_est: np.ndarray  # estimated own position


def contract_box(gate: Gate, sigma: float, beta: float):
    """M(x, c) for a detector reporting sigma: lower and upper corners of the possible opening-centre estimates."""
    r = beta * sigma * (np.abs(gate.lateral) + np.abs(gate.up))
    return gate.center - r, gate.center + r


def perceive(gate: Gate, p, cam_axis, u, e_own, best_sigma: float, P: PerceptionParams) -> Percept:
    rel = gate.center - p
    d = float(np.linalg.norm(rel))
    los = rel / max(d, 1e-6)
    theta = float(np.arccos(np.clip(los @ gate.normal, -1.0, 1.0)))
    in_cone = float(np.arccos(np.clip(los @ cam_axis, -1.0, 1.0))) < P.fov
    detected = in_cone and d < P.range and theta < P.max_view and (rel @ gate.normal) > 0
    sigma = min(best_sigma, P.sigma_map)
    if detected:
        sigma = min(sigma, sigma_gate(d, theta, P))
    center_est = gate.center + sigma * (u[0] * gate.lateral + u[1] * gate.up)
    pos_est = p + P.sigma_own * np.asarray(e_own)
    return Percept(detected, sigma, center_est, pos_est)
