"""Perception contract: what the drone believes about the next gate and about itself, and how wrong it can be.

The gate detector sees a gate when its centre is inside the camera cone (half-angle ``fov``), closer than ``range``,
and viewed from the front within ``max_view`` of its normal. Its estimate of the opening centre is off by
``sigma_gate(d, theta) * u`` in the opening plane, where d is the distance, theta the viewing angle off the normal,
and u = (u_lat, u_vert) a fixed unknown for the approach. Between detections the drone keeps its best estimate so
far; before the first detection it knows the gate from the map to ``sigma_map``. Its own position estimate is off by
``sigma_own * e`` with e = (e_x, e_y, e_z) fixed.

The contract claim is |u| <= k_true on each axis. A policy that commits with ``k`` standard deviations is
sound when k >= k_true; Monte Carlo runs draw u from N(0, 1) per axis instead, so k sets a coverage probability.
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
