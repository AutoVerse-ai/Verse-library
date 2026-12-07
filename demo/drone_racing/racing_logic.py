"""Commit/skip logic at a gate, and the scoring of each gate crossing.

Approach -> Commit when the gate is detected and the k-sigma crossing region fits inside the opening: the estimated
crossing offset plus k times the combined standard deviation, plus the drone's radius, stays within the half-opening
on both axes. Approach -> Skip at the last moment a swerve past the frame is still safe: when a rollout of the skip
manoeuvre clears the frame by less than 0.3 m beyond k standard deviations (skip_margin). Commit and Skip are final
for that gate.

A crossing of the gate plane is scored from the true geometry: through the opening (pass), into the frame
(collision), or beside it (miss), recorded in outcome_mode. Then the next gate starts in Approach; after a collision
the drone is down and the agent stops moving. Every crossing resets mode to Approach, so the three outcomes are three
branches.
"""
import copy
from enum import Enum, auto
from typing import List


class RaceMode(Enum):
    Approach = auto()
    Commit = auto()
    Skip = auto()


# Outcome at the previous gate. A separate mode keeps the outcomes in separate branches of the reach tree.
class OutcomeMode(Enum):
    Start = auto()
    Passed = auto()
    Missed = auto()
    Collided = auto()


class State:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    i0: float
    i1: float
    i2: float
    i3: float
    i4: float
    i5: float
    i6: float
    gate: float
    k: float
    u_lat: float
    u_vert: float
    ex: float
    ey: float
    ez: float
    best_sigma: float
    armed: float
    detected: float
    d_est: float
    off_lat: float
    off_vert: float
    sig: float
    skip_margin: float
    d_true: float
    lat_true: float
    vert_true: float
    passes: float
    misses: float
    collisions: float
    mode: RaceMode
    outcome_mode: OutcomeMode

    def __init__(self, x, y, z, vx, vy, vz, i0, i1, i2, i3, i4, i5, i6, gate, k, u_lat, u_vert, ex, ey, ez,
                 best_sigma, armed, detected, d_est, off_lat, off_vert, sig, skip_margin, d_true, lat_true, vert_true,
                 passes, misses, collisions, mode: RaceMode, outcome_mode: OutcomeMode):
        pass


def decisionLogic(ego: State, others: List[State]):
    output = copy.deepcopy(ego)
    # 0.762 m half-opening, 0.18 m drone radius, 1.0668 m outer half-width of the frame
    if ego.mode == RaceMode.Approach:
        if ego.detected > 0.5 and ego.off_lat + ego.k * ego.sig < 0.582 and ego.off_lat - ego.k * ego.sig > -0.582 \
                and ego.off_vert + ego.k * ego.sig < 0.582 and ego.off_vert - ego.k * ego.sig > -0.582:
            output.mode = RaceMode.Commit
        elif ego.skip_margin < 0.3:
            output.mode = RaceMode.Skip
    if ego.outcome_mode != OutcomeMode.Collided and ego.armed > 0.5 and ego.d_true < 0:
        output.gate = ego.gate + 1
        output.armed = 0
        output.best_sigma = 9
        output.mode = RaceMode.Approach
        if -0.582 < ego.lat_true < 0.582 and -0.582 < ego.vert_true < 0.582:
            output.passes = ego.passes + 1
            output.outcome_mode = OutcomeMode.Passed
        elif -1.2468 < ego.lat_true < 1.2468 and -1.2468 < ego.vert_true < 1.2468:
            output.collisions = ego.collisions + 1
            output.outcome_mode = OutcomeMode.Collided
        else:
            output.misses = ego.misses + 1
            output.outcome_mode = OutcomeMode.Missed
    return output
