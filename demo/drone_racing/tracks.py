"""Race tracks: gates with a pose and an opening, synthetic generators, and an importer for FalconGym track layouts.

A gate is flown through along its normal ``n``. Its opening is a square of side ``opening`` centred at ``center``,
inside a frame ``border`` wide. ``lateral`` and ``up`` span the opening plane: ``lateral = up x n`` and
``up = (0, 0, 1)`` for the upright gates used here.
"""
import json
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

# FalconGym gate specification (track_layout.json, meta.gate_spec)
OPENING = 1.524  # m, 5 ft square opening
BORDER = 0.3048  # m, 1 ft frame
SINGLE_CENTER = 1.0668  # m above the frame base: 3.5 ft
DOUBLE_UP_CENTER = 2.8956  # m above the frame base: 9.5 ft (upper opening of a 13 ft double gate)


@dataclass
class Gate:
    center: np.ndarray
    normal: np.ndarray
    name: str = ""
    opening: float = OPENING
    border: float = BORDER

    def __post_init__(self):
        self.center = np.asarray(self.center, float)
        n = np.asarray(self.normal, float)
        n[2] = 0.0
        self.normal = n / np.linalg.norm(n)
        self.up = np.array([0.0, 0.0, 1.0])
        self.lateral = np.cross(self.up, self.normal)

    @property
    def half(self) -> float:
        return self.opening / 2

    @property
    def outer_half(self) -> float:
        return self.opening / 2 + self.border

    def local(self, p) -> np.ndarray:
        """(axial, lateral, vertical) coordinates of point p; axial < 0 before the gate."""
        d = np.asarray(p, float) - self.center
        return np.array([d @ self.normal, d @ self.lateral, d @ self.up])


@dataclass
class Track:
    name: str
    gates: List[Gate]
    start: np.ndarray
    start_yaw: float
    loop: bool = False
    laps: int = 1
    meta: dict = field(default_factory=dict)

    def sequence(self) -> List[Gate]:
        """Gates in flying order, repeated for ``laps`` laps on a loop track."""
        return list(self.gates) * (self.laps if self.loop else 1)


def _yaw_to(a, b) -> float:
    d = np.asarray(b, float) - np.asarray(a, float)
    return float(np.arctan2(d[1], d[0]))


def oval(n: int = 8, rx: float = 9.0, ry: float = 5.5, z: float = 1.5, dz: float = 0.5, center=(0.0, 0.0),
         laps: int = 1, name: Optional[str] = None) -> Track:
    """n gates on an ellipse, flown counter-clockwise, opening heights varying by +-dz."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    gates = []
    for k, t in enumerate(th):
        c = np.array([center[0] + rx * np.cos(t), center[1] + ry * np.sin(t), z + dz * np.sin(2 * t)])
        tangent = np.array([-rx * np.sin(t), ry * np.cos(t), 0.0])
        gates.append(Gate(c, tangent, name=f"O{k}"))
    start = gates[0].center - 6.0 * gates[0].normal  # a 6 m run-up on the first gate's axis
    return Track(name or f"oval{n}", gates, start, _yaw_to(start, gates[0].center), loop=True, laps=laps)


def slalom(n: int = 6, spacing: float = 6.0, offset: float = 2.0, z: float = 1.5, dz: float = 0.4,
           name: Optional[str] = None) -> Track:
    """n gates along +x, alternately offset left and right; each gate faces the next."""
    cs = [np.array([spacing * (k + 1), offset * (-1) ** k, z + dz * ((k % 3) - 1)]) for k in range(n)]
    gates = []
    for k, c in enumerate(cs):
        prev = cs[k - 1] if k else np.array([0.0, 0.0, z])
        nxt = cs[k + 1] if k + 1 < n else c + np.array([spacing, 0, 0])
        gates.append(Gate(c, (c - prev) / np.linalg.norm(c - prev) + (nxt - c) / np.linalg.norm(nxt - c),
                          name=f"S{k}"))
    start = np.array([0.0, 0.0, z])
    return Track(name or f"slalom{n}", gates, start, 0.0)


def random_track(seed: int, n: int = 8, step=(5.0, 9.0), turn_deg: float = 60.0, z=(1.0, 2.5),
                 tilt_deg: float = 25.0) -> Track:
    """A random point-to-point course: each gate lies 5-9 m ahead of the previous one, the heading turns by up to
    turn_deg between gates, and each gate faces its incoming direction up to tilt_deg off."""
    rng = np.random.default_rng(seed)
    p = np.array([0.0, 0.0, rng.uniform(*z)])
    yaw = 0.0
    start, start_yaw = p.copy(), yaw
    gates = []
    for k in range(n):
        yaw += np.deg2rad(rng.uniform(-turn_deg, turn_deg))
        L = rng.uniform(*step)
        q = p + L * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        q[2] = rng.uniform(*z)
        face = yaw + np.deg2rad(rng.uniform(-tilt_deg, tilt_deg))
        gates.append(Gate(q, [np.cos(face), np.sin(face), 0.0], name=f"R{seed}_{k}"))
        p = q
    return Track(f"random{seed}", gates, start, start_yaw, meta=dict(seed=seed))


def load_falcongym(path: str, race: str, laps: int = 1) -> Track:
    """Read one race of a FalconGym ``track_layout.json``.

    A gate's opening centre is its frame-base midpoint raised by 1.0668 m (single gates and the DOWN opening of a
    double gate) or 2.8956 m (the UP opening). Its normal is horizontal and perpendicular to the base. The flying
    direction comes from the race's ``approaches[].from_xy`` when given, otherwise from the previous point (spawn or
    previous gate), and from the next gate when the previous point lies in the gate's plane.
    """
    with open(path) as f:
        layout = json.load(f)
    spec = layout["gates"]
    race_def = layout["tracks"][race]
    seq: Sequence[str] = race_def["sequence"]
    approach_from = {a["gate"]: np.array(a["from_xy"], float) for a in race_def.get("approaches", [])
                     if "from_xy" in a}

    def opening(gid: str):
        base_id, _, which = gid.partition("_")
        g = spec[base_id]
        left, right = (np.array(g["bottom_corners"][s], float) for s in ("left", "right"))
        mid = (left + right) / 2
        rise = DOUBLE_UP_CENTER if which == "UP" else SINGLE_CENTER
        across = right - left
        n = np.array([-across[1], across[0], 0.0])
        return mid + np.array([0, 0, rise]), n / np.linalg.norm(n)

    if "spawn" in race_def:
        start = np.array(race_def["spawn"]["pos"], float)
    else:
        start = np.array(layout["meta"]["start_blocks"]["centre_m"], float)
        start[2] = SINGLE_CENTER
    centers, normals = zip(*(opening(g) for g in seq))
    gates = []
    for k, gid in enumerate(seq):
        c, n = centers[k], normals[k]
        if gid in approach_from:
            ref = c[:2] - approach_from[gid]
        else:
            prev = centers[k - 1] if k else start
            ref = (c - prev)[:2]
            if abs(ref @ n[:2]) < 0.2 * np.linalg.norm(ref) and k + 1 < len(seq):  # previous point in the plane
                ref = (centers[k + 1] - c)[:2]
        sign = 1.0 if ref @ n[:2] >= 0 else -1.0
        gates.append(Gate(c, sign * n, name=gid))
    loop = bool(race_def.get("loop", False))
    if "spawn" in race_def and "yaw" in race_def["spawn"]:
        yaw = float(race_def["spawn"]["yaw"])
    else:
        yaw = _yaw_to(start, gates[0].center)
    return Track(race, gates, start, yaw, loop=loop, laps=laps,
                 meta=dict(source=path, description=race_def.get("description", "")))


def falcongym_races(path: str) -> List[str]:
    with open(path) as f:
        return list(json.load(f)["tracks"])
