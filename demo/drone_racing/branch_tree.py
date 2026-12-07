"""Reachability over the perception contract: the commit/skip branch tree of a race.

usage: python branch_tree.py [--track oval8] [--k 2] [--beta 2] [--speed 8] [--horizon 6]

The gate-estimate errors u_lat and u_vert range over [-beta, beta] (the contract M(x, c)); everything else starts at
a point. Verse computes reachable sets on the reduced model with DryVR and branches wherever the commit or skip
guard holds for part of the set.
"""
import argparse
import os
import pickle
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.environ["PYTHONPATH"] = os.pathsep.join([_HERE] + [p for p in [os.environ.get("PYTHONPATH")] if p])

import numpy as np

from verse import Scenario, ScenarioConfig

from fly import LOGIC, make_track
from racing_agent import IX, RacingDrone, initial_state


def verify(track, k, beta, speed, horizon, model="reduced"):
    drone = RacingDrone("drone", track, LOGIC, model=model, speed=speed, stop_at_event=False)
    scenario = Scenario(ScenarioConfig(parallel=False, print_level=0))
    scenario.add_agent(drone)
    lo = initial_state(track, k, u=(-beta, -beta), model=model)
    hi = initial_state(track, k, u=(beta, beta), model=model)
    scenario.set_init_single("drone", [lo, hi], ("Approach", "Start"))
    t0 = time.time()
    tree = scenario.verify(horizon, 0.02)
    return tree, time.time() - t0


def save(tree, track, path, **meta):
    """The tree as plain data: per node its id, modes, start time, children and reachable boxes."""
    nodes = [dict(id=n.id, mode=tuple(n.mode["drone"]), start=n.start_time, children=[c.id for c in n.child],
                  trace=np.array(n.trace["drone"])) for n in tree.nodes]
    with open(path, "wb") as f:
        pickle.dump(dict(nodes=nodes, track=track, **meta), f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="oval8")
    ap.add_argument("--layout", default=None)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--horizon", type=float, default=6.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    track = make_track(a.track, a.layout)
    tree, wall = verify(track, a.k, a.beta, a.speed, a.horizon)
    print(f"{track.name}: k={a.k}, beta={a.beta}, {a.speed} m/s, {a.horizon} s: {len(tree.nodes)} nodes, {wall:.0f} s")
    parent = {c.id: n.id for n in tree.nodes for c in n.child}
    for node in tree.nodes:
        tr = np.array(node.trace["drone"])  # rows alternate lower and upper corners of the reachable boxes
        rng = lambda f, row: f"{tr[row][1 + IX[f]]:.0f}" if tr[row][1 + IX[f]] == tr[row + 1][1 + IX[f]] else \
            f"{tr[row][1 + IX[f]]:.0f}-{tr[row + 1][1 + IX[f]]:.0f}"
        print(f"  node {node.id:3d} <- {parent.get(node.id, '-')!s:>3} {'/'.join(node.mode['drone']):18s}"
              f" t {node.start_time:5.2f}-{tr[-1][0]:5.2f} gate {rng('gate', 0)}"
              f"  P {rng('passes', -2)} M {rng('misses', -2)} X {rng('collisions', -2)}")
    out = a.out or os.path.join(_HERE, f"tree_{track.name}_k{a.k:g}_b{a.beta:g}_v{a.speed:g}.pkl")
    save(tree, track, out, k=a.k, beta=a.beta, speed=a.speed)
