"""Fly one race in Verse and report what happened at each gate.

usage: python fly.py [--track oval8|slalom6|random<seed>|<race> --layout track_layout.json] [--k 2] [--speed 5]
                     [--model full|reduced] [--seed 0] [--perfect] [--plot]
"""
import argparse
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.environ["PYTHONPATH"] = os.pathsep.join([_HERE] + [p for p in [os.environ.get("PYTHONPATH")] if p])

import numpy as np

from verse import Scenario, ScenarioConfig

from perception import PerceptionParams
from racing_agent import FIELDS, IX, RacingDrone, initial_state
from tracks import load_falcongym, oval, random_track, slalom

LOGIC = os.path.join(_HERE, "racing_logic.py")


def make_track(name: str, layout: str = None, laps: int = 1):
    if name.startswith("oval"):
        return oval(int(name[4:] or 8), laps=laps)
    if name.startswith("slalom"):
        return slalom(int(name[6:] or 6))
    if name.startswith("random"):
        return random_track(int(name[6:] or 0))
    if layout is None:
        raise SystemExit(f"track {name}: give --layout path/to/track_layout.json")
    return load_falcongym(layout, name, laps=laps)


def run(track, k: float = 2.0, speed: float = 5.0, model: str = "full", seed: int = 0, perfect: bool = False,
        perception: PerceptionParams = None, horizon: float = None, verbose: bool = True, alpha: float = 1.0):
    """Simulate one race. Gate-estimate errors alpha * sigma * u with u ~ N(0, 1) per gate and axis (alpha: the
    detector's miscalibration); own-pose error e ~ N(0, 1) per axis."""
    perception = perception or PerceptionParams()
    rng = np.random.default_rng(seed)
    n = len(track.sequence())
    u_table = np.zeros((n, 2)) if perfect else rng.standard_normal((n, 2))
    e_own = (0.0, 0.0, 0.0) if perfect else tuple(rng.standard_normal(3))
    drone = RacingDrone("drone", track, LOGIC, model=model, speed=speed, perception=perception, u_table=u_table)
    scenario = Scenario(ScenarioConfig(parallel=False, print_level=0))
    scenario.add_agent(drone)
    init = initial_state(track, k, u=(alpha, alpha), e_own=e_own, model=model)
    scenario.set_init_single("drone", [init, init], ("Approach", "Start"))
    length = sum(np.linalg.norm(b.center - a.center) for a, b in zip(track.sequence()[:-1],
                                                                       track.sequence()[1:]))
    horizon = horizon or 3.0 * (length + np.linalg.norm(track.sequence()[0].center - track.start)) / speed + 5.0
    t0 = time.time()
    tree = scenario.simulate(horizon, 0.02)
    outcome = summarize(tree, n)
    outcome.update(track=track.name, k=k, speed=speed, model=model, seed=seed, alpha=alpha, wall=time.time() - t0)
    if verbose:
        print(f"{track.name}: {n} gates, k={k}, {speed} m/s, {model} model, seed {seed}: "
              f"{outcome['passes']} passed, {outcome['misses']} skipped/missed, {outcome['collisions']} collisions, "
              f"finish {outcome['finish']}  ({outcome['wall']:.1f} s)")
        print("  per gate: " + " ".join(outcome["per_gate"]))
    return tree, outcome


def summarize(tree, n_gates: int) -> dict:
    """Walk the (single-branch) simulation tree: outcome of every gate and the decision taken before it."""
    per_gate, decisions = [], []
    node = tree.root
    last = None
    t_finish = None
    while node is not None:
        tr = np.array(node.trace["drone"])
        mode = node.mode["drone"][0]
        if mode in ("Commit", "Skip"):
            decisions.append(mode[0])
        last = tr[-1]
        if node.child:
            nxt = np.array(node.child[0].trace["drone"])[0]
            for key, tag in (("passes", "P"), ("misses", "M"), ("collisions", "X")):
                if nxt[1 + IX[key]] > last[1 + IX[key]] + 0.5:
                    per_gate.append(tag)
                    if len(per_gate) == n_gates and t_finish is None:
                        t_finish = nxt[0]
        node = node.child[0] if node.child else None
    s = last[1:]
    return dict(passes=int(round(s[IX["passes"]])), misses=int(round(s[IX["misses"]])),
                collisions=int(round(s[IX["collisions"]])), per_gate=per_gate, decisions=decisions,
                finish=f"{t_finish:.1f} s" if t_finish is not None else "not finished",
                finish_time=t_finish)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="oval8")
    ap.add_argument("--layout", default=None)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--model", default="full", choices=["full", "reduced"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1.0, help="true error spread / reported sigma")
    ap.add_argument("--perfect", action="store_true", help="no perception or own-pose error")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    tr = make_track(a.track, a.layout, a.laps)
    tree, out = run(tr, a.k, a.speed, a.model, a.seed, a.perfect, alpha=a.alpha)
    if a.plot:
        import plot_race
        plot_race.topdown(tree, tr, os.path.join(_HERE, f"{tr.name}_k{a.k:g}_s{a.seed}.png"))
