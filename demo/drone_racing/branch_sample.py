"""Branching of the commit/skip logic over the perception contract, by sampling it.

usage: python branch_sample.py --track random3 [--k 2] [--beta 3] [--n 9] [--speed 8] [--model reduced] [--gif out.gif]

The gate-estimate error (u_lat, u_vert) takes every value of an n x n grid over [-beta, beta]^2, the same at every
gate, with no own-pose error. Each value is one Verse simulation. Runs are grouped by what happened at each gate
(commit or skip, then pass, miss or collision), which gives the branch tree of the logic over the contract M(x, c).
The animation shows every run on the track, coloured by its current mode, next to the tree drawn up to the
current time with edge widths proportional to the number of runs.
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.environ["PYTHONPATH"] = os.pathsep.join([_HERE] + [p for p in [os.environ.get("PYTHONPATH")] if p])

import numpy as np

from verse import Scenario, ScenarioConfig

from fly import LOGIC, make_track
from racing_agent import IX, RacingDrone, initial_state

COLORS = {"Approach": "#257de0", "Commit": "#00b894", "Skip": "#f47230", "Crashed": "#ec4647", "Done": "#9a9a9a"}
OUTCOME = {"Passed": "pass", "Missed": "miss", "Collided": "collision"}


def run_one(track, k, u, speed, model):
    drone = RacingDrone("drone", track, LOGIC, model=model, speed=speed)
    sc = Scenario(ScenarioConfig(parallel=False, print_level=0))
    sc.add_agent(drone)
    init = initial_state(track, k, u=u, model=model)
    sc.set_init_single("drone", [init, init], ("Approach", "Start"))
    length = sum(np.linalg.norm(b.center - a.center) for a, b in zip(track.sequence()[:-1], track.sequence()[1:]))
    tree = sc.simulate(2.5 * (length + 8) / speed + 4, 0.02)
    segs, events = [], []  # (t0, t1, mode, xy rows), (time, gate, decision, outcome)
    node, decision = tree.root, None
    while node is not None:
        tr = np.array(node.trace["drone"])
        race, outcome = node.mode["drone"]
        if race in ("Commit", "Skip"):
            decision = race
        if node.child:  # the trace runs on past the transition; keep it up to the child's start (times are absolute)
            tr = tr[:int(np.searchsorted(tr[:, 0], node.child[0].start_time + 1e-9)) + 1]
        label = "Crashed" if outcome == "Collided" else race
        if label == "Approach" and tr[0, 1 + IX["gate"]] >= len(track.sequence()) - 0.5:
            label = "Done"
        segs.append((tr[0, 0], tr[-1, 0], label, tr[:, [0, 1 + IX["x"], 1 + IX["y"]]]))
        if node.child:
            child = node.child[0]
            c_out = child.mode["drone"][1]
            g = int(round(tr[-1, 1 + IX["gate"]]))
            if int(round(np.array(child.trace["drone"])[0, 1 + IX["gate"]])) == g + 1:
                events.append((child.start_time, g, decision or "Approach", OUTCOME[c_out]))
                decision = None
        node = node.child[0] if node.child else None
    return segs, events


def sample(track, k, beta, n, speed, model):
    grid = np.linspace(-beta, beta, n)
    return [run_one(track, k, (a, b), speed, model) for a in grid for b in grid]


def tree_of(runs):
    """Prefix tree of per-gate histories: node key = tuple of (decision, outcome); value = [count, first time]."""
    nodes = {(): [len(runs), 0.0]}
    for _, events in runs:
        key = ()
        for t, g, dec, out in events:
            key = key + ((dec, out),)
            if key not in nodes:
                nodes[key] = [0, t]
            nodes[key][0] += 1
            nodes[key][1] = min(nodes[key][1], t)
    return nodes


def animate(track, runs, out, title, frames=110, fps=12):
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from animate_branches import draw_gates

    nodes = tree_of(runs)
    depth = max(len(k) for k in nodes)
    # vertical position: leaves in sorted order, parents at the mean of their children
    leaves = sorted([k for k in nodes if not any(len(o) == len(k) + 1 and o[:len(k)] == k for o in nodes)])
    ypos = {k: i for i, k in enumerate(leaves)}
    for d in range(depth, -1, -1):
        for k in [k for k in nodes if len(k) == d and k not in ypos]:
            kids = [ypos[o] for o in nodes if len(o) == d + 1 and o[:d] == k]
            ypos[k] = float(np.mean(kids))
    edge_color = {"pass": "#00b894", "miss": "#f47230", "collision": "#ec4647"}
    t_end = max(seg[1] for segs, _ in runs for seg in segs)
    xy = np.vstack([seg[3][:, 1:] for segs, _ in runs for seg in segs])
    gx = np.array([g.center[0] for g in track.gates])
    gy = np.array([g.center[1] for g in track.gates])
    xlim = (min(xy[:, 0].min(), gx.min()) - 2, max(xy[:, 0].max(), gx.max()) + 2)
    ylim = (min(xy[:, 1].min(), gy.min()) - 2, max(xy[:, 1].max(), gy.max()) + 2)
    images = []
    for t in np.linspace(0, t_end, frames):
        fig, (ax, at) = plt.subplots(1, 2, figsize=(13, 5.6), dpi=80, gridspec_kw=dict(width_ratios=[1.2, 1]))
        draw_gates(ax, track)
        counts = {}
        for segs, _ in runs:
            for t0, t1, label, rows in segs:
                past = rows[rows[:, 0] <= t]
                if len(past) > 1:
                    ax.plot(past[:, 1], past[:, 2], color=COLORS[label], lw=0.6, alpha=0.25, zorder=1)
            cur = [s for s in segs if s[0] <= t <= s[1]] or [segs[-1]]
            t0, t1, label, rows = cur[-1]
            i = min(int(np.searchsorted(rows[:, 0], t)), len(rows) - 1)
            ax.plot(rows[i, 1], rows[i, 2], "o" if label != "Crashed" else "X", ms=6 if label != "Crashed" else 9,
                    color=COLORS[label], mec="black", mew=0.5, zorder=5)
            counts[label] = counts.get(label, 0) + 1
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"t = {t:4.2f} s   " + ", ".join(f"{v} {k.lower()}" for k, v in sorted(counts.items())),
                     fontsize=11)
        ax.legend(handles=[Line2D([], [], ls="", marker="o", color=c, mec="black", label=l) for l, c in
                           (("approach (deciding)", COLORS["Approach"]), ("committed", COLORS["Commit"]),
                            ("skipping", COLORS["Skip"]), ("crashed", COLORS["Crashed"]),
                            ("finished", COLORS["Done"]))],
                  loc="upper right", fontsize=8)
        for key, (cnt, tfirst) in nodes.items():
            if not key or tfirst > t:
                continue
            parent = key[:-1]
            dec, outc = key[-1]
            at.plot([len(parent), len(key)], [ypos[parent], ypos[key]], color=edge_color[outc],
                    lw=1 + 7 * cnt / len(runs), solid_capstyle="round", ls="-" if dec == "Commit" else "--")
        for key in nodes:
            if nodes[key][1] <= t:
                at.plot(len(key), ypos[key], "o", color="#333", ms=3)
        at.set_xlim(-0.3, depth + 0.3)
        at.set_ylim(len(leaves) - 0.5, -0.5)
        at.set_xticks(range(depth + 1))
        at.set_xlabel("gates crossed")
        at.set_yticks([])
        at.set_title(f"branch tree of {len(runs)} runs (solid: commit, dashed: skip)", fontsize=11)
        at.legend(handles=[Line2D([], [], color=c, lw=3, label=l) for l, c in edge_color.items()],
                  loc="lower left", fontsize=8)
        for side in ("top", "right", "left"):
            at.spines[side].set_visible(False)
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)
    images += [images[-1]] * (2 * fps)
    imageio.mimsave(out, images, duration=1 / fps, loop=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="random3")
    ap.add_argument("--layout", default=None)
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--speed", type=float, default=8.0)
    ap.add_argument("--model", default="reduced")
    ap.add_argument("--gif", default=None)
    a = ap.parse_args()
    track = make_track(a.track, a.layout)
    runs = sample(track, a.k, a.beta, a.n, a.speed, a.model)
    nodes = tree_of(runs)
    print(f"{track.name}: {len(runs)} runs, {len(nodes)} tree nodes")
    for key, (cnt, t) in sorted(nodes.items(), key=lambda kv: (len(kv[0]), kv[0])):
        print(f"  {'/'.join(d[0] + o[0].upper() for d, o in key) or 'start':40s} {cnt:4d} runs, from t = {t:.2f} s")
    out = a.gif or os.path.join(_HERE, f"branches_{track.name}_k{a.k:g}_b{a.beta:g}_v{a.speed:g}.gif")
    title = f"{track.name}: k = {a.k:g}, gate-estimate error over [-{a.beta:g}, {a.beta:g}] sigma, {a.speed:g} m/s"
    animate(track, runs, out, title)
    print(f"-> {out}")
