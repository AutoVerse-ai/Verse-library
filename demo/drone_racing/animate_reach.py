"""Animate the reach trees of reach.py: reachable boxes on the track and the merged branch tree.

usage: python animate_reach.py reach.pkl [out.gif] [--frames 110]

Left: every cell's reachable boxes at the current time, coloured by mode, over the boxes reached earlier. Right: the
per-gate branches (commit or skip, then pass, miss or collision) of all cells' reach trees merged into one tree;
an edge's width is the number of contract cells in which Verse found that branch.
"""
import argparse
import os
import pickle
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np

from animate_branches import draw_gates, _tint

COLORS = {"Approach": "#257de0", "Commit": "#00b894", "Skip": "#f47230", "Crashed": "#ec4647", "Done": "#9a9a9a"}
EDGE = {"Passed": "#00b894", "Missed": "#f47230", "Collided": "#ec4647"}


def node_boxes(node, fields):
    tr = node["trace"]
    lo, hi = tr[0::2], tr[1::2]
    m = min(len(lo), len(hi))
    lo, hi = lo[:m], hi[:m]
    ix, iy = 1 + fields.index("x"), 1 + fields.index("y")
    return np.column_stack([lo[:, 0], hi[:, 0], lo[:, ix], hi[:, ix], lo[:, iy], hi[:, iy]])


def label(mode):
    race, gate, outcome = mode
    if outcome == "Collided":
        return "Crashed"
    if gate == "Finished":
        return "Done"
    return race


def paths(cell):
    """Per root-to-leaf path of a cell's tree: list of (time, gate, decision, outcome) crossings."""
    by_id = {n["id"]: n for n in cell["nodes"]}
    kids = {n["id"]: n["children"] for n in cell["nodes"]}
    roots = set(by_id) - {c for n in cell["nodes"] for c in n["children"]}
    out = []

    def walk(i, events, decision):
        n = by_id[i]
        race, gate, outcome = n["mode"]
        if race in ("Commit", "Skip"):
            decision = race
        if not kids[i]:
            out.append(events)
            return
        for c in kids[i]:
            cr, cg, co = by_id[c]["mode"]
            if cg != gate:  # a crossing
                walk(c, events + [(by_id[c]["start"], gate, decision or "Approach", co)], None)
            else:
                walk(c, events, decision)

    for r in roots:
        walk(r, [], None)
    return out


def merged_tree(cells):
    nodes = {(): [set(range(len(cells))), 0.0]}
    for ci, cell in enumerate(cells):
        for events in paths(cell):
            key = ()
            for t, g, dec, out in events:
                key = key + ((dec, out),)
                if key not in nodes:
                    nodes[key] = [set(), t]
                nodes[key][0].add(ci)
                nodes[key][1] = min(nodes[key][1], t)
    return nodes


def animate(path, out, frames=110, fps=12, until=None):
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    with open(path, "rb") as f:
        data = pickle.load(f)
    cells, track, fields = data["cells"], data["track"], data["fields"]
    items = []  # (boxes, label, has_children)
    for cell in cells:
        for n in cell["nodes"]:
            items.append((node_boxes(n, fields), label(n["mode"]), bool(n["children"])))
    if until:
        for cell in cells:
            cell["nodes"] = [n for n in cell["nodes"] if n["start"] <= until]
            keep = {n["id"] for n in cell["nodes"]}
            for n in cell["nodes"]:
                n["children"] = [c for c in n["children"] if c in keep]
    tree = merged_tree(cells)
    depth = max(len(k) for k in tree)
    leaves = sorted(k for k in tree if not any(len(o) == len(k) + 1 and o[:len(k)] == k for o in tree))
    ypos = {k: i for i, k in enumerate(leaves)}
    for d in range(depth, -1, -1):
        for k in [k for k in tree if len(k) == d and k not in ypos]:
            ypos[k] = float(np.mean([ypos[o] for o in tree if len(o) == d + 1 and o[:d] == k]))
    t_end = until or max(b[-1, 1] for b, _, _ in items)
    items = [(b[b[:, 0] <= t_end], lab, k) for b, lab, k in items if b[0, 0] <= t_end]
    allb = np.vstack([b for b, _, _ in items])
    gx = np.array([g.center[0] for g in track.gates])
    gy = np.array([g.center[1] for g in track.gates])
    xlim = (min(allb[:, 2].min(), gx.min()) - 2, max(allb[:, 3].max(), gx.max()) + 2)
    ylim = (min(allb[:, 4].min(), gy.min()) - 2, max(allb[:, 5].max(), gy.max()) + 2)
    beta = data["beta"]
    title = (f"{track.name}: reachable sets for gate-estimate error in [-{beta:g}, {beta:g}] sigma "
             f"({len(cells)} cells), k = {data['k']:g}, {data['speed']:g} m/s")
    images = []
    for t in np.linspace(0, t_end, frames):
        fig, (ax, at) = plt.subplots(1, 2, figsize=(13, 5.6), dpi=80, gridspec_kw=dict(width_ratios=[1.2, 1]))
        draw_gates(ax, track)
        past = {}
        now = {}
        for b, lab, has_kids in items:
            p = b[b[:, 1] <= t]
            if len(p):
                past.setdefault(lab, []).extend(Rectangle((r[2], r[4]), r[3] - r[2], r[5] - r[4]) for r in p[::2])
            if b[0, 0] <= t <= b[-1, 1] and not (has_kids and t > b[-1, 1] - 0.03):
                q = b[(b[:, 0] <= t) & (b[:, 1] >= t)]
                now.setdefault(lab, []).extend(Rectangle((r[2], r[4]), r[3] - r[2], r[5] - r[4]) for r in q)
        for lab, rects in past.items():
            ax.add_collection(PatchCollection(rects, facecolor=_tint(COLORS[lab], 0.8), edgecolor="none", zorder=1))
        for lab, rects in now.items():
            ax.add_collection(PatchCollection(rects, facecolor=COLORS[lab], edgecolor="black", lw=0.5, alpha=0.85,
                                              zorder=4))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"t = {t:4.2f} s", fontsize=11)
        ax.legend(handles=[Patch(facecolor=c, edgecolor="black", label=l) for l, c in
                           (("approach (deciding)", COLORS["Approach"]), ("committed", COLORS["Commit"]),
                            ("skipping", COLORS["Skip"]), ("crashed", COLORS["Crashed"]))],
                  loc="upper right", fontsize=8)
        for key, (cs, tfirst) in tree.items():
            if not key or tfirst > t:
                continue
            dec, outc = key[-1]
            at.plot([len(key) - 1, len(key)], [ypos[key[:-1]], ypos[key]], color=EDGE[outc],
                    lw=1 + 7 * len(cs) / len(cells), ls="-" if dec == "Commit" else "--", solid_capstyle="round")
        for key, (cs, tfirst) in tree.items():
            if tfirst <= t:
                at.plot(len(key), ypos[key], "o", color="#333", ms=3)
        at.set_xlim(-0.3, depth + 0.3)
        at.set_ylim(len(leaves) - 0.5, -0.5)
        at.set_xticks(range(depth + 1))
        at.set_xlabel("gates crossed")
        at.set_yticks([])
        at.set_title("branches found by Verse (solid: commit, dashed: skip)", fontsize=11)
        at.legend(handles=[Line2D([], [], color=c, lw=3, label=l.lower()) for l, c in EDGE.items()],
                  loc="lower left", fontsize=8)
        for side in ("top", "right", "left"):
            at.spines[side].set_visible(False)
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)
    images += [images[-1]] * (2 * fps)
    imageio.mimsave(out, images, duration=1 / fps, loop=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reach")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--frames", type=int, default=110)
    ap.add_argument("--until", type=float, default=None, help="end time of the animation")
    a = ap.parse_args()
    animate(a.reach, a.out or os.path.splitext(a.reach)[0] + ".gif", a.frames, until=a.until)
