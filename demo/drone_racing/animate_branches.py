"""Animate a commit/skip branch tree saved by branch_tree.py.

usage: python animate_branches.py tree.pkl [out.gif] [--frames 120]

Left: top-down view of the track with every branch's reachable set at the current time, coloured by its mode, over
the sets reached earlier. Right: the branch tree, one bar per node from its start to its end time.
"""
import argparse
import os
import pickle
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np

from racing_agent import IX

COLORS = {"Approach": "#257de0", "Commit": "#00b894", "Skip": "#f47230", "Crashed": "#ec4647"}
LABELS = {"Approach": "approach (deciding)", "Commit": "committed", "Skip": "skipping", "Crashed": "crashed"}


def _tint(color, amount=0.75):
    from matplotlib.colors import to_rgb

    return tuple(1 - (1 - c) * (1 - amount) for c in to_rgb(color))


def boxes(node):
    """Per reachable box: t_lo, t_hi, x_lo, x_hi, y_lo, y_hi."""
    tr = node["trace"]
    lo, hi = tr[0::2], tr[1::2]
    m = min(len(lo), len(hi))
    lo, hi = lo[:m], hi[:m]
    ix, iy = 1 + IX["x"], 1 + IX["y"]
    return np.column_stack([lo[:, 0], hi[:, 0], np.minimum(lo[:, ix], hi[:, ix]), np.maximum(lo[:, ix], hi[:, ix]),
                            np.minimum(lo[:, iy], hi[:, iy]), np.maximum(lo[:, iy], hi[:, iy])])


def tree_layout(nodes):
    """Row of each node: leaves in depth-first order, a parent at its first child's row."""
    by_id = {n["id"]: n for n in nodes}
    child_ids = {c for n in nodes for c in n["children"]}
    roots = [n["id"] for n in nodes if n["id"] not in child_ids]
    row, nxt = {}, [0]

    def place(i):
        kids = by_id[i]["children"]
        if not kids:
            row[i] = nxt[0]
            nxt[0] += 1
            return row[i]
        rows = [place(c) for c in kids]
        row[i] = rows[0]
        return row[i]

    for r in roots:
        place(r)
    return row, max(nxt[0], 1)


def draw_gates(ax, track):
    for g in track.sequence()[:len(track.gates)]:
        c, l = g.center[:2], g.lateral[:2] / max(np.linalg.norm(g.lateral[:2]), 1e-9)
        for s in (-1, 1):
            a, b = c + s * g.half * l, c + s * g.outer_half * l
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#333", lw=4, solid_capstyle="butt", zorder=3)
        ax.plot(*zip(c - g.half * l, c + g.half * l), color="#bbb", lw=1, ls=":", zorder=3)


def animate(path, out, frames=120, fps=12):
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Patch, Rectangle

    with open(path, "rb") as f:
        data = pickle.load(f)
    nodes, track = data["nodes"], data["track"]
    B = {n["id"]: boxes(n) for n in nodes}
    mode = {n["id"]: ("Crashed" if n["mode"][1] == "Collided" else n["mode"][0]) for n in nodes}
    span = {n["id"]: (B[n["id"]][0, 0], B[n["id"]][-1, 1]) for n in nodes}
    row, nrows = tree_layout(nodes)
    t_end = max(e for _, e in span.values())
    allb = np.vstack(list(B.values()))
    gx = np.array([g.center[0] for g in track.gates])
    gy = np.array([g.center[1] for g in track.gates])
    pad = 2.0
    xlim = (min(allb[:, 2].min(), gx.min()) - pad, max(allb[:, 3].max(), gx.max()) + pad)
    ylim = (min(allb[:, 4].min(), gy.min()) - pad, max(allb[:, 5].max(), gy.max()) + pad)
    title = (f"{track.name}: k = {data['k']:g}, contract width beta = {data['beta']:g}, "
             f"{data['speed']:g} m/s")
    legend = [Patch(facecolor=c, label=LABELS[m]) for m, c in COLORS.items()]
    images = []
    for t in np.linspace(0, t_end, frames):
        fig, (ax, at) = plt.subplots(1, 2, figsize=(13, 5.6), dpi=80, gridspec_kw=dict(width_ratios=[1.25, 1]))
        draw_gates(ax, track)
        active = 0
        for n in nodes:
            i = n["id"]
            b, color = B[i], COLORS.get(mode[i], "#888")
            past = b[b[:, 1] <= t]
            if len(past):
                ax.add_collection(PatchCollection([Rectangle((r[2], r[4]), r[3] - r[2], r[5] - r[4]) for r in past],
                                                  facecolor=_tint(color), edgecolor="none", zorder=1))
            now = b[(b[:, 0] <= t) & (b[:, 1] >= t)]
            if len(now) and span[i][0] <= t <= span[i][1] and not (n["children"] and t >= span[i][1] - 1e-9):
                active += 1
                ax.add_collection(PatchCollection([Rectangle((r[2], r[4]), r[3] - r[2], r[5] - r[4]) for r in now],
                                                  facecolor=color, edgecolor="black", lw=0.6, zorder=4))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"t = {t:4.2f} s, {active} branch{'es' if active != 1 else ''}", fontsize=12)
        ax.legend(handles=legend, loc="upper right", fontsize=8)
        for i, (s, e) in span.items():  # branch tree up to time t
            if s > t:
                continue
            at.plot([s, min(e, t)], [row[i], row[i]], color=COLORS.get(mode[i], "#888"), lw=6,
                    solid_capstyle="butt")
            for n in nodes:
                if n["id"] == i:
                    for c in n["children"]:
                        if span[c][0] <= t:
                            at.plot([span[c][0]] * 2, [row[i], row[c]], color="#999", lw=1)
        at.axvline(t, color="#666", lw=0.8)
        at.set_xlim(0, t_end)
        at.set_ylim(nrows - 0.5, -0.5)
        at.set_yticks([])
        at.set_xlabel("time (s)")
        at.set_title("branch tree", fontsize=12)
        for side in ("top", "right"):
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
    ap.add_argument("tree")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--frames", type=int, default=120)
    a = ap.parse_args()
    animate(a.tree, a.out or os.path.splitext(a.tree)[0] + ".gif", a.frames)
