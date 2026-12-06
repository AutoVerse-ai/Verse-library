"""Render saved verification trees: 3-D (x, y, time) reach tubes with Plotly, and top-down animations as GIFs."""
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go

from verse.analysis.analysis_tree import AnalysisTree
from verse.plotter.plotter3D import plot_boxes_3d

PALETTE = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#e377c2", "#8c564b", "#bcbd22"]
Box = Tuple[float, float, float, float, float, float]  # x_lo, x_hi, y_lo, y_hi, t_lo, t_hi


def load(tree_json: str, map_pkl: Optional[str] = None):
    tree = AnalysisTree.load(tree_json)
    lane_map = None
    if map_pkl:
        try:
            with open(map_pkl, "rb") as f:
                lane_map = pickle.load(f)
        except Exception:
            lane_map = None
    return tree, lane_map


def node_boxes(tree: AnalysisTree, agent_id: str, x_dim: int = 1, y_dim: int = 2) -> List[List[Box]]:
    """One agent's reach-tube boxes, node by node: x and y extent and the time interval each box covers."""
    per_node = []
    for node in tree.nodes:
        trace = node.trace.get(agent_id)
        if trace is None:
            continue
        per_node.append([(trace[i][x_dim], trace[i + 1][x_dim], trace[i][y_dim], trace[i + 1][y_dim],
                          trace[i][0], trace[i + 1][0]) for i in range(0, len(trace) - 1, 2)])
    return per_node


def agent_boxes(tree: AnalysisTree, agent_id: str, x_dim: int = 1, y_dim: int = 2) -> List[Box]:
    """Every box of one agent's reach tube, over all nodes."""
    return [b for boxes in node_boxes(tree, agent_id, x_dim, y_dim) for b in boxes]


def merge_boxes(boxes: List[Box], k: int) -> List[Box]:
    """Bounding box of every k consecutive boxes of one node: fewer boxes, still containing every reachable state."""
    if k <= 1:
        return boxes
    out = []
    for i in range(0, len(boxes), k):
        b = np.array(boxes[i:i + k])
        out.append((b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max(), b[:, 4].min(), b[:, 5].max()))
    return out


def widen(boxes: List[Box], min_x: float, min_y: float) -> List[Box]:
    """For display only: give zero-width boxes (exact trajectories, e.g. NPC cars) a visible minimum size."""
    out = []
    for x0, x1, y0, y1, t0, t1 in boxes:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hx, hy = max((x1 - x0) / 2, min_x / 2), max((y1 - y0) / 2, min_y / 2)
        out.append((cx - hx, cx + hx, cy - hy, cy + hy, t0, t1))
    return out


def agent_ids(tree: AnalysisTree) -> List[str]:
    ids = []
    for node in tree.nodes:
        for a in node.trace:
            if a not in ids:
                ids.append(a)
    return ids


def lane_polylines(lane_map, samples: int = 60) -> List[np.ndarray]:
    """Left and right boundary of every lane segment of a 2-D map, as arrays of (x, y) points."""
    lines = []
    if lane_map is None:
        return lines
    for lane in getattr(lane_map, "lane_dict", {}).values():
        for seg in lane.segment_list:
            s = np.linspace(0, seg.length, samples)
            for side in (-0.5, 0.5):
                pts = np.array([seg.position(si, side * seg.width_at(si))[:2] for si in s])
                lines.append(pts)
    return lines


def figure_xyt(tree: AnalysisTree, lane_map=None, title: str = "", labels: Optional[Dict[str, str]] = None,
               agents: Optional[Sequence[str]] = None, x_dim: int = 1, y_dim: int = 2, x_title: str = "x",
               y_title: str = "y", t_title: str = "time", time_aspect: float = 0.9, stride: int = 1) -> go.Figure:
    """Reach tubes in (x, y, time): each agent's reachable boxes stacked along the time axis."""
    fig = go.Figure()
    agents = list(agents or agent_ids(tree))
    t_max = 0.0
    xs, ys = [], []
    raw = {a: agent_boxes(tree, a, x_dim, y_dim) for a in agents}
    allb = np.array([b for bs in raw.values() for b in bs])
    span_x, span_y = np.ptp(allb[:, :2]), np.ptp(allb[:, 2:4])
    for k, a in enumerate(agents):
        merged = [b for boxes in node_boxes(tree, a, x_dim, y_dim) for b in merge_boxes(boxes, stride)]
        boxes = widen(merged, 0.006 * span_x, 0.02 * span_y)
        if not boxes:
            continue
        b = np.array(boxes)
        t_max = max(t_max, b[:, 5].max())
        xs += [b[:, 0].min(), b[:, 1].max()]
        ys += [b[:, 2].min(), b[:, 3].max()]
        fig = plot_boxes_3d([((x0, y0, t0), (x1, y1, t1)) for x0, x1, y0, y1, t0, t1 in boxes], ax=fig,
                            color=PALETTE[k % len(PALETTE)], trans=0.35, edge=False,
                            name=(labels or {}).get(a, a))
    for pts in lane_polylines(lane_map):
        fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=np.zeros(len(pts)), mode="lines",
                                   line=dict(color="#555", width=3), showlegend=False, hoverinfo="skip"))
    dx, dy = (max(xs) - min(xs)) or 1, (max(ys) - min(ys)) or 1
    # Fixed proportions: a 100 m road 12 m wide would otherwise be a sliver. Axis labels carry the units.
    ax_style = dict(tickfont=dict(size=11), title_font=dict(size=14), gridcolor="#e6e6e6", showbackground=False)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        scene=dict(xaxis=dict(title=x_title, **ax_style), yaxis=dict(title=y_title, **ax_style),
                   zaxis=dict(title=t_title, **ax_style), aspectmode="manual",
                   aspectratio=dict(x=1.7, y=max(0.6, min(1.7, 1.7 * dy / dx)), z=time_aspect), bgcolor="white"),
        scene_camera=dict(eye=dict(x=1.55, y=-1.45, z=0.85), center=dict(x=0, y=0, z=-0.15)),
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.85)"),
        template="plotly_white", width=1100, height=700, margin=dict(l=0, r=0, t=60, b=0),
        font=dict(family="Helvetica, Arial, sans-serif", size=15),
    )
    return fig


def gif_topdown(tree: AnalysisTree, out: str, lane_map=None, title: str = "", labels: Optional[Dict[str, str]] = None,
                agents: Optional[Sequence[str]] = None, x_dim: int = 1, y_dim: int = 2, frames: int = 80,
                fps: int = 12, xlim=None, ylim=None, x_title: str = "x (m)", y_title: str = "y (m)",
                footprint: Tuple[float, float] = (4.0, 1.8)) -> None:
    """Animated top-down view. Each frame shows the region each car can occupy at that time (its reachable
    positions enlarged by the car's footprint, solid) over the positions reachable earlier (faint)."""
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    agents = list(agents or agent_ids(tree))
    boxes = {a: np.array(agent_boxes(tree, a, x_dim, y_dim)) for a in agents}
    boxes = {a: b for a, b in boxes.items() if len(b)}
    t_end = max(b[:, 5].max() for b in boxes.values())
    allb = np.vstack(list(boxes.values()))
    xlim = xlim or (allb[:, 0].min() - 2, allb[:, 1].max() + 2)
    ylim = ylim or (allb[:, 2].min() - 1, allb[:, 3].max() + 1)
    lanes = lane_polylines(lane_map)
    if lanes:
        lane_y = np.concatenate([p[:, 1] for p in lanes])
        ylim = (min(ylim[0], lane_y.min() - 0.8), max(ylim[1], lane_y.max() + 0.8))
    images = []
    for t in np.linspace(0, t_end, frames):
        fig, ax = plt.subplots(figsize=(11, 4.2), dpi=90)
        if lanes:  # road surface, solid outer edges, dashed lane markings
            ax.axhspan(lane_y.min(), lane_y.max(), color="#efefef", zorder=0)
            edges = (lane_y.min(), lane_y.max())
            for pts in lanes:
                outer = np.isclose(pts[:, 1].mean(), edges, atol=0.05).any()
                ax.plot(pts[:, 0], pts[:, 1], color="#666" if outer else "#999", lw=2 if outer else 1.2,
                        ls="-" if outer else (0, (6, 6)), zorder=1)
        for k, (a, b) in enumerate(boxes.items()):
            color = PALETTE[k % len(PALETTE)]
            past = b[b[:, 5] <= t]
            now = b[(b[:, 4] <= t) & (b[:, 5] >= t)]
            hx, hy = footprint[0] / 2, footprint[1] / 2
            for sel, alpha, z, pad in ((past, 0.10, 2, (0, 0)), (now, 0.75, 3, (hx, hy))):
                if len(sel):
                    rects = [Rectangle((x0 - pad[0], y0 - pad[1]), x1 - x0 + 2 * pad[0], y1 - y0 + 2 * pad[1])
                             for x0, x1, y0, y1, _, _ in sel]
                    ax.add_collection(PatchCollection(rects, facecolor=color, edgecolor=color, alpha=alpha,
                                                      lw=0.6, zorder=z))
            ax.plot([], [], color=color, lw=8, label=(labels or {}).get(a, a))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(x_title)
        ax.set_ylabel(y_title)
        ax.set_title(f"{title}    t = {t:5.1f} s", fontsize=13)
        ax.legend(loc="upper left", fontsize=9, frameon=True, ncol=len(boxes))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)
    images += [images[-1]] * fps  # hold the last frame for a second
    imageio.mimsave(out, images, duration=1 / fps, loop=0)


def figure_xyz(tree: AnalysisTree, lane_map=None, title: str = "", labels: Optional[Dict[str, str]] = None,
               agents: Optional[Sequence[str]] = None, dims=(1, 2, 3), stride: int = 1, x_title: str = "x",
               y_title: str = "y", z_title: str = "z") -> go.Figure:
    """Reach tubes in physical (x, y, z) space, for 3-D agents such as quadrotors, over their 3-D track map."""
    from verse.plotter.plotter3D import plot3dMap

    fig = go.Figure()
    agents = list(agents or agent_ids(tree))
    xd, yd, zd = dims
    for k, a in enumerate(agents):
        boxes = []
        for node in tree.nodes:
            trace = node.trace.get(a)
            if trace is None:
                continue
            nb = [(trace[i][xd], trace[i + 1][xd], trace[i][yd], trace[i + 1][yd], trace[i][zd], trace[i + 1][zd])
                  for i in range(0, len(trace) - 1, 2)]
            boxes += merge_boxes(nb, stride)  # (x, y, z) extents; merge_boxes treats the third pair generically
        fig = plot_boxes_3d([((x0, y0, z0), (x1, y1, z1)) for x0, x1, y0, y1, z0, z1 in boxes], ax=fig,
                            color=PALETTE[k % len(PALETTE)], trans=0.35, edge=False, name=(labels or {}).get(a, a))
    if lane_map is not None:
        fig = plot3dMap(lane_map, color="#333", ax=fig, width=0.06, num=60)
    ax_style = dict(tickfont=dict(size=11), title_font=dict(size=14), gridcolor="#e6e6e6", showbackground=False)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        scene=dict(xaxis=dict(title=x_title, **ax_style), yaxis=dict(title=y_title, **ax_style),
                   zaxis=dict(title=z_title, **ax_style), aspectmode="manual",
                   aspectratio=dict(x=1.4, y=1.4, z=0.55), bgcolor="white"),  # height stretched: tracks 4 m apart
        scene_camera=dict(eye=dict(x=-1.3, y=-1.5, z=1.0), center=dict(x=0, y=0, z=-0.1)),
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.85)"),
        template="plotly_white", width=1100, height=700, margin=dict(l=0, r=0, t=60, b=0),
        font=dict(family="Helvetica, Arial, sans-serif", size=15),
    )
    return fig
