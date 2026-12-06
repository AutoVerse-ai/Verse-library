"""3-D plots of maps, reach tubes and polytopes with Plotly.

The functions take and return a plotly ``go.Figure`` as ``ax`` (a new figure when ``ax`` is None), so calls
chain: ``fig = plot3dMap(map, ax=fig); fig = plot3dReachtube(tree, "drone1", 1, 2, 3, "r", fig); fig.show()``.
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
import polytope as pc
from scipy.spatial import ConvexHull, QhullError

from verse.analysis.analysis_tree import AnalysisTree, AnalysisTreeNode
from verse.plotter.plotter3D_new import (  # noqa: F401  (tree plots, re-exported here)
    draw_map_3d,
    reachtube_tree_3d,
    simulation_tree_3d,
)

_COLORS = {"r": "red", "b": "blue", "g": "green", "k": "black", "y": "yellow", "c": "cyan", "m": "magenta", "w": "white"}

# Unit cube: 8 corners and the 12 triangles and 12 edges of its surface.
_CUBE_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
_CUBE_TRIANGLES = np.array([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
])
_CUBE_EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]


def _color(color: str) -> str:
    return _COLORS.get(color, color)


def _figure(ax) -> go.Figure:
    if ax is None:
        ax = go.Figure()
        ax.update_layout(scene=dict(aspectmode="data"))
    return ax


def _edge_trace(segments: List[Tuple[np.ndarray, np.ndarray]], color="black", width=1, opacity=0.5) -> go.Scatter3d:
    xs, ys, zs = [], [], []
    for a, b in segments:
        xs += [a[0], b[0], None]
        ys += [a[1], b[1], None]
        zs += [a[2], b[2], None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=width), opacity=opacity,
                        showlegend=False, hoverinfo="skip")


def plot_boxes_3d(boxes: Sequence[Tuple[Sequence[float], Sequence[float]]], ax=None, color="red", trans=0.2,
                  edge=True, name=None) -> go.Figure:
    """Axis-aligned boxes, each given as (lower corner, upper corner), drawn as a single mesh."""
    ax = _figure(ax)
    boxes = [(np.asarray(lo, float), np.asarray(hi, float)) for lo, hi in boxes]
    if not boxes:
        return ax
    verts, tris, segments = [], [], []
    for n, (lo, hi) in enumerate(boxes):
        corners = lo + _CUBE_CORNERS * (hi - lo)
        verts.append(corners)
        tris.append(_CUBE_TRIANGLES + 8 * n)
        if edge:
            segments += [(corners[a], corners[b]) for a, b in _CUBE_EDGES]
    verts, tris = np.vstack(verts), np.vstack(tris)
    ax.add_trace(go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], i=tris[:, 0], j=tris[:, 1], k=tris[:, 2],
                           color=_color(color), opacity=trans, flatshading=True, name=name,
                           showlegend=name is not None))
    if edge:
        ax.add_trace(_edge_trace(segments, width=1, opacity=0.12))
    return ax


def plot_polytope_3d(A, b, ax=None, color="red", trans=0.2, edge=True) -> go.Figure:
    """The 3-D polytope {x : A x <= b}, drawn as the convex hull of its vertices."""
    ax = _figure(ax)
    vertices = pc.extreme(pc.Polytope(A=np.asarray(A, float), b=np.asarray(b, float)))
    if vertices is None or len(vertices) < 4:
        return ax
    try:
        hull = ConvexHull(vertices)
    except QhullError:  # flat polytope: nothing with volume to draw
        return ax
    tri = hull.simplices
    ax.add_trace(go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2], i=tri[:, 0], j=tri[:, 1],
                           k=tri[:, 2], color=_color(color), opacity=trans, flatshading=True, showlegend=False))
    if edge:
        # Keep the triangle edges that separate facets with different outward normals (the polytope's edges).
        facets_of_edge: Dict[Tuple[int, int], List[int]] = {}
        for f, s in enumerate(tri):
            for a, c in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
                facets_of_edge.setdefault((min(a, c), max(a, c)), []).append(f)
        normals = hull.equations[:, :3]
        segments = [(vertices[a], vertices[c]) for (a, c), fs in facets_of_edge.items()
                    if len(fs) == 2 and not np.allclose(normals[fs[0]], normals[fs[1]], atol=1e-9)]
        ax.add_trace(_edge_trace(segments))
    return ax


def plot3dReachtubeSingle(tube, x_dim, y_dim, z_dim, ax, color, edge=True) -> go.Figure:
    """Boxes of one reach tube, given as a list of (lower bound, upper bound) state vectors."""
    boxes = [([lb[x_dim], lb[y_dim], lb[z_dim]], [ub[x_dim], ub[y_dim], ub[z_dim]]) for lb, ub in tube]
    return plot_boxes_3d(boxes, ax=ax, color=color, edge=edge)


def plot3dReachtube(root, agent_id, x_dim, y_dim, z_dim, color="b", ax=None, edge=True) -> go.Figure:
    """Reach tube of one agent over every node of a verification tree."""
    if isinstance(root, AnalysisTree):
        root = root.root
    boxes, queue = [], [root]
    while queue:
        node = queue.pop(0)
        trace = node.trace[agent_id]
        for i in range(0, len(trace) - 1, 2):
            lb, ub = trace[i], trace[i + 1]
            boxes.append(([lb[x_dim], lb[y_dim], lb[z_dim]], [ub[x_dim], ub[y_dim], ub[z_dim]]))
        queue += node.child
    return plot_boxes_3d(boxes, ax=ax, color=color, edge=edge, name=agent_id)


def plot3dMap(lane_map, color="k", ax=None, width=0.1, num=20) -> go.Figure:
    """Center lines of the lanes of a 3-D map. ``width`` is the lane radius in map units, scaled to a line width."""
    ax = _figure(ax)
    for lane in lane_map.lane_dict.values():
        if not getattr(lane, "plotted", True):
            continue
        for lane_seg in lane.segment_list:
            _, oc_x, oc_y, oc_z = lane_seg.get_lane_center(num)
            ax.add_trace(go.Scatter3d(x=oc_x, y=oc_y, z=oc_z, mode="lines", showlegend=False, hoverinfo="skip",
                                      line=dict(color=_color(color), width=max(2.0, 40 * width))))
    return ax


def plot_line_3d(start, end, ax=None, color="blue", line_width=1) -> go.Figure:
    ax = _figure(ax)
    ax.add_trace(_edge_trace([(np.asarray(start), np.asarray(end))], color=_color(color), width=line_width,
                             opacity=1.0))
    return ax


def plot_point_3d(points, ax=None, color="blue", point_size=100) -> go.Figure:
    ax = _figure(ax)
    pts = np.atleast_2d(np.asarray(points, float))
    ax.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers", showlegend=False,
                              marker=dict(color=_color(color), size=max(2.0, point_size / 20))))
    return ax
