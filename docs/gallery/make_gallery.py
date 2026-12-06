"""Regenerate the README gallery: run selected demos and render their reachable sets.

usage: python docs/gallery/make_gallery.py [name ...]      (all entries when no name is given)
Needs Verse with auto_LiRPA (for the sensor-program demos) and kaleido (`pip install "verse-lib[export]"`).
Each demo runs unchanged. The hook in hook/sitecustomize.py saves every verification result, and replaces
fig.show() with a styled PNG export for the entries that keep the demo's own figure.
"""
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(REPO, "docs", "source", "figs", "gallery")
sys.path.insert(0, HERE)

# kind "3d": reach tubes in (x, y, time) from the saved verification tree; "xyz": reach tubes in (x, y, z) for 3-D
# agents; "gif": top-down animation; "gif3d": 3-D animation; "native": the demo's own figure. "opts" go to the
# renderer in render.py; "map": False leaves the scenario's map out of the figure.
CHIEF = dict(x=0, y=0, label="chief", color="black", marker="*")
NPC = "#9a9a9a"
from render import PALETTE  # noqa: E402
GALLERY = {
    "spacecraft_reach_avoid": dict(
        kind="gif", script="demo/spacecraft/reach_avoid/verify_reach_avoid.py", args=["--no-plot"], map=False,
        title="Spacecraft reach-avoid",
        opts=dict(agents=["deputy"], labels={"deputy": "deputy (reachable set)"}, footprint=None, equal=True,
                  figsize=(5.0, 8.6), x_title="x (km)", y_title="y (km)", time_scale=1 / 60, time_unit="min",
                  frames=100, legend_loc="upper right", ring=True,
                  markers=[CHIEF, dict(x=0, y=-75, label="obstacle spacecraft", color="#555", marker="s")],
                  circles=[dict(x=0, y=-75, r=5, label="5 km avoidance radius", color="#555")])),
    "spacecraft_switch_track": dict(
        kind="gif", script="demo/spacecraft/switch_track/verify_two_deputies.py", args=["--no-plot"], map=False,
        title="Two deputies switching tracks",
        opts=dict(labels={"deputy": "deputy 1", "deputy_ahead": "deputy 2"}, footprint=None, equal=True,
                  figsize=(5.0, 8.6), x_title="x (km)", y_title="y (km)", time_scale=1 / 60, time_unit="min",
                  frames=100, legend_loc="upper right", ring=True, markers=[CHIEF])),
    "highway": dict(
        kind="gif", script="demo/highway/m2_2c5n/m2_2c5n.py", args=["v"],
        title="Two controlled cars among five NPC cars",
        opts=dict(heading_dim=3, labels={"car1": "controlled car 1", "car3": "controlled car 2",
                          **{f"car{k}": "NPC cars" for k in (2, 4, 5, 6, 7)}},
                  colors={"car1": PALETTE[0], "car3": PALETTE[1], **{f"car{k}": NPC for k in (2, 4, 5, 6, 7)}},
                  frames=100, figsize=(11, 4.6))),
    "highway_animation": dict(
        kind="gif", script="demo/highway/m1_1c2n/m1_1c2n.py", args=["v"],
        title="Highway, one controlled car and two NPC cars: reachable sets",
        opts=dict(heading_dim=3, labels={"car1": "controlled car", "car2": "NPC car 1", "car3": "NPC car 2"})),
    "curved_highway": dict(
        kind="gif", script="demo/highway/m4_1c2n/m4_1c2n.py", args=["v"],
        title="Curved road from an OpenDRIVE file",
        opts=dict(labels={"car1": "controlled car", "car2": "NPC car 1", "car3": "NPC car 2"},
                  heading_dim=3, equal=True,
                  figsize=(11, 6.2), frames=100, legend_cols=3)),
    "drone_figure8": dict(
        kind="gif3d", script="demo/quadrotor/m6_2q/m6_2q.py", args=["v"],
        title="Two quadrotors on stacked figure-8 tracks",
        opts=dict(labels={"test1": "quadrotor 1", "test2": "quadrotor 2"})),
}


def run_demo(name, spec, tmp):
    env = dict(os.environ, GALLERY_TREE=os.path.join(tmp, "tree"), GALLERY_TITLE=spec["title"], MPLBACKEND="Agg",
               PYTHONWARNINGS="ignore", GALLERY_OUT=os.path.join(tmp, "fig") if spec["kind"] == "native" else "")
    path = os.path.join(REPO, spec["script"])
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "hook"), REPO, os.path.dirname(path)]
                                        + [p for p in [os.environ.get("PYTHONPATH")] if p])
    # Run from the script's folder; older demos name their controllers relative to the repository root.
    for cwd in (os.path.dirname(path), REPO):
        p = subprocess.run([sys.executable, path] + spec["args"], cwd=cwd, env=env, capture_output=True, text=True)
        if "FileNotFoundError" not in p.stderr:
            break
    if p.returncode != 0:
        raise RuntimeError(f"{name}: exit {p.returncode}\n{p.stderr[-1500:]}")


def main(names, render_only=False):
    import render

    os.makedirs(OUT, exist_ok=True)
    for name in names:
        spec = GALLERY[name]
        tmp = os.path.join(HERE, ".runs", name)  # saved trees, reused by --render-only
        start = time.time()
        if not render_only:
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            try:
                run_demo(name, spec, tmp)
            except RuntimeError as e:
                print(f"!! {e}")
                continue
        if spec["kind"] == "native":
            made = sorted(glob.glob(os.path.join(tmp, "fig_*.png")))
            if not made:
                print(f"!! {name}: the demo showed no figure")
                continue
            shutil.copy(made[0], os.path.join(OUT, f"{name}.png"))
            out = f"{name}.png"
        else:
            tree, lane_map = render.load(os.path.join(tmp, "tree_0.json"), os.path.join(tmp, "tree_0_map.pkl"))
            if spec["kind"] == "xyz":
                opts = {k: spec[k] for k in ("labels", "x_title", "y_title", "z_title", "stride") if k in spec}
                fig = render.figure_xyz(tree, lane_map, title=spec["title"], **opts)
                out = f"{name}.png"
                fig.write_image(os.path.join(OUT, out), scale=2)
            elif spec["kind"] == "3d":
                opts = {k: spec[k] for k in ("labels", "x_title", "y_title", "t_title", "time_aspect", "stride")
                        if k in spec}
                fig = render.figure_xyt(tree, lane_map, title=spec["title"], **opts)
                out = f"{name}.png"
                fig.write_image(os.path.join(OUT, out), scale=2)
            elif spec["kind"] == "gif3d":
                out = f"{name}.gif"
                render.gif_xyz(tree, os.path.join(OUT, out), lane_map, title=spec["title"], **spec.get("opts", {}))
            else:
                out = f"{name}.gif"
                render.gif_topdown(tree, os.path.join(OUT, out), lane_map if spec.get("map", True) else None,
                                   title=spec["title"], **spec.get("opts", {}))
        print(f"{name}: {time.time() - start:.0f} s -> docs/source/figs/gallery/{out}")


if __name__ == "__main__":
    only = "--render-only" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(names or list(GALLERY), render_only=only)
