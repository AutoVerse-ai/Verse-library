"""Loaded by make_gallery.py through PYTHONPATH: fig.show() saves a styled PNG instead of opening a browser."""
import itertools
import os
import webbrowser

if os.environ.get("GALLERY_OUT"):
    import plotly.graph_objects as go

    _count = itertools.count()
    _prefix = os.environ["GALLERY_OUT"]
    _title = os.environ.get("GALLERY_TITLE")

    def _save(self, *args, **kwargs):
        self.update_layout(
            template="plotly_white",
            width=1100,
            height=650,
            font=dict(family="Helvetica, Arial, sans-serif", size=16, color="#222"),
            title=dict(text=_title, x=0.5, xanchor="center", font=dict(size=20)) if _title else None,
            margin=dict(l=70, r=30, t=70 if _title else 30, b=60),
            legend=dict(bgcolor="rgba(255,255,255,0.8)"),
        )
        self.update_xaxes(title_font=dict(size=18), tickfont=dict(size=15))
        self.update_yaxes(title_font=dict(size=18), tickfont=dict(size=15))
        if any(getattr(t, "type", "") in ("mesh3d", "scatter3d") for t in self.data):
            self.update_layout(scene=dict(bgcolor="white", aspectmode="data"),
                               scene_camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9)))
        self.write_image(f"{_prefix}_{next(_count):02d}.png", scale=2)

    go.Figure.show = _save

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _save_mpl(*args, **kwargs):
        fig = plt.gcf()
        fig.set_size_inches(11, 6.5)
        if _title:
            fig.suptitle(_title, fontsize=16)
        for ax in fig.axes:
            ax.grid(True, color="#e5e5e5", linewidth=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.savefig(f"{_prefix}_{next(_count):02d}.png", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    plt.show = _save_mpl
    webbrowser.open = webbrowser.open_new = webbrowser.open_new_tab = lambda *a, **k: True

if os.environ.get("GALLERY_TREE"):
    # Save every verification result (and the scenario's map) so make_gallery.py can render it.
    import pickle

    from verse.scenario.scenario import Scenario

    _verify = Scenario.verify
    _runs = itertools.count()

    def _verify_and_save(self, *args, **kwargs):
        tree = _verify(self, *args, **kwargs)
        k = next(_runs)
        tree.dump(f"{os.environ['GALLERY_TREE']}_{k}.json")
        try:
            with open(f"{os.environ['GALLERY_TREE']}_{k}_map.pkl", "wb") as f:
                pickle.dump(self.map, f)
        except Exception:
            pass
        return tree

    Scenario.verify = _verify_and_save
