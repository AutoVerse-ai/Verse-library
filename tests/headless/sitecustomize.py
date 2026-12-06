"""Loaded through PYTHONPATH by tests/run_demos.py: demos run without opening windows or browsers."""
import os
import webbrowser

os.environ.setdefault("MPLBACKEND", "Agg")
webbrowser.open = webbrowser.open_new = webbrowser.open_new_tab = lambda *a, **k: True

try:
    import plotly.graph_objects as go
    import plotly.io as pio

    go.Figure.show = lambda self, *a, **k: None
    go.Figure.write_html = lambda self, *a, **k: None  # several demos write figure.html next to themselves
    pio.show = lambda *a, **k: None
except ImportError:
    pass

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.show = lambda *a, **k: None
except ImportError:
    pass
