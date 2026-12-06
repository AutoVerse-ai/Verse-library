import os
import sys

# Make this scenario's modules and demo/spacecraft/common importable, also in Ray worker processes.
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(os.path.dirname(_HERE), "common")
sys.path[:0] = [_HERE, _COMMON]
os.environ["PYTHONPATH"] = os.pathsep.join([_HERE, _COMMON] + [p for p in [os.environ.get("PYTHONPATH")] if p])

# from orbital_all_agent import OrbitalAgent
from baseline_agent import OrbitalAgent
from verse import Scenario, ScenarioConfig
from verse.analysis.verifier import ReachabilityMethod
from verse.plotter.plotter2D import *
from verse.plotter.plotter3D_new import *
from baseline_sensor import OrbitalSensor
from verse.analysis.parsed_wrap import clear_parse_cache
from verse.utils.star_diams import time_step_diameter_rect, sim_traces_to_dict_composed, sim_traces_to_diameters

import plotly.graph_objects as go
from enum import Enum, auto
import pickle
import time
import os 

n = 0.00438138 # constant equal to (\mu/r_e^3)^{-3}
n_nmt = 0.0012 # constant equal to (\mu/r_e^3)^{-3}
filename = os.path.join(_HERE, "refs.pkl")

class GOMode(Enum):
    Passive = auto()
    Active = auto()

class MoveMode(Enum):
    NMT = auto()
    Docking = auto()

colors = [
    # ["#CC0000", "#FF0000", "#FF3333", "#FF6666", "#FF9999", "#FFCCCC"],  # red
    ["#0000CC", "#0000FF", "#3333FF", "#6666FF", "#9999FF", "#CCCCFF"],  # blue
    ["#00CC00", "#00FF00", "#33FF33", "#66FF66", "#99FF99", "#CCFFCC"],  # green
    ["#CCCC00", "#FFFF00", "#FFFF33", "#FFFF66", "#FFFF99", "#FFE5CC"],  # yellow
    #   ['#66CC00', '#80FF00', '#99FF33', '#B2FF66', '#CCFF99', '#FFFFCC'], # yellowgreen
    ["#CC00CC", "#FF00FF", "#FF33FF", "#FF66FF", "#FF99FF", "#FFCCFF"],  # magenta
    #   ['#00CC66', '#00FF80', '#33FF99', '#66FFB2', '#99FFCC', '#CCFFCC'], # springgreen
    ["#00CCCC", "#00FFFF", "#33FFFF", "#66FFFF", "#99FFFF", "#CCFFE5"],  # cyan
    #   ['#0066CC', '#0080FF', '#3399FF', '#66B2FF', '#99CCFF', '#CCE5FF'], # cyanblue
    ["#CC6600", "#FF8000", "#FF9933", "#FFB266", "#FFCC99", "#FFE5CC"],  # orange
      ['#6600CC', '#7F00FF', '#9933FF', '#B266FF', '#CC99FF', '#E5CCFF'], # purple
    ["#00CC00", "#00FF00", "#33FF33", "#66FF66", "#99FF99", "#E5FFCC"],  # lime
    ["#CC0066", "#FF007F", "#FF3399", "#FF66B2", "#FF99CC", "#FFCCE5"],  # pink
]

def get_trace(trace: AnalysisTree) -> np.ndarray:
    return np.array(trace.root.trace['deputy'])


if __name__ == "__main__":
    import numpy as np
    from scenario_cli import parser, remove_files, report_ratios

    args = parser("Simplified docking with time-based guards: the Verse side of the CORA/JuliaReach "
                  "comparison (paper row tools-baseline).").parse_args()
    remove_files([filename])
    clear_parse_cache()

    input_code_name = os.path.join(_HERE, "baseline_controller.py")
    scenario = Scenario(ScenarioConfig(init_seg_length=1, parallel=False))
    dep = OrbitalAgent("deputy", file_name=input_code_name)
    scenario.add_agent(dep)
    scenario.set_sensor(OrbitalSensor())
    T, ts = 3600, 1
    ry = 75
    base = [0, ry + 10, 0, n_nmt / 2 * ry * .9, 0, 0]
    x0_nmt = [0, ry, 0, n_nmt / 2 * ry, 0, 0]
    x0_l = np.array(base + x0_nmt + [-2.5 for _ in range(3)] + [0 for _ in range(5)])  # true, reference, error, timers
    x0_u = np.array(base + x0_nmt + [2.5 for _ in range(3)] + [0 for _ in range(5)])
    scenario.set_init([[x0_l.tolist(), x0_u.tolist()]], [(GOMode.Passive, MoveMode.NMT)])

    start = time.perf_counter()
    trace = scenario.verify(T, ts)
    print(f'Ver/sim time: {time.perf_counter()-start:.3f}')
    report_ratios("", time_step_diameter_rect(trace, T, ts), 15)  # initial width: L1 diameter of the error box

    if args.sims > 0:
        sim_traces = []
        start = time.perf_counter()
        for i in range(args.sims):
            remove_files([filename])
            sim_traces.append(scenario.simulate(T, 1, seed=i))
        print(f'Runtime for {args.sims} sims, T={T}, ts=1: {time.perf_counter()-start:.2f}')
        report_ratios("Sim results: ", sim_traces_to_diameters(sim_traces), 15)
    remove_files([filename])

    if not args.no_plot:
        fig = go.Figure()
        fig = reachtube_tree(trace, None, fig, 1, 2, [1, 2], plot_color=colors)
        fig.data[0].name = 'True State'
        fig = reachtube_tree(trace, None, fig, 7, 8, [7, 8], plot_color=colors[1:])
        fig.data[-1].name = 'Ref State'
        axis_style = dict(showline=True, linewidth=2, linecolor='black', mirror=True, ticks='outside',
                          showgrid=True, gridcolor='lightgray', griddash='dash', zeroline=False)
        fig.update_layout(width=1000, height=500, plot_bgcolor='white',
                          xaxis=dict(title='x (km)', range=[-10, 50], constrain='domain', **axis_style),
                          yaxis=dict(title='y (km)', range=[-100, 100], **axis_style))
        fig.show()
