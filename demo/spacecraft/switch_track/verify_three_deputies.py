import os
import sys

# Make this scenario's modules and demo/spacecraft/common importable, also in Ray worker processes.
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(os.path.dirname(_HERE), "common")
sys.path[:0] = [_HERE, _COMMON]
os.environ["PYTHONPATH"] = os.pathsep.join([_HERE, _COMMON] + [p for p in [os.environ.get("PYTHONPATH")] if p])

# from orbital_all_agent import OrbitalAgent
from switch_agent_3dep import OrbitalAgent, SimpleTrackingOrbitalAgent
from verse import Scenario, ScenarioConfig
from verse.analysis.verifier import ReachabilityMethod
from verse.plotter.plotter2D import *
from verse.plotter.plotter3D_new import *
from switch_sensor_3dep import OrbitalSensor
from verse.utils.star_diams import time_step_diameter_rect, sim_traces_to_dict_composed, sim_traces_to_diameters

import plotly.graph_objects as go
from enum import Enum, auto
import pickle
import time
import os 

n = 0.00438138 # constant equal to (\mu/r_e^3)^{-3}
filename = os.path.join(_HERE, "refs3.pkl")
filename_ahead = os.path.join(_HERE, "refs3_ahead.pkl")
filename_ra = os.path.join(_HERE, "refs3_ra.pkl")
filename_ahead_ra = os.path.join(_HERE, "refs3_ahead_ra.pkl")
filename_obs = os.path.join(_HERE, "refs3_obs.pkl")
filename_obs_inner = os.path.join(_HERE, "refs3_obs_ra.pkl")
filename_aheader = os.path.join(_HERE, "refs3_aheader.pkl")
filename_aheader_inner = os.path.join(_HERE, "refs3_aheader_ra.pkl")

filenames = [filename, filename_ra, filename_ahead, filename_ahead_ra, filename_aheader, filename_aheader_inner]

class GOMode(Enum):
    Passive = auto()
    Active = auto()

class POMode(Enum):
    Passive = auto()
    Active = auto() # in this instance, there is no obstacle so only activity should be from being close to chief

class POTwoMode(Enum):
    Passive = auto()
    Active = auto

class PriorityMode(Enum):
    First = auto()
    Second = auto()
    Third = auto()

class MoveMode(Enum):
    NMT = auto()
    Inner = auto()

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
    from scenario_cli import parser, remove_files, report_ratios

    args = parser("Verify three deputies switching tracks (paper row apo-track-3).", init_error=2.5).parse_args()
    remove_files(filenames)

    input_code_name = os.path.join(_HERE, "switch_controller_3dep.py")
    scenario = Scenario(ScenarioConfig(init_seg_length=1, parallel=False))
    # scenario.config.reachability_method = ReachabilityMethod.DRYVR_DISC
    dep = OrbitalAgent("deputy", file_name=input_code_name)
    dep2 = OrbitalAgent('deputy_ahead', file_name=input_code_name)
    deper = OrbitalAgent('deputy_aheader', file_name=input_code_name)
    scenario.add_agent(dep)
    scenario.add_agent(dep2)
    scenario.add_agent(deper)
    orbital_sensor = OrbitalSensor()
    scenario.set_sensor(orbital_sensor)
    # modify mode list input
    T = 5500 # 3000 for about half a cycle and around 5500 for a full cycle
    ry = 75
    r_inner = ry - 20 
    x0_nmt = np.array([0, ry, 0, n/2*ry, 0, 0])
    x0_nmt_aheader = np.array([37.51233, -0.111  ,  0.     , -0.00007, -0.09003,  0.     ])

    init_error = args.init_error
    base = [0, ry+10, 0, n/2*ry*.9, 0, 0]
    x0_l = np.array(base + [base[i]-init_error for i in range(6)] + [-init_error for _ in range(3)] + [0 for _ in range(8)])
    x0_u = np.array(base + [base[i]+init_error for i in range(6)] + [init_error for _ in range(3)] + [0 for _ in range(8)])
    
    base_ahead = [ 8.91431-5, 72.85074+5,  0.     ,  0.04371, -0.02139,  0.     ]
    x0_l_ahead = np.array(base_ahead + [base_ahead[i]-init_error for i in range(3)] +[0 for _ in range(3)]+ [-init_error for _ in range(3)] + [0 for _ in range(3)] + [1, 0, 0, 0, 1]) # desynchronizing the timers
    x0_u_ahead = np.array(base_ahead + [base_ahead[i]+init_error for i in range(3)] +[0 for _ in range(3)] + [init_error for _ in range(3)] +  [0 for _ in range(3)] + [1, 0, 0, 0, 1])
#   ahead should start by tracking: array([ 4.48926, 74.46068,  0.     ,  0.04468, -0.01077,  0.     ])

    x0_l_aheader = np.array(x0_nmt_aheader.tolist() + [x0_nmt_aheader[i]-init_error for i in range(3)] +[0 for _ in range(3)]+ [-init_error for _ in range(3)] + [0 for _ in range(3)] + [2, 0, 0, 0, 2]) # desynchronizing the timers
    x0_u_aheader = np.array(x0_nmt_aheader.tolist() + [x0_nmt_aheader[i]+init_error for i in range(3)] +[0 for _ in range(3)] + [init_error for _ in range(3)] +  [0 for _ in range(3)] + [2, 0, 0, 0, 2])


    scenario.set_init(
        [
            [x0_l.tolist(), 
             x0_u.tolist()],
            [x0_l_ahead.tolist(), x0_u_ahead.tolist()],
            [x0_l_aheader.tolist(), x0_u_aheader.tolist()],
        ],
        [
            # assign each agent an addition mode and state to denote whether an update occurred and priority resp.
            # actually just slightly stagger the timers 
            (GOMode.Passive, POMode.Passive, POTwoMode.Passive, PriorityMode.First, MoveMode.NMT),
            (GOMode.Passive, POMode.Passive, POTwoMode.Passive, PriorityMode.Second, MoveMode.NMT),
            # (MoveMode.Inner,),
            (GOMode.Passive, POMode.Passive, POTwoMode.Passive, PriorityMode.Third, MoveMode.NMT),
        ],
    )

    print(f"initial estimation error = {init_error} km")
    start = time.perf_counter()
    trace = scenario.verify(T, 1)
    print(f'Verification time: {time.perf_counter()-start:.3f}')
    # Ratios are relative to the initial width at the paper's initial error of 2.5 km (105).
    report_ratios("", time_step_diameter_rect(trace, T, 1), 105)

    if args.sims > 0:
        sim_traces = []
        start = time.perf_counter()
        for i in range(args.sims):
            remove_files(filenames)
            sim_traces.append(scenario.simulate(T, 1, seed=i))
        print(f'Runtime for {args.sims} sims, T={T}, ts=1: {time.perf_counter()-start:.2f}')
        report_ratios("Sim results: ", sim_traces_to_diameters(sim_traces), 105)
    remove_files(filenames)

    if not args.no_plot:
        fig = go.Figure()
        fig = reachtube_tree(trace, None, fig, 1, 2, [1, 2], plot_color=colors)
        fig.data[0].name = 'True State'
        fig.data[0].showlegend = True
        fig.update_layout(xaxis_title='x (km)', yaxis_title='y (km)')
        fig.show()
