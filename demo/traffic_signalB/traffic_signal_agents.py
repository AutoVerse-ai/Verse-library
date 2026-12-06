"""Agents for the traffic-signal scenario: a vehicle driving along the x axis toward a traffic light."""
from typing import List

import numpy as np
from scipy.integrate import odeint

from verse import BaseAgent, Scenario
from verse.analysis.analysis_tree import AnalysisTree, TraceType
from verse.sensor.base_sensor import BaseSensor

BRAKE_ACC = 1.0  # deceleration in Brake mode (m/s^2)
ACCEL_ACC = 1.0  # acceleration in Accel mode (m/s^2)


def _time_grid(time_bound, time_step):
    num_points = int(np.ceil(float(time_bound) / time_step))
    return np.round(np.arange(num_points + 1) * time_step, 10)


class VehicleAgent(BaseAgent):
    """State (x, y, theta, v); modes Normal (constant speed), Brake, Accel."""

    def __init__(self, id, code=None, file_name=None):
        super().__init__(id, code, file_name)

    @staticmethod
    def dynamics(state, t, acc):
        x, y, theta, v = state
        return [v * np.cos(theta), v * np.sin(theta), 0.0, acc]

    def TC_simulate(self, mode: List[str], init, time_bound, time_step, lane_map=None) -> TraceType:
        acc = {"Normal": 0.0, "Brake": -BRAKE_ACC, "Accel": ACCEL_ACC}[mode[0]]
        t = _time_grid(time_bound, time_step)
        trace = np.zeros((len(t), 1 + len(init)))
        trace[:, 0] = t
        trace[0, 1:] = init
        state = np.array(init, dtype=float)
        for i in range(1, len(t)):
            state = odeint(self.dynamics, state, [0.0, time_step], args=(acc,))[-1]
            state[3] = max(state[3], 0.0)  # braking stops the vehicle; it never reverses
            trace[i, 1:] = state
        return trace


class TrafficSignalAgent(BaseAgent):
    """State (x, y, theta, v, timer) with a fixed position; the timer drives the GREEN/YELLOW/RED cycle."""

    def __init__(self, id, code=None, file_name=None):
        super().__init__(id, code, file_name)

    def TC_simulate(self, mode: List[str], init, time_bound, time_step, lane_map=None) -> TraceType:
        t = _time_grid(time_bound, time_step)
        trace = np.tile(np.array([0.0] + list(init), dtype=float), (len(t), 1))
        trace[:, 0] = t
        trace[:, 5] = init[4] + t
        return trace


class TrafficSensor(BaseSensor):
    """Omniscient sensor: the vehicle's decision logic sees the light's position, timer and mode."""


def sample_init(scenario: Scenario, num_sample=50, time_horizon=80, time_step=0.1, seed=0) -> List[AnalysisTree]:
    """Simulate the scenario from num_sample initial states drawn uniformly from the initial sets."""
    return [scenario.simulate(time_horizon, time_step, seed=seed + i) for i in range(num_sample)]


def eval_velocity(tree_list: List[AnalysisTree], agent_id="car"):
    """Average speed of the vehicle over all runs, the fraction of runs that hit the safety assertion,
    and the initial states of those unsafe runs."""
    speeds, unsafe_init = [], []
    for tree in tree_list:
        nodes = tree.nodes
        rows = np.concatenate([np.array(n.trace[agent_id]) for n in nodes if agent_id in n.trace])
        speeds.append(np.mean(rows[:, 4]))
        if any(n.assert_hits for n in nodes):
            unsafe_init.append(tree.root.init[agent_id])
    avg_vel = float(np.mean(speeds)) if speeds else 0.0
    unsafe_frac = len(unsafe_init) / len(tree_list) if tree_list else 0.0
    print(f"average speed {avg_vel:.2f} m/s, unsafe runs {len(unsafe_init)} of {len(tree_list)}")
    return avg_vel, unsafe_frac, unsafe_init
