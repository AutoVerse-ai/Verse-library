"""Verse agent for one racing drone: dynamics, perception contract and gate-funnel planner in one closed loop.

The state vector is the field list of ``racing_logic.State``. Besides the physical state it carries the perception
outputs that the decision logic reads (``detected``, ``d_est``, ``off_lat``, ...), recomputed at every control step,
and the true gate-relative position used to score a crossing. In reachability analysis those outputs are bounded
together with the physical state.
"""
import numpy as np

from verse.agents import BaseAgent
from verse.parser.parser import ControllerIR

from perception import PerceptionParams, perceive
from planner import funnel_command, predict_crossing
from quad import MODELS, QuadParams
from tracks import Track

FIELDS = ["x", "y", "z", "vx", "vy", "vz", "i0", "i1", "i2", "i3", "i4", "i5", "i6",
          "gate", "k", "u_lat", "u_vert", "ex", "ey", "ez", "best_sigma", "armed",
          "detected", "d_est", "off_lat", "off_vert", "sig", "skip_margin", "d_true", "lat_true", "vert_true",
          "passes", "misses", "collisions"]
IX = {f: i for i, f in enumerate(FIELDS)}


def initial_state(track: Track, k: float, u=(0.0, 0.0), e_own=(0.0, 0.0, 0.0), model: str = "full",
                  speed0: float = 0.0) -> list:
    m = MODELS[model]()
    s = np.zeros(len(FIELDS))
    s[0:3] = track.start
    s[3:6] = speed0 * np.array([np.cos(track.start_yaw), np.sin(track.start_yaw), 0.0])
    s[6:13] = m.initial(track.start_yaw)
    s[IX["k"]] = k
    s[IX["u_lat"]], s[IX["u_vert"]] = u
    s[IX["ex"]:IX["ez"] + 1] = e_own
    s[IX["best_sigma"]] = 9.0
    return s.tolist()


class RacingDrone(BaseAgent):
    def __init__(self, id, track: Track, file_name: str, model: str = "full", speed: float = 5.0,
                 perception: PerceptionParams = PerceptionParams(), quad: QuadParams = QuadParams(),
                 u_table=None, dt: float = 0.02, stop_at_event: bool = True):
        super().__init__(id, code=None, file_name=file_name)
        self.track = track
        self.gates = track.sequence()
        self.model = MODELS[model](quad)
        self.quad = quad
        self.speed = speed
        self.perc = perception
        self.u_table = np.ones((len(self.gates), 2)) if u_table is None else np.asarray(u_table, float)
        self.dt = dt
        # Simulation: stop at the first enabled transition (Verse takes it there). Reachability needs full traces.
        self.stop_at_event = stop_at_event

    # ---- one control step: perception outputs for state s in mode `mode` ----
    def _sense(self, s, mode):
        g = int(round(s[IX["gate"]]))
        if g >= len(self.gates) or self._crashed:
            s[IX["detected"]] = 0.0
            s[IX["d_est"]] = s[IX["d_true"]] = s[IX["skip_margin"]] = 99.0
            return None
        gate = self.gates[g]
        p, v = s[0:3], s[3:6]
        u = np.array([s[IX["u_lat"]], s[IX["u_vert"]]]) * self.u_table[g]
        pc = perceive(gate, p, self.model.camera_axis(s[6:13]), u, s[IX["ex"]:IX["ez"] + 1], s[IX["best_sigma"]],
                      self.perc)
        a_true, lat_true, vert_true = gate.local(p)
        if a_true < -0.3:
            s[IX["armed"]] = 1.0
        rel = pc.pos_est - pc.center_est
        d_est = -(rel @ gate.normal)
        sig = float(np.hypot(pc.sigma, self.perc.sigma_own))
        ksig = s[IX["k"]] * sig
        off, skip_margin = (9.0, 9.0), 99.0
        if mode == "Approach":
            acc = self._acceleration(s)
            if pc.detected:  # predicted crossing if the drone commits now
                pred = predict_crossing(gate, pc.center_est, pc.pos_est, v, acc, self.speed, self.quad.radius)
                off = pred if pred is not None else off
            # predicted clearance past the frame if the drone skips now, beyond k standard deviations
            pred = predict_crossing(gate, pc.center_est, pc.pos_est, v, acc, self.speed, self.quad.radius,
                                    skip=True, extra=ksig)
            if pred is not None:
                skip_margin = abs(pred[0]) - gate.outer_half - self.quad.radius - ksig
        s[IX["best_sigma"]] = pc.sigma
        s[IX["detected"]] = float(pc.detected)
        s[IX["d_est"]] = d_est
        s[IX["off_lat"]], s[IX["off_vert"]] = off
        s[IX["sig"]] = sig
        s[IX["skip_margin"]] = skip_margin
        s[IX["d_true"]], s[IX["lat_true"]], s[IX["vert_true"]] = -a_true, lat_true, vert_true
        return gate, pc

    def _acceleration(self, s) -> np.ndarray:
        """Current acceleration: the reduced model stores it; for the full model, thrust direction times the hover
        thrust is close enough for the prediction."""
        if self.model.name == "reduced":
            return s[6:9].copy()
        from quad import quat_to_rot, G, E3
        return quat_to_rot(s[6:10])[:, 2] * G - G * E3

    def _event(self, s, mode) -> bool:
        """True when racing_logic enables a transition in state s (kept in step with racing_logic.py)."""
        if self._crashed:
            return False
        if s[IX["armed"]] > 0.5 and s[IX["d_true"]] < 0:
            return True
        if mode == "Approach":
            k, sig, H = s[IX["k"]], s[IX["sig"]], 0.762 - 0.18
            fits = abs(s[IX["off_lat"]]) + k * sig < H and abs(s[IX["off_vert"]]) + k * sig < H
            return (s[IX["detected"]] > 0.5 and fits) or s[IX["skip_margin"]] < 0.3
        return False

    def TC_simulate(self, mode, init, time_bound, time_step, lane_map=None):
        self._crashed = isinstance(mode, (tuple, list)) and len(mode) > 1 and mode[1] == "Collided"
        mode = mode[0] if isinstance(mode, (tuple, list)) else mode
        n = int(round(time_bound / time_step))
        trace = np.zeros((n + 1, len(FIELDS) + 1))
        s = np.array(init, float)
        sub = max(1, int(round(time_step / self.dt)))
        for i in range(n + 1):
            sensed = self._sense(s, mode)
            trace[i, 0] = i * time_step
            trace[i, 1:] = s
            if i == n:
                break
            if self.stop_at_event and i > 0 and self._event(s, mode):  # Verse takes the transition here; the rest of the trace is unused
                trace[i + 1:, 0] = np.arange(i + 1, n + 1) * time_step
                trace[i + 1:, 1:] = s
                break
            if sensed is None:  # finished or crashed: stay put
                s[3:6] = 0.0
                continue
            gate, pc = sensed
            cmd = funnel_command(gate, pc.center_est, pc.pos_est, s[3:6], self.speed, skip=(mode == "Skip"),
                                 armed=s[IX["armed"]] > 0.5, radius=self.quad.radius,
                                 extra=s[IX["k"]] * s[IX["sig"]])
            cmd.position = s[0:3].copy()  # pure pursuit: no position error in the true frame
            h = time_step / sub
            x7, p, v = s[6:13], s[0:3], s[3:6]
            for _ in range(sub):
                x7, p, v = self.model.step(x7, p, v, cmd, h)
            s[6:13], s[0:3], s[3:6] = x7, p, v
        return trace
