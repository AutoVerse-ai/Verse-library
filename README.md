# Verse

Verse is a library for modeling, simulating and verifying scenarios in which several decision-making agents
interact: cars on a highway, drones on flight corridors, spacecraft approaching a station. Each agent has continuous
dynamics, written as an ordinary Python simulation function, and decision logic, written in a subset of Python with
`if` statements over the agent's own state and what it perceives of the others. Verse turns these pieces into a hybrid
system and computes the reachable set from every branch of their
decisions. Safety requirements written as `assert` statements in the decision logic are checked on that set.

<p align="center">
  <img src="docs/source/figs/gallery/highway_animation.gif" width="95%"/><br/>
  <em>A controlled car approaches a slower car and may change lanes on either side. Solid blocks: where each car can
  be at the time shown (its reachable positions enlarged by the car's footprint); faint trail: earlier reachable sets.</em>
</p>

<table>
  <tr>
    <td width="50%"><img src="docs/source/figs/gallery/spacecraft_reach_avoid.gif"/></td>
    <td width="50%"><img src="docs/source/figs/gallery/spacecraft_switch_track.gif"/></td>
  </tr>
  <tr>
    <td>Spacecraft reach-avoid over 50 minutes, in the chief's orbital frame. The deputy's reachable set (solid) steers
    around a second spacecraft (gray square); the light trail is where the deputy could be at earlier times.</td>
    <td>Two deputies switching tracks. Each estimates its position from angles-only, ground-station and proximity
    sensors; Verse bounds what those sensors report over the whole reachable set.</td>
  </tr>
  <tr>
    <td><img src="docs/source/figs/gallery/drone_figure8.gif"/></td>
    <td><img src="docs/source/figs/gallery/curved_highway.gif"/></td>
  </tr>
  <tr>
    <td>Two quadrotors on stacked figure-8 tracks. The first may climb or descend to pass the second; both branches
    are verified.</td>
    <td>A curved three-lane road imported from OpenDRIVE. The controlled car (blue) may overtake on either side of
    the car ahead, so its reachable set splits into branches.</td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/source/figs/gallery/highway.gif" width="95%"/></td>
  </tr>
  <tr>
    <td colspan="2">Two controlled cars (blue, orange) among five NPC cars (gray) on a five-lane highway. Each lane change
    splits a controlled car's reachable set into branches, and Verse verifies every branch.</td>
  </tr>
</table>

Verse is developed by the [Reliable Autonomy Group](https://mitras.ece.illinois.edu/group.html) at the University of
Illinois Urbana-Champaign.

## What Verse does

* **Scenarios from parts.** A scenario combines agents, a map (lanes and tracks, written in Python or imported from
  [OpenDRIVE](https://www.asam.net/standards/detail/opendrive/) files), and a sensor that decides what each agent
  perceives. The same agent can be reused across maps and scenarios.
* **Simulation and verification.** `scenario.simulate(T, dt)` returns one execution; `scenario.verify(T, dt)` returns
  a tree of reachable sets, one branch per possible sequence of decisions.
* **Reachability engines.** DryVR (sampled simulations with bloating; the default), mixed-monotone decomposition for
  systems with uncertain inputs, NeuReach, and star sets. The engine is a configuration option.
* **Sensor programs.** A sensor can compute what the agent perceives with a Python function: range, bearing, field of
  view, noisy position fixes. During verification Verse computes sound bounds on that function's output over every
  reachable state, so decisions that depend on noisy or partial observations are verified exactly as written.
* **Scale.** Verification can run in parallel with [Ray](https://www.ray.io/) and reuse earlier results incrementally
  when a scenario changes.

## Installation

Verse needs Python 3.10 or newer and runs on Linux and macOS.

```sh
pip install verse-lib
```

or, from a clone of this repository (to run the demos and the tutorial),

```sh
pip install -e .
```

### Sensor programs and CROWN

Bounds on nonlinear sensor functions are computed with [auto_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA)
(CROWN). It is optional; without it, the rest of Verse works and a CROWN bound raises an error that says how to install
it. auto_LiRPA 0.8 is not yet on PyPI, so install it from GitHub:

```sh
pip install "verse-lib[crown]"
pip install "auto_LiRPA @ git+https://github.com/Verified-Intelligence/auto_LiRPA.git@e393035"
```

auto_LiRPA 0.8 declares Python 3.11 only, but its CROWN bounds are identical on Python 3.10–3.13; on those versions
add `--ignore-requires-python` to the second command.

## A first scenario

```sh
python demo/ball/ball_bounces.py          # simulation
python demo/highway/m1_1c1n/m1_1c1n_dryvr_ver.py   # verification of a lane change
```

A scenario is a few lines of Python. From `demo/highway/m1_1c1n/m1_1c1n_dryvr_ver.py`: car `car1` follows the
decision logic in `example_controller4.py`, and an NPC car keeps its lane ahead of it.

```python
from verse import Scenario, ScenarioConfig
from verse.agents.example_agent import CarAgent, NPCAgent
from verse.map.example_map.map_tacas import M1
from verse.plotter.plotter2D import reachtube_tree

scenario = Scenario(ScenarioConfig(init_seg_length=1, parallel=False))
scenario.add_agent(CarAgent("car1", file_name="example_controller4.py",
                            initial_state=[[0, -0.5, 0, 1.0], [0.01, 0.5, 0, 1.0]],   # box of x, y, heading, speed
                            initial_mode=(AgentMode.Normal, TrackMode.T1)))
scenario.add_agent(NPCAgent("car2", initial_state=[[15, -0.3, 0, 0.5], [15, 0.3, 0, 0.5]],
                            initial_mode=(AgentMode.Normal, TrackMode.T1)))
scenario.set_map(M1())                    # three straight lanes
tree = scenario.verify(40, 0.05)          # reachable sets for 40 s, every branch of car1's decisions
reachtube_tree(tree, M1(), None, 1, 2).show()
```

The decision logic is Python over the agent's own state, the states of the others and the map. When a car is close
ahead, `car1` may switch to either neighboring lane, and it returns to `Normal` once it is in the new lane:

```python
def decisionLogic(ego: State, others: List[State], track_map):
    output = copy.deepcopy(ego)
    if ego.agent_mode == AgentMode.Normal:
        if vehicle_front(ego, others, track_map):
            if track_map.h_exist(ego.track_mode, ego.agent_mode, AgentMode.SwitchLeft):
                output.agent_mode = AgentMode.SwitchLeft
                output.track_mode = track_map.h(ego.track_mode, ego.agent_mode, AgentMode.SwitchLeft)
        if vehicle_front(ego, others, track_map):
            if track_map.h_exist(ego.track_mode, ego.agent_mode, AgentMode.SwitchRight):
                output.agent_mode = AgentMode.SwitchRight
                output.track_mode = track_map.h(ego.track_mode, ego.agent_mode, AgentMode.SwitchRight)
    lat_dist = track_map.get_lateral_distance(ego.track_mode, [ego.x, ego.y])
    if ego.agent_mode == AgentMode.SwitchLeft and lat_dist >= 2.5:
        output.agent_mode = AgentMode.Normal
        output.track_mode = track_map.h(ego.track_mode, ego.agent_mode, AgentMode.Normal)
    if ego.agent_mode == AgentMode.SwitchRight and lat_dist <= -2.5:
        output.agent_mode = AgentMode.Normal
        output.track_mode = track_map.h(ego.track_mode, ego.agent_mode, AgentMode.Normal)
    return output
```

Both `if` branches can fire from the same state, so verification follows both lane changes.

The [tutorial notebook](tutorial/tutorial.ipynb) builds such scenarios step by step, and the
[documentation](https://autoverse-ai.github.io/Verse-library/) describes agents, maps, sensors and plotting.

## Sensors and sensor programs

What an agent's decision logic sees is produced by the scenario's sensor. The default `BaseSensor` is omniscient: every
agent sees the exact state of every other. A custom sensor implements `sense(agent, state_dict, lane_map, simulate)` and
returns the variables the decision logic reads (`ego.x`, `others.dist`, ...). In simulation they are numbers; in
verification they are intervals that must contain every value the sensor can report.

Computing those intervals by hand is where sensor models usually go wrong. With sensor programs, the sensor is an
ordinary function and Verse computes the intervals. A field-of-view sensor for a ground robot, from
`demo/aprod/vis_dubins_rdvz/car_sensor_parser.py`:

```python
def vis_sensor_piecewise(psi, phi):          # which sector of the field of view the target is in
    if psi >= 0 and psi <= phi:
        return -1
    elif psi < 0 and psi >= -phi:
        return 1
    elif psi > phi:
        return -2
    else:
        return 2

def vis_sensor(x, y, x_other, y_other, phi, theta):
    rel_x = x_other - x
    rel_y = y_other - y
    eta = atan2(rel_y, rel_x)                 # bearing to the target
    psi = minus_angular(eta, theta)           # relative to the robot's heading
    obs = vis_sensor_piecewise(psi, phi)
    return obs
```

In the sensor's verification branch, one call bounds the observation over the reachable box:

```python
from verse.analysis.parsed_wrap import parse_function

bounds, _ = parse_function(vis_sensor, {"x": [(x_lo, x_hi)], "y": [(y_lo, y_hi)], ...}, [vis_sensor_piecewise])
cont["ego.cur_sense"] = list(bounds["obs"][0])
```

`parse_function` walks the function statement by statement. Arithmetic and trigonometry are bounded with CROWN, angles
with interval arithmetic that handles wrap-around, map queries with the map's own geometry, and piecewise functions with
Z3. Splitting the input box (`parse_function_array(..., num_splits=3)`) tightens the bounds. Results are cached on disk,
keyed by the function's source code and its inputs.

The spacecraft scenarios in [`demo/spacecraft/`](demo/spacecraft/) use sensor programs for angles-only navigation,
ground-station fixes and proximity sensing; their README lists the runtimes and the paper results each reproduces.

## Examples

| Folder | What it shows |
|---|---|
| [`demo/spacecraft/`](demo/spacecraft/) | autonomous rendezvous, docking, reach-avoid and track switching with sensor programs |
| [`demo/highway/`](demo/highway/), [`demo/intersection/`](demo/intersection/), [`demo/AEB/`](demo/AEB/) | cars changing lanes, crossing an intersection, emergency braking |
| [`demo/quadrotor/`](demo/quadrotor/) | quadrotors on 3-D tracks with neural-network controllers |
| [`demo/aprod/`](demo/aprod/) | ground robots and cars with field-of-view and multi-agent sensors |
| [`demo/dryvr_demo/`](demo/dryvr_demo/) | ARCH-COMP benchmarks: Van der Pol, Laub–Loomis, gearbox, 3-D heat, spacecraft rendezvous (also with star sets) |
| [`demo/fp_demos/`](demo/fp_demos/) | verification that stops at a fixed point (reachable set no longer grows) |
| [`demo/uncertain_dynamics/`](demo/uncertain_dynamics/) | mixed-monotone reachability with uncertain inputs |
| [`demo/incremental/`](demo/incremental/) | incremental verification after a change to the decision logic |
| [`demo/traffic_signalB/`](demo/traffic_signalB/), [`demo/robot_swarm/`](demo/robot_swarm/), [`demo/ball/`](demo/ball/) | a car at a traffic light, a robot swarm, bouncing balls |

The figures above are regenerated by `python docs/gallery/make_gallery.py`.

## Library structure

* `verse/scenario`: scenarios and their configuration
* `verse/agents`: the agent base class and example agents
* `verse/map`: lanes, maps and the OpenDRIVE importer
* `verse/parser`, `verse/automaton`: decision logic to guards and resets
* `verse/analysis`: simulator, verifier and reachability engines; `analysis/parsed_wrap` is the sensor-program parser
* `verse/stars`: star sets
* `verse/plotter`: 2-D and 3-D plots of simulations and reachable sets

NeuReach is a git submodule: `git submodule update --init` fetches it.

## Development

```sh
pip install -e ".[dev]"
pre-commit install
python tests/test_verse.py
```

## Team

Core developers: Yangge Li, Alex Yuan, Haoqing Zhu, Katherine Braught, Sayan Mitra.
Contributors: Nitish Bhupathi Raju, Keyi Shen, Louis Sungwoo Cho, Daniel Zhuang.

## Publications

**[Verse: Semantics and Verification of Hybrid Multi-Agent Scenarios](https://arxiv.org/abs/2610.35680).**
Yangge Li, Katherine Braught, Alex Yuan, Sayan Mitra. arXiv:2610.35680, 2026.

**[Formal reasoning for perceptual multi-agent systems: verification, contracts, and synthesis](https://mitras.ece.illinois.edu/research/2026/PhD_YanggeLi.pdf).**
Yangge Li. PhD dissertation, Department of Electrical and Computer Engineering, University of Illinois Urbana-Champaign,
2026.

**[Tools for formal verification of observation-driven autonomous systems](https://mitras.ece.illinois.edu/research/2026/MS_YUAN2026.pdf).**
Alex Yuan. MS thesis, Department of Electrical and Computer Engineering, University of Illinois Urbana-Champaign, 2026.

**[Verse: A Python library for reasoning about multi-agent hybrid system scenarios](https://link.springer.com/chapter/10.1007/978-3-031-37706-8_18).**
Yangge Li, Haoqing Zhu, Katherine Braught, Keyi Shen, Sayan Mitra.
Computer Aided Verification (CAV), LNCS 13964, pages 351–364, 2023.

**[Parallel and incremental verification of hybrid automata with Ray and Verse](https://link.springer.com/chapter/10.1007/978-3-031-45329-8_5).**
Haoqing Zhu, Yangge Li, Keyi Shen, Sayan Mitra.
Automated Technology for Verification and Analysis (ATVA), 2023.

**[Verification of L1 adaptive control using Verse Library: a case study of quadrotors](https://arxiv.org/abs/2303.13819).**
Lin Song, Yangge Li, Sheng Cheng, Pan Zhao, Sayan Mitra, Naira Hovakimyan.
Work in Progress Session, International Conference on Cyber-Physical Systems (WiP-ICCPS), 2023.

**[Parallelization and incremental algorithms in the Verse hybrid system verification library](https://www.ideals.illinois.edu/items/127392).**
Haoqing Zhu. Master's thesis, University of Illinois Urbana-Champaign, 2023.

## Sponsors

[NASA ULI Aviate](https://aviate.illinois.edu/event/nasa-uli-annual-review/)

## License

University of Illinois/NCSA Open Source License; see [Licence.txt](Licence.txt).
