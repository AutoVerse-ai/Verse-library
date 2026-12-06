# Spacecraft rendezvous and proximity operations

Verification scenarios from the paper on sensor programs in Verse (TACAS 2027 submission 5461). A deputy spacecraft
approaches a chief in a circular orbit (Clohessy–Wiltshire dynamics). It estimates its own position from an angles-only
sensor, a ground-station fix every few minutes, and a proximity sensor near the chief. The sensors are written as sensor
programs: Verse bounds what they report over every reachable state, with CROWN for the nonlinear functions and Z3 for the
piecewise ones.

| Folder | Script | Scenario | Paper row | Runtime (Apple M2) |
|---|---|---|---|---|
| `docking/` | `verify_docking.py` | approach and dock with the chief | apo-dock | ~13 min |
| `reach_avoid/` | `verify_reach_avoid.py` | reach the chief while avoiding a second spacecraft | apo-avoid | ~1.5 min |
| `switch_track/` | `verify_two_deputies.py` | two deputies switch between tracks | apo-track-2 | ~2 min |
| `switch_track/` | `verify_three_deputies.py` | three deputies switch between tracks | apo-track-3 | ~6 min |
| `docking_baseline/` | `verify_baseline.py` | simplified docking with time-based guards (the Verse side of the CORA/JuliaReach comparison) | tools-baseline | ~15 s |

`common/` holds helpers shared by the scenarios. The two ground-robot rendezvous rows of the paper (rdv-2 and rdv-3) are
`demo/aprod/vis_dubins_rdvz/1c1n_ver_parser.py` and `1c1n_ver_parser_3.py`.

## Running

The sensor programs need auto_LiRPA (see the Verse README, "Sensor programs and CROWN"). Then, from any directory:

```
python demo/spacecraft/reach_avoid/verify_reach_avoid.py
```

Each script prints the runtime and the A/I and F/I ratios of Table 2 (average and final reachable-set width over the
initial width) and shows the reachable set. Options:

| Option | Scripts | Meaning |
|---|---|---|
| `--eps KM` | docking, reach-avoid | radius of the ground-station position noise (default 0.5 km) |
| `--update-period S` | docking, reach-avoid | seconds between ground-station fixes (default 900) |
| `--init-error KM` | switch-track | initial estimation error of every deputy (default 2.5 km) |
| `--sims N` | all | also run N simulations and report their ratios |
| `--no-plot` | all | skip the figure |

For example, `verify_docking.py --eps 1.0` and `verify_docking.py --update-period 1200` are two of the sensitivity
configurations of Section 5.3, and `verify_two_deputies.py --init-error 1.0` is row apo-track-2-e1.

The MPC controllers solve linear programs with HiGHS (the `highspy` package, a Verse dependency). The agents cache their
reference trajectories in `refs*.pkl` files next to the scripts; each script deletes them at the start and at the end.

## Reproducing the paper exactly

The archived artifact pins the exact code and environment of the paper and checks every row against the published
values: <https://github.com/IllinoisReliableAutonomyGroup/spacecraft-autonomous-rendezvous-proximity-operations>
(DOI 10.5281/zenodo.23463336). These scripts are the same scenarios on the current Verse.
