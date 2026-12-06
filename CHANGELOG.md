# Changelog

## 2.0.0 (2026-12-06)

Verse 2.0 adds sensor programs and the spacecraft scenarios of the sensor-program paper, moves to current Python
and numpy, and is installable from PyPI as `verse-lib`.

### Changes that may need action

* **Python 3.10 or newer.** Python 3.8 and 3.9 are no longer supported. Verse runs on numpy 2 and is tested on
  Linux and macOS with Python 3.10–3.13.
* **Package name `verse-lib`.** Install with `pip install verse-lib`; the import name is still `verse`.
  `setup.py` is replaced by `pyproject.toml`, and `requirements.txt` now installs the package itself.
* **pyvista removed.** `verse.plotter.plotter3D` keeps its functions and arguments (`plot3dMap`, `plot3dReachtube`,
  `plot_polytope_3d`, ...) but draws with Plotly: pass a `go.Figure` where a `pv.Plotter` was passed.
* **`Scenario()` creates its own configuration.** Before, every `Scenario` built without a `ScenarioConfig` shared
  one configuration object, so `scenario.config.x = ...` on one scenario changed all later ones.
* **Plot functions create a new figure when none is given.** Eighteen plotting functions defaulted to one shared
  figure, so plots made without `fig=` accumulated each other's traces.
* **`parse_function_array` always returns the bounds dictionary.** With `num_splits=1` it returned the
  `(bounds, history)` pair on a first call and the dictionary on a cached call.

### New

* **Sensor programs** (`verse.analysis.parsed_wrap`): `parse_function`, `parse_function_array` and `parsed_sensor`
  compute sound bounds on what a sensor function reports over a set of states. Arithmetic and trigonometry are
  bounded with CROWN (auto_LiRPA), angles with wrap-around-aware intervals, map queries with the map geometry, and
  piecewise functions with Z3. auto_LiRPA is optional; see the README.
* **Spacecraft demos** (`demo/spacecraft/`): docking, reach-avoid, two- and three-deputy track switching, and the
  simplified docking baseline. On Python 3.13 with upstream auto_LiRPA 0.8.0 they reproduce the A/I and F/I values of
  the paper.
* `ScenarioConfig.reachability_method` accepts a method's name (`"MIXMONO_CONT"`, `"NeuReach"`) as well as the enum.
* `tests/run_demos.py` runs demos headless; `docs/gallery/make_gallery.py` regenerates the README figures.

### Fixed

* `import verse` failed on Python 3.13 (an unused import of the removed `audioop` module).
* DryVR verification failed on numpy 2 (`np.row_stack`).
* Star-set verification with the default `pca=True` failed with `NameError` since October 2025 (scikit-learn's
  PCA import had been commented out). PCA is now computed with numpy and matches scikit-learn to 2e-15; with fewer
  samples than dimensions the basis is completed instead of failing.
* The PCA star-set path did not pass the lane map to agent simulations, so lane-following agents failed.
* Sensor-program cache: entries were keyed by the function's *name* and the input bounds, so editing a sensor
  function returned bounds for its previous body, and calls that differed only in `num_splits` or map shared an
  entry. Keys now cover the source code and every argument. The cache moved from the package folder to the user cache
  directory (`$VERSE_CACHE_DIR` overrides it).
* `parsed_sensor(sim=True)` used an undefined variable.
* The highway reachability regression test compared rounded hashes, which differ across platforms at the 1e-7
  level; it now compares with a tolerance.
* Demos repaired: linear thermostat (both), Van der Pol, thermostat and spacecraft with star sets, 3-D heat,
  gearbox (both), highway `m1_1c2n`, quadrotor `m5_3q`, uncertain dynamics, 1-D motion (its velocity guards fired
  forever in verification), and the traffic signal (its agents were never in the repository; new ones are included).
  All 58 demo and tutorial scripts pass on Ubuntu and macOS with Python 3.10 and 3.13.

### Packaging, CI and documentation

* Dependencies: added `highspy` (the spacecraft MPCs' solver; without it they fell back to LQR silently),
  `typing_extensions`, `imageio` and `pillow`; removed `pyvista` and `treelib`. Optional extras: `crown`, `export`,
  `dev`, `docs`.
* CI tests Ubuntu and macOS with Python 3.10–3.13, runs a fast demo suite, and checks the CROWN rows. Tagged
  releases are published to PyPI. Documentation deploys only from `main`.
* The Dockerfile installs from `pyproject.toml` with upstream auto_LiRPA and CPU-only torch (tested on arm64).
* New README with a description of sensor programs and a gallery of 3-D reach tubes.
