"""Run demo scripts headless and report which pass.

usage: python tests/run_demos.py [--suite fast|all|crown] [--jobs N] [--timeout S] [script ...]
  fast   the demos CI runs on every push (a few minutes)
  all    every demo and tutorial script, including the slow benchmarks (about 20 minutes on 4 cores)
  crown  the sensor-program rows that need auto_LiRPA
Exits with status 1 if any script fails. Figures are not shown (tests/headless/sitecustomize.py).
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADLESS = os.path.join(REPO, "tests", "headless")

FAST = [
    "demo/ball/ball_bounces.py",
    "demo/dryvr_demo/1d-motion.py",
    "demo/dryvr_demo/cardiac_cell_demo.py",
    "demo/dryvr_demo/laubloomis_demo.py",
    "demo/dryvr_demo/quadrotor_demo.py",
    "demo/dryvr_demo/rendezvous_demo.py",
    "demo/dryvr_demo/thermo_demo2.py",
    "demo/dryvr_demo/vanderpol_demo.py",
    "demo/dryvr_demo/vanderpol_demo2.py",
    "demo/fp_demos/brusselator.py",
    "demo/fp_demos/buckling_col.py",
    "demo/fp_demos/jet_engine.py",
    "demo/fp_demos/lin_thermo.py",
    "demo/fp_demos/nav_sys.py",
    "demo/fp_demos/robot.py",
    "demo/fp_demos/total_motion.py",
    "demo/highway/m1_1c1n/m1_1c1n_dryvr_ver.py",
    "demo/highway/m1_1c2n/m1_1c2n.py",
    "demo/highway/m2_2c5n/m2_2c5n.py",
    "demo/highway/m1_1c2n/m1_1c2n_noise.py",
    "demo/highway/m1_1c2n/m1_1c2n_nonoise.py",
    "demo/highway/m3_1c2n/m1_1c2n.py",
    "demo/highway/m3_1c2n/m3_1c2n.py v",
    "demo/highway/m4_1c2n/m4_1c2n.py",
    "demo/quadrotor/m6_2q/m6_2q.py v",
    "demo/dryvr_demo/adv_thermo_demo.py",
    "demo/quadrotor/m5_2q/m5_2q_dryvr.py",
    "demo/quadrotor/m5_3q/m5_3q_dryvr.py",
    "demo/intersection/intersection.py",
    "demo/AEB/exp2_straight.py",
    "demo/incremental/inc-expr.py",
    "demo/uncertain_dynamics/uncertain_demo.py",
    "demo/traffic_signalB/traffic_signal_scenario.py",
    "demo/robot_swarm/lsync.py",
    "tutorial/dl_sec1.py",
    "tutorial/dl_sec2.py",
    "tutorial/dl_sec3.py",
    "tutorial/dl_sec4.py",
    "tutorial/dl_sec5.py",
    "tutorial/dl_sec6.py",
    "tutorial/test_sense.py",
]
SLOW = [
    "demo/AEB/exp2_curve.py",
    "demo/dryvr_demo/gearbox_demo.py",
    "demo/dryvr_demo/gearbox_demo_sim.py",
    "demo/dryvr_demo/heat3d1_demo.py",
    "demo/dryvr_demo/lin_thermo.py",
    "demo/dryvr_demo/spacecraft_star.py",
    "demo/dryvr_demo/thermo_demo.py",
    "demo/fp_demos/cardiac_cell_demo.py",
    "demo/fp_demos/helicopter.py",
    "demo/fp_demos/power_train.py",
    "demo/highway/m1_1c1n/m1_1c1n_dryvr.py",
    "demo/highway/m4_1c2n/m4_1c2n.py v",
    "demo/incremental/inc-expr-switch-2.py",
    "demo/quadrotor/m5_2q/m5_2q_dryvr_unsafe.py",
    "demo/quadrotor/m6_2q/m6_2q_sim.py",
    "tutorial/dl_sec5_star.py",
    "tutorial/test.py",
    "tutorial/test_star.py",
]
CROWN = [
    "demo/aprod/vis_dubins_rdvz/1c1n_ver_parser.py",
    "demo/spacecraft/docking_baseline/verify_baseline.py --no-plot",
    "demo/spacecraft/reach_avoid/verify_reach_avoid.py --no-plot",
]
SUITES = {"fast": FAST, "all": FAST + SLOW, "crown": CROWN}


def run(entry: str, timeout: int) -> dict:
    script, *args = entry.split()
    path = os.path.join(REPO, script)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore",
               PYTHONPATH=os.pathsep.join([HEADLESS, REPO, os.path.dirname(path)]
                                          + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    result = {}
    # Run from the script's folder; older demos name their controllers relative to the repository root.
    for cwd in (os.path.dirname(path), REPO):
        start = time.time()
        try:
            p = subprocess.run([sys.executable, path] + args, cwd=cwd, env=env, capture_output=True, text=True,
                               timeout=timeout)
            lines = [l for l in p.stderr.strip().splitlines() if l.strip()]
            result = dict(ok=p.returncode == 0, secs=time.time() - start, stdout=p.stdout,
                          err=lines[-1][:300] if (p.returncode and lines) else "")
        except subprocess.TimeoutExpired:
            result = dict(ok=False, secs=timeout, stdout="", err=f"timed out after {timeout} s")
        if result["ok"] or "No such file" not in result["err"]:
            break
    print(f"{'PASS' if result['ok'] else 'FAIL'} {result['secs']:7.1f}s  {entry}  {result['err']}", flush=True)
    return dict(entry=entry, **result)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=SUITES, default="fast")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("scripts", nargs="*", help="run these instead of a suite")
    args = ap.parse_args()
    entries = args.scripts or SUITES[args.suite]
    with ThreadPoolExecutor(args.jobs) as ex:
        results = list(ex.map(lambda e: run(e, args.timeout), entries))
    failed = [r for r in results if not r["ok"]]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    for r in results:
        for line in r["stdout"].splitlines():
            if "F/I" in line:
                print(f"  {r['entry']}: {line.strip()}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
