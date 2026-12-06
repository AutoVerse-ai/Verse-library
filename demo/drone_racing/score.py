"""Monte Carlo scores of commit/skip policies: pass, miss and collision rates and finish time over tracks and seeds.

usage: python score.py [--tracks oval8,random0-19,...] [--layout track_layout.json] [--k 0,1,2,3] [--speed 5,8]
                       [--seeds 30] [--model reduced] [--jobs 8] [--out scores.csv]

Each run draws the gate-estimate errors u ~ N(0, 1) (per gate and axis) and the own-pose error e ~ N(0, 1) (per axis)
from its seed, so every policy meets the same perception errors. A collision ends the run; the gates after it count
as not flown.
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def expand(spec: str):
    out = []
    for item in spec.split(","):
        head = item.rstrip("0123456789-")
        tail = item[len(head):]
        if "-" in tail:
            lo, hi = tail.split("-")
            out += [f"{head}{i}" for i in range(int(lo), int(hi) + 1)]
        else:
            out.append(item)
    return out


def one(job):
    import fly

    track_name, layout, k, speed, seed, model, alpha = job
    track = fly.make_track(track_name, layout)
    _, o = fly.run(track, k, speed, model, seed, verbose=False, alpha=alpha)
    n = len(track.sequence())
    return dict(track=track_name, k=k, speed=speed, alpha=alpha, seed=seed, model=model, gates=n, passes=o["passes"],
                misses=o["misses"], collisions=o["collisions"], not_flown=n - o["passes"] - o["misses"] - o["collisions"],
                finish=o["finish_time"] if o["finish_time"] is not None else "", wall=round(o["wall"], 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default="oval8,random0-9")
    ap.add_argument("--layout", default=None)
    ap.add_argument("--k", default="0,1,2,3")
    ap.add_argument("--speed", default="5")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--model", default="reduced")
    ap.add_argument("--alpha", default="1", help="detector miscalibration: true error spread / reported sigma")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="scores.csv")
    a = ap.parse_args()
    jobs = [(t, a.layout, float(k), float(v), s, a.model, float(al)) for t in expand(a.tracks)
            for k in a.k.split(",") for v in a.speed.split(",") for al in a.alpha.split(",") for s in range(a.seeds)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs -> {a.out}\n")
    print(f"{'alpha':>5} {'speed':>5} {'k':>4} {'pass':>7} {'miss':>7} {'collide':>8} {'not flown':>10} {'runs crashed':>13}"
          f" {'mean finish':>12}")
    keys = sorted({(r["alpha"], r["speed"], r["k"]) for r in rows})
    for al, v, k in keys:
        sel = [r for r in rows if r["alpha"] == al and r["speed"] == v and r["k"] == k]
        G = sum(r["gates"] for r in sel)
        fin = [r["finish"] for r in sel if r["finish"] != ""]
        print(f"{al:5g} {v:5g} {k:4g} {sum(r['passes'] for r in sel) / G:7.1%} {sum(r['misses'] for r in sel) / G:7.1%}"
              f" {sum(r['collisions'] for r in sel) / G:8.2%} {sum(r['not_flown'] for r in sel) / G:10.1%}"
              f" {sum(r['collisions'] > 0 for r in sel) / len(sel):13.1%}"
              f" {(sum(fin) / len(fin)) if fin else float('nan'):11.1f}s")


if __name__ == "__main__":
    main()
