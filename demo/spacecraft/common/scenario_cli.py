"""Command-line options shared by the spacecraft verification scripts."""
import argparse
import os
import re
import tempfile


def parser(description: str, eps: float = None, update_period: float = None, init_error: float = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    if eps is not None:
        p.add_argument("--eps", type=float, default=eps, help=f"ground-station position noise radius in km (default {eps})")
    if update_period is not None:
        p.add_argument("--update-period", type=float, default=update_period,
                       help=f"seconds between ground-station updates (default {update_period:g})")
    if init_error is not None:
        p.add_argument("--init-error", type=float, default=init_error,
                       help=f"initial estimation error in km (default {init_error})")
    p.add_argument("--sims", type=int, default=0, help="also run this many simulations and report their A/I and F/I")
    p.add_argument("--no-plot", action="store_true", help="skip the figure")
    return p


def configured_controller(path: str, update_period: float, default: float = 900) -> str:
    """The decision-logic file with UPDATE_PERIOD set; a temporary copy when it differs from the default."""
    if update_period == default:
        return path
    with open(path) as f:
        src = f.read()
    new, n = re.subn(r"^UPDATE_PERIOD = .*$", f"UPDATE_PERIOD = {update_period:g}", src, flags=re.M)
    if n != 1:
        raise ValueError(f"{path}: expected one UPDATE_PERIOD assignment, found {n}")
    out = os.path.join(tempfile.mkdtemp(prefix="verse_spacecraft_"), os.path.basename(path))
    with open(out, "w") as f:
        f.write(new)
    return out


def remove_files(paths):
    for p in paths:
        if os.path.exists(p):
            os.remove(p)


def report_ratios(label: str, diam, diam_0: float) -> None:
    """A/I (average diameter over initial) and F/I (final over initial), as in the paper's Table 2."""
    diam_f, diam_bar = diam[-1], sum(diam) / len(diam)
    print(f"{label}F/I: {diam_f / diam_0:.5f}, A/I: {diam_bar / diam_0:.5f}\n"
          f" raw final: {diam_f:.5f}, raw average: {diam_bar:.5f}, raw initial: {diam_0:.5f}")
