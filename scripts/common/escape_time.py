"""When does each run escape the zero-force plateau, and how does that scale with parameter count?

    python scripts/common/escape_time.py $OMOL_SCRATCH/runs/plateau/*

Works on metrics.jsonl only (no GPU, no torch). The plateau is train/zero_ratio = 1: the training error
relative to predicting zero force on the same batches. A run escapes at the first step where the
smoothed ratio drops below the threshold and stays there for --hold steps (or to the end of the run).
Runs that have not escaped are censored: they are shown as ">last step", never dropped.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

THRESHOLDS = (0.95, 0.9, 0.8)
MAIN = 0.9  # used for relapses, the per-size summary and the fit


def smooth(steps: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    """Mean over records within +-window/2 steps."""
    return np.array([y[np.abs(steps - s) <= window / 2].mean() for s in steps])


def escape_step(steps: np.ndarray, y: np.ndarray, thr: float, hold: int) -> int | None:
    for i in np.flatnonzero(y < thr):
        if (y[(steps >= steps[i]) & (steps <= steps[i] + hold)] < thr).all():
            return int(steps[i])
    return None


def relapse_step(steps: np.ndarray, y: np.ndarray, escaped: int | None, thr: float, hold: int) -> int | None:
    """First step after the escape where the ratio goes back above thr and stays there for `hold` steps."""
    if escaped is None:
        return None
    after = steps > escaped
    return escape_step(steps[after], -y[after], -thr, hold)


def load_run(run: Path, window: int, hold: int, baseline: float) -> dict | None:
    path = run / "metrics.jsonl"
    if not path.exists():
        return None
    train, val = {}, None
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # line cut off by preemption
            continue
        if "train/force_l2_mev" in r:
            # Keyed by step: a run resumed from a checkpoint logs some steps twice; keep the later one.
            train[r["step"]] = r.get("train/zero_ratio", r["train/force_l2_mev"] / baseline)
        if "val/force_l2_mev" in r:
            val = r["val/force_l2_mev"]
    if not train:
        return None
    steps = np.array(sorted(train))
    y = np.array([train[s] for s in steps], dtype=float)
    finite = np.isfinite(y)
    diverged = not finite.all()
    steps, y = steps[finite], y[finite]
    if not len(steps):
        return None
    y = smooth(steps, y, window)
    info = json.loads((run / "info.json").read_text())
    cfg = (run / "config.yaml").read_text()
    lr = next(float(l.split(":")[1]) for l in cfg.splitlines() if l.strip().startswith("lr:"))
    neighbor = any(l.strip() == "neighbor: true" for l in cfg.splitlines())
    esc = {t: escape_step(steps, y, t, hold) for t in THRESHOLDS}
    relapse = relapse_step(steps, y, esc[MAIN], MAIN, hold)
    status = "diverged" if diverged else "ok" if (run / "DONE").exists() else "unfinished"
    return {"name": run.name, "params": info["params_non_embedding"], "lr": lr, "neighbor": neighbor, "last": int(steps[-1]),
            "esc": esc, "relapse": relapse, "final": y[-1], "val": val, "status": status}


def fit_power_law(n: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """Least squares log T = a + b log N; returns (a, b)."""
    b, a = np.polyfit(np.log(n), np.log(t), 1)
    return a, b


def summarize(runs: list[dict]) -> None:
    groups = defaultdict(lambda: defaultdict(list))
    for r in runs:
        groups[r["lr"], r["neighbor"]][r["params"]].append(r)
    for (lr, neighbor), sizes in sorted(groups.items()):
        print(f"\nlr {lr:g}{', nearest-neighbor tokens' if neighbor else ''}, escape step at ratio < {MAIN}")
        print(f"{'params':>8} {'escaped':>8} {'median':>8} {'min':>7} {'max':>7} {'std/mean':>9}")
        n, t, censored = [], [], False
        for p, rs in sorted(sizes.items()):
            e = [r["esc"][MAIN] for r in rs]
            got = [x for x in e if x is not None]
            censored |= len(got) < len(e)
            # Censored runs escape later than anything observed, if at all: rank them last.
            med = float(np.median([math.inf if x is None else x for x in e]))
            rng = (f"{min(got):7d} {max(got) if len(got) == len(e) else '-':>7}") if got else f"{'-':>7} {'-':>7}"
            cv = f"{np.std(got, ddof=1) / np.mean(got):9.2f}" if len(got) == len(e) > 1 else f"{'-':>9}"
            print(f"{p / 1e6:7.1f}M {len(got):>4}/{len(e):<3} {f'{med:.0f}' if math.isfinite(med) else '-':>8} {rng} {cv}")
            n += [p] * len(got)
            t += got
        n, t = np.array(n, float), np.array(t, float)
        if censored:
            print("no fit: some runs have not escaped, and fitting only the ones that did would bias T low")
        elif len(sizes) < 3:
            print("no fit: needs at least 3 sizes")
        else:
            a, b = fit_power_law(n, t)
            resid = np.std(np.log(t) - a - b * np.log(n), ddof=2)
            print(f"fit: T ~ N^{b:.2f}, scatter around the fit x/{math.exp(resid):.2f}")
            big = n == n.max()
            if len(sizes) >= 4:
                a, b = fit_power_law(n[~big], t[~big])
                pred = math.exp(a + b * math.log(n.max()))
                print(f"held-out check: fit without {n.max() / 1e6:.1f}M (T ~ N^{b:.2f}) predicts {pred:.0f},"
                      f" observed median {np.median(t[big]):.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--window", type=int, default=100, help="smoothing window in steps")
    ap.add_argument("--hold", type=int, default=300, help="steps the ratio must stay below the threshold")
    ap.add_argument("--baseline", type=float, default=1067.0,
                    help="zero-prediction train L2 (meV/A) for old runs that did not log train/zero_ratio")
    args = ap.parse_args()
    runs = []
    for path in args.runs:
        r = load_run(path, args.window, args.hold, args.baseline)
        if r is None:
            print(f"skipping {path}: no training metrics")
        else:
            runs.append(r)
    runs.sort(key=lambda r: (r["lr"], r["neighbor"], r["params"], r["name"]))
    print(f"{'run':<28} {'params':>7} {'lr':>7} " + " ".join(f"{'T<' + str(t):>7}" for t in THRESHOLDS)
          + f" {'relapse':>8} {'final':>6} {'val L2':>7}  status")
    for r in runs:
        esc = " ".join(f"{'>' + str(r['last']) if r['esc'][t] is None else r['esc'][t]:>7}" for t in THRESHOLDS)
        val = "-" if r["val"] is None else f"{r['val']:.0f}"
        print(f"{r['name']:<28} {r['params'] / 1e6:6.1f}M {r['lr']:7.0e} {esc} {r['relapse'] or '-':>8}"
              f" {r['final']:6.3f} {val:>7}  {r['status']}")
    summarize(runs)


if __name__ == "__main__":
    main()
