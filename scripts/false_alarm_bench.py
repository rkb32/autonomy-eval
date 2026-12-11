"""False-alarm rate of the detector on flights that should look normal.

Input: a directory of runNN .BIN files (e.g. runs/g4). Sorted by name, the first 6 are a frozen
baseline; the rest are held-out candidates. Each candidate is compared to the baseline with
sim=False and sim=True. A flight is a false alarm if the CI gate would fail it: a regression
(Comparison.failed, the same rule as cli.py). Improvements, unchanged metrics and "changed" events are not
false alarms. Incomparable flights are counted apart and left out of the rate. An unreadable file among the
first 6 stops the run: the baseline is never shifted.

  python scripts/false_alarm_bench.py runs/g4 --out false_alarms.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from autonomy_eval.compare import Incomparable, compare
from autonomy_eval.metrics import summarize

BASELINE_N = 6
ALPHA = 0.05


def upper_bound(flagged: int, n: int, alpha: float = ALPHA) -> float | None:
    """One-sided (1-alpha) upper bound on the false-alarm rate.

    flagged == 0 gives the closed form 1 - alpha**(1/n). For flagged > 0 it is the exact
    (Clopper-Pearson) bound: the p at which P(X <= flagged) = alpha under Binomial(n, p).
    """
    if n <= 0:
        return None
    if flagged < 0 or flagged > n:
        raise ValueError("flagged must be between 0 and n")
    if flagged == 0:
        return 1 - alpha ** (1 / n)
    if flagged == n:
        return 1.0
    log_n_fact = math.lgamma(n + 1)
    log_comb = [log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(flagged + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(100):
        p = (lo + hi) / 2
        if p == lo or p == hi:
            break
        log_p = math.log(p)
        log_q = math.log1p(-p)
        cdf = math.fsum(
            math.exp(log_comb[i] + i * log_p + (n - i) * log_q)
            for i in range(flagged + 1)
        )
        lo, hi = (p, hi) if cdf > alpha else (lo, p)
    return (lo + hi) / 2


def evaluate(baseline, candidates, sim: bool) -> dict:
    """candidates: list of (name, FlightSummary). Returns counts for one mode."""
    flights, per_metric, flagged, incomparable = [], Counter(), 0, []
    for name, cand in candidates:
        try:
            cmp = compare(cand, baseline, sim=sim)
        except Incomparable as e:
            # e.g. the baseline mixes vehicle types. Record it and keep the rest of the run.
            incomparable.append({"file": name, "error": str(e)})
            continue
        # The CI gate's rule (cli.py): a worse metric, or a new alarming message.
        reasons = [f.metric for f in cmp.regressions] + ["new_alarm"] * len(cmp.new_alarms)
        if cmp.failed:
            flagged += 1
        per_metric.update(reasons)
        flights.append({"file": name, "findings": reasons, "failed": cmp.failed,
                        "alarm_texts": [m.text for m in cmp.new_alarms]})
    n = len(flights)
    return {"sim": sim, "held_out": n, "flagged": flagged, "upper_bound_95": upper_bound(flagged, n),
            "findings_per_metric": dict(sorted(per_metric.items())), "flights": flights,
            "incomparable": incomparable}


def random_baseline_rates(readable: list, trials: int, seed: int, sim: bool) -> list[float]:
    """Flag rate for `trials` random 6-flight baselines drawn from the batch; the rest of the batch is held out.

    The held-out sets overlap between trials, so the rates are not independent. Read the mean and the 90th
    percentile as an estimate, not as a bound.
    """
    rng = random.Random(seed)
    rates = []
    for _ in range(trials):
        picked = set(rng.sample(range(len(readable)), BASELINE_N))
        base = [readable[i][1] for i in sorted(picked)]
        held = [readable[i] for i in range(len(readable)) if i not in picked]
        r = evaluate(base, held, sim)
        if r["held_out"]:
            rates.append(r["flagged"] / r["held_out"])
    return rates


def percentile(xs: list[float], q: float) -> float:
    """Nearest-rank percentile, q in (0, 1]."""
    s = sorted(xs)
    return s[max(0, math.ceil(q * len(s)) - 1)]


def _natural_key(p: Path) -> list:
    """run2 sorts before run10: digit runs compare as numbers, not as text."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def run(directory: Path, random_baselines: int = 0, seed: int = 1) -> dict:
    files = sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".bin"),
                   key=_natural_key)
    ordered, skipped = [], []          # (name, summary or None), in name order; None keeps the file's slot
    for p in files:
        try:
            ordered.append((p.name, summarize(p)))
        except Exception as e:
            skipped.append({"file": p.name, "error": f"{type(e).__name__}: {e}"})
            ordered.append((p.name, None))
    head = ordered[:BASELINE_N]
    unreadable_head = [n for n, s in head if s is None]
    result = {"directory": str(directory), "baseline": [n for n, _ in head], "skipped": skipped, "modes": {}}
    if len(head) < BASELINE_N:
        result["error"] = f"only {len(head)} files, need {BASELINE_N} for the baseline"
        return result
    if unreadable_head:
        # An unreadable file would shift the baseline to the next file. Stop instead.
        result["error"] = (f"baseline file(s) unreadable: {', '.join(unreadable_head)}; the baseline is the first "
                           f"{BASELINE_N} files by name, so the run stops instead of shifting it")
        return result
    baseline = [s for _, s in head]
    candidates = [(n, s) for n, s in ordered[BASELINE_N:] if s is not None]
    for label, sim in (("sim=False", False), ("sim=True", True)):
        result["modes"][label] = evaluate(baseline, candidates, sim)
    if random_baselines:
        readable = [(n, s) for n, s in ordered if s is not None]
        result["seed"] = seed
        result["random_baselines"] = {}
        for label, sim in (("sim=False", False), ("sim=True", True)):
            rates = random_baseline_rates(readable, random_baselines, seed, sim)
            result["random_baselines"][label] = {
                "trials": len(rates),
                "mean": sum(rates) / len(rates) if rates else None,
                "p90": percentile(rates, 0.9) if rates else None,
                "rates": rates,
            }
    return result


def summary_text(result: dict) -> str:
    lines = []
    if "error" in result:
        lines.append(f"ERROR: {result['error']}")
    for label, m in result["modes"].items():
        b = m["upper_bound_95"]
        bound = "n/a" if b is None else f"{b:.3f}"
        lines.append(f"{label}: held-out={m['held_out']} flagged={m['flagged']} "
                     f"incomparable={len(m['incomparable'])} "
                     f"95% one-sided upper bound on false-alarm rate={bound}")
        if m["findings_per_metric"]:
            lines.append("  findings per metric: " + ", ".join(f"{k}={v}" for k, v in m["findings_per_metric"].items()))
        for s in m.get("incomparable", []):
            lines.append(f"INCOMPARABLE {s['file']} ({label}): {s['error']}")
    for label, rr in result.get("random_baselines", {}).items():
        if rr["mean"] is not None:
            seed_part = f" seed={result['seed']}" if "seed" in result else ""
            lines.append(f"{label} random baselines: trials={rr['trials']}{seed_part} mean flag rate={rr['mean']:.3f} "
                         f"90th percentile={rr['p90']:.3f} (overlapping held-out sets: an estimate, not a bound)")
    if result.get("skipped"):
        lines.append(f"NOTE: {len(result['skipped'])} file(s) could not be read and are not counted in held-out")
    for s in result["skipped"]:
        lines.append(f"SKIPPED {s['file']}: {s['error']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("directory", type=Path)
    ap.add_argument("--out", type=Path, default=Path("false_alarms.json"))
    ap.add_argument("--random-baselines", type=int, default=0,
                    help="also estimate the flag rate over this many random 6-flight baselines (0 = off)")
    ap.add_argument("--seed", type=int, default=1, help="seed for --random-baselines")
    args = ap.parse_args(argv)
    result = run(args.directory, args.random_baselines, args.seed)
    args.out.write_text(json.dumps(result, indent=1))
    print(summary_text(result))
    print(f"wrote {args.out}")
    return 1 if "error" in result else 0


if __name__ == "__main__":
    sys.exit(main())
