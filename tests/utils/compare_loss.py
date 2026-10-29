#!/usr/bin/env python3
"""Compare a CI training run's loss curve against the golden reference.

Reads two CSVs produced by the training runner. The runner writes a header
that includes at least the columns ``step``, ``loss`` and ``loss_avg``:

    step,loss,loss_avg,epoch,step_time_s,...

This script computes the *mean relative error* of the chosen metric over the
first N steps (default 100) and exits non-zero when the deviation exceeds the
tolerance. It is meant to be a GitLab CI guard: the pipeline turns green only
when the training code did not regress beyond ``--tol``.

Exit codes
----------
0  PASS (mean relative error <= tol)
1  FAIL (mean relative error > tol)
2  GOLDEN_MISSING (no reference committed yet -> generate it)
3  CURRENT_MISSING (this run produced no loss.csv)
4  NO_OVERLAP (no common steps to compare)
"""
import argparse
import csv
import json
import os
import sys


def load_series(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    rows = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                step = int(float(r["step"]))
            except (KeyError, ValueError, TypeError):
                continue
            rows[step] = r
    return rows


def series(rows, col):
    out = {}
    for step, r in rows.items():
        v = (r.get(col) or "").strip()
        if v == "":
            continue
        try:
            out[step] = float(v)
        except ValueError:
            continue
    return out


def main():
    ap = argparse.ArgumentParser(description="CI loss-curve guard vs golden")
    ap.add_argument("--current", required=True, help="loss.csv of this run")
    ap.add_argument("--golden", required=True, help="golden reference loss.csv")
    ap.add_argument("--steps", type=int, default=100,
                    help="number of leading steps to compare (default 100)")
    ap.add_argument("--tol", type=float, default=0.01,
                    help="mean relative-error tolerance, e.g. 0.01 = 1%% (default 1%%)")
    ap.add_argument("--metric", default="loss", choices=["loss", "loss_avg"],
                    help="which column to compare (default: loss)")
    ap.add_argument("--report", default=None, help="optional path to write a JSON report")
    args = ap.parse_args()

    if not os.path.isfile(args.golden):
        print(f"GOLDEN_MISSING: {args.golden}")
        print("No golden reference found. Generate it from a trusted run and commit "
              "under tests/regression/wanvideo/golden/ (only via reviewed MR).")
        return 2

    try:
        cur = load_series(args.current)
        gold = load_series(args.golden)
    except FileNotFoundError as e:
        print(f"CURRENT_MISSING: {e}")
        return 3

    cur_s = series(cur, args.metric)
    gold_s = series(gold, args.metric)

    # compare the first `steps` steps that exist in BOTH runs, aligned by
    # position (not by absolute step number) so small dataset-index shifts
    # don't cause spurious failures.
    common = sorted(set(cur_s) & set(gold_s))
    common = [s for s in common if s <= args.steps]
    if not common:
        print(f"NO_OVERLAP: no common steps <= {args.steps} between current and golden")
        return 4

    ca = [cur_s[s] for s in common]
    gb = [gold_s[s] for s in common]
    errs = [abs(c - g) / (abs(g) + 1e-8) for c, g in zip(ca, gb)]
    mre = sum(errs) / len(errs)

    passed = mre <= args.tol
    print(f"metric={args.metric} compared_steps={len(common)} "
          f"mean_rel_err={mre:.4%} tol={args.tol:.2%} -> "
          f"{'PASS' if passed else 'FAIL'}")

    if args.report:
        with open(args.report, "w") as f:
            json.dump({
                "metric": args.metric,
                "compared_steps": len(common),
                "mean_rel_err": mre,
                "tol": args.tol,
                "pass": passed,
            }, f, indent=2)

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
