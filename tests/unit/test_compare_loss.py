#!/usr/bin/env python3
"""Unit tests for the CI loss-curve comparison command.

These tests intentionally invoke the command-line interface. They run without a
GPU, model weights, or training data and protect the exit-code contract used by
Jenkins guards.
"""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPARE_LOSS = PROJECT_ROOT / "tests" / "utils" / "compare_loss.py"
FIELDNAMES = ["step", "loss", "loss_avg"]


def write_loss_csv(path: Path, rows: list[tuple[int, float, float]]) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDNAMES)
        writer.writeheader()
        for step, loss, loss_avg in rows:
            writer.writerow({"step": step, "loss": loss, "loss_avg": loss_avg})


class CompareLossCliTest(unittest.TestCase):
    def run_compare(self, current: Path, golden: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(COMPARE_LOSS),
                "--current",
                str(current),
                "--golden",
                str(golden),
                "--steps",
                "3",
                *extra_args,
            ],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_passes_within_tolerance_and_writes_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            current = directory / "current.csv"
            golden = directory / "golden.csv"
            report = directory / "report.json"
            write_loss_csv(current, [(0, 1.001, 1.001), (1, 2.002, 1.5015)])
            write_loss_csv(golden, [(0, 1.0, 1.0), (1, 2.0, 1.5)])

            result = self.run_compare(current, golden, "--tol", "0.01", "--report", str(report))

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("PASS", result.stdout)
            self.assertEqual(json.loads(report.read_text())["compared_steps"], 2)

    def test_fails_when_loss_exceeds_tolerance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            current = directory / "current.csv"
            golden = directory / "golden.csv"
            write_loss_csv(current, [(0, 1.5, 1.5)])
            write_loss_csv(golden, [(0, 1.0, 1.0)])

            result = self.run_compare(current, golden, "--tol", "0.01")

            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("FAIL", result.stdout)

    def test_returns_golden_missing_for_absent_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            current = directory / "current.csv"
            write_loss_csv(current, [(0, 1.0, 1.0)])

            result = self.run_compare(current, directory / "missing.csv")

            self.assertEqual(result.returncode, 2)
            self.assertIn("GOLDEN_MISSING", result.stdout)

    def test_returns_no_overlap_for_disjoint_steps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            current = directory / "current.csv"
            golden = directory / "golden.csv"
            write_loss_csv(current, [(10, 1.0, 1.0)])
            write_loss_csv(golden, [(0, 1.0, 1.0)])

            result = self.run_compare(current, golden)

            self.assertEqual(result.returncode, 4)
            self.assertIn("NO_OVERLAP", result.stdout)


if __name__ == "__main__":
    unittest.main()
