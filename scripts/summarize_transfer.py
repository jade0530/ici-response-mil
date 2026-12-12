#!/usr/bin/env python3
"""Create a read-only snapshot of cached T0–T3 artifacts."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from SP_MoE.transfer.recovery import recover


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--t0-dir", type=Path, action="append", default=[],
                        help="Identify an S0 cache when only a history file is available")
    parser.add_argument("--scheduler-status", type=Path, help="Optional TSV with run_dir and state")
    args = parser.parse_args()
    status = recover(args.results_dir, args.output_dir, args.t0_dir, args.scheduler_status)
    for key, value in sorted(status.items()):
        print(f"{key}: {value}")
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
