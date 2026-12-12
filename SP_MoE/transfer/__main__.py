import argparse
import os
from pathlib import Path

from .benchmark import benchmark
from .pipeline import MODEL_FACTORIES, plan, source_run, target_run
from .summary import summarize


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description="Patient-level ICI domain transfer")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("plan", help="Audit domains and build transfer manifests")
    prepare.set_defaults(action=plan)
    grid = commands.add_parser("benchmark", help="Audit, run T1/T2, adapt T2 checkpoints, and summarize")
    grid.set_defaults(action=benchmark)
    for cmd in (prepare, grid):
        cmd.add_argument("--input", type=Path, required=cmd is grid)
        cmd.add_argument("--manifest", type=Path)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--config", type=Path, default=Path("s0.yaml"))
        cmd.add_argument("--transfer-config", type=Path, default=Path("transfer.yaml"))
        cmd.add_argument("--architecture", choices=MODEL_FACTORIES, default="S0")
        cmd.add_argument("--endpoint", choices=["unrestricted", "matched"], nargs="+",
                         default=["unrestricted"])
        cmd.add_argument("--provenance", default="")
        cmd.add_argument("--globally-fitted", choices=["yes", "no", "unknown"], default="unknown")
    grid.add_argument("--device", default="cpu")
    review = grid.add_mutually_exclusive_group()
    review.add_argument("--audit-only", action="store_true", help="Stop after saving the audit")
    review.add_argument("--reviewed", action="store_true",
                        help="Execute an existing audit after it and smoke tests have been reviewed")

    for command, action in (("run", source_run), ("adapt", target_run)):
        run = commands.add_parser(command)
        run.set_defaults(action=action)
        run.add_argument("--plan", type=Path, required=True)
        run.add_argument("--fold", required=True)
        run.add_argument("--seed", type=int, required=True)
        run.add_argument("--device", default="cpu")
        if command == "adapt":
            run.add_argument("--support-seed", type=int, required=True)
            run.add_argument("--shots", type=int, required=True)
            run.add_argument("--support-mode", choices=["balanced", "natural"], default="balanced")

    summary = commands.add_parser("summarize")
    summary.set_defaults(action=summarize)
    summary.add_argument("--plan", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
