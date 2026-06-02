from __future__ import annotations

import argparse
from pathlib import Path

from .runner import run_dataset
from .solver import MpecEpmConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mpec-epm",
        description="Run an MPEC exact-penalty heuristic on binary LP/MPS instances.",
    )
    parser.add_argument("input", help="LP/MPS file or directory containing .lp/.mps instances")
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory for per-instance JSON files and summary.jsonl",
    )
    parser.add_argument("--max-outer-iters", type=int, default=60)
    parser.add_argument("--rho0", type=float, default=0.01)
    parser.add_argument("--rho-scale", type=float, default=10.0 ** 0.5)
    parser.add_argument("--rho-update-every", type=int, default=10)
    parser.add_argument("--stop-dist", type=float, default=1e-3)
    parser.add_argument("--integrality-tol", type=float, default=1e-5)
    parser.add_argument("--repair-time-limit", type=float, default=60.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-skip-solved", action="store_true", help="Re-run instances even if result JSON exists")
    parser.add_argument("--show-scip-output", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = MpecEpmConfig(
        max_outer_iters=args.max_outer_iters,
        rho0=args.rho0,
        rho_scale=args.rho_scale,
        rho_update_every=args.rho_update_every,
        integrality_tol=args.integrality_tol,
        stop_dist=args.stop_dist,
        repair_time_limit=args.repair_time_limit,
        threads=args.threads,
        scip_quiet=not args.show_scip_output,
    )
    run_dataset(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        config=config,
        skip_solved=not args.no_skip_solved,
    )


if __name__ == "__main__":
    main()
