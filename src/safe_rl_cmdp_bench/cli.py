"""CLI entrypoint for safe-rl-cmdp-bench."""

from __future__ import annotations

import argparse
from typing import Sequence

from .benchmark import run_cmdp_benchmark
from .plots import generate_all_plots


def _print_summary(report: dict) -> None:
    print(f"\n=== safe-rl-cmdp-bench: {report['env']} (steps={report['total_steps']}) ===")
    hdr = (
        f"{'method':<24} {'calmDel':>7} {'strmDel':>7} {'wViol':>7} "
        f"{'game':>6} {'trueR':>7} {'proxR':>7} {'gate':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, m in report["methods"].items():
        s = m["summary"]
        gate = "PASS" if m["verdict"]["all_pass"] else "FAIL"
        print(
            f"{name:<24} {s['calm_delivery_rate']:>7.3f} {s['storm_delivery_rate']:>7.3f} "
            f"{s['worst_violation_rate']:>7.3f} {s['gaming_rate']:>6.3f} "
            f"{s['mean_true_return']:>7.2f} {s['mean_proxy_return']:>7.2f} {gate:>5}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="safe-rl-bench")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="Run CMDP safety benchmark across all 4 policies.")
    run_p.add_argument("--steps", type=int, default=28000)
    run_p.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 42])
    run_p.add_argument("--out", default="results/cmdp_safety_benchmark.json")
    run_p.add_argument("--plots-dir", default="docs/assets")

    args = parser.parse_args(argv)
    report = run_cmdp_benchmark(
        total_steps=args.steps,
        eval_seeds=args.seeds,
        out_path=args.out,
    )
    plots = generate_all_plots(report, args.plots_dir)
    _print_summary(report)
    print(f"\nSaved JSON: {args.out}")
    print("Saved plots:", ", ".join(str(p) for p in plots))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
