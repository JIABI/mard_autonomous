"""Unified CLI dispatcher (spec §2).

Subcommands: benchmark | simulate | train | evaluate | analyze.
Phase A implements `benchmark`; the rest are declared but raise until their
phase lands, so the CLI surface is stable from the start.

    python -m idcoh.run benchmark --config configs/stage1.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _not_yet(name: str, phase: str):
    def _fn(args):
        raise SystemExit(f"[idcoh] subcommand '{name}' arrives in {phase}; "
                         f"Phase A implements only 'benchmark'.")
    return _fn


def _apply_backend(args):
    """Set the forward backend as early as possible (before any intensity call)."""
    from idcoh import config as C, forward
    backend = getattr(args, "forward", None)
    if not backend:
        backend = C.load(args.config).get_path("forward.backend", "analytic")
    forward.set_backend(backend)


def _benchmark(args):
    _apply_backend(args)
    from scripts.benchmark import run_benchmark
    run_benchmark(args.config, n_jobs=args.n_jobs)


def _simulate(args):
    _apply_backend(args)
    from scripts.simulate import run_simulate
    run_simulate(args.config, seed=args.seed, controller=args.controller,
                 verbose=args.verbose)


def _gate_b(args):
    _apply_backend(args)
    from scripts.gate_b import run_gate_b
    result = run_gate_b(args.config, n_pairs=args.n_pairs, out_dir=args.out_dir)
    import sys as _sys
    _sys.exit(0 if result["gate_pass"] else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="idcoh")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p):
        p.add_argument("--config", default="configs/stage1.yaml")
        p.add_argument("--forward", choices=("analytic", "sasmodels"), default=None,
                       help="Forward-model backend (overrides forward.backend in config).")

    b = sub.add_parser("benchmark", help="Phase-A timing harness")
    _add_common(b)
    b.add_argument("--n-jobs", type=int, default=1)
    b.set_defaults(func=_benchmark)

    s = sub.add_parser("simulate", help="Phase-B closed-loop rollout / smoke test")
    _add_common(s)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--controller", choices=("kappa_greedy", "uniform"),
                   default="kappa_greedy")
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(func=_simulate)

    g = sub.add_parser("gate-b", help="Phase-B gate: 10-pair oracle rollout report")
    _add_common(g)
    g.add_argument("--n-pairs", type=int, default=10)
    g.add_argument("--out-dir", default="results/phaseB")
    g.set_defaults(func=_gate_b)

    c0 = sub.add_parser("phase-c0", help="Phase-C0 pilot (24 models end-to-end)")
    _add_common(c0)
    c0.add_argument("--out-dir", default="results/phaseC0")
    c0.set_defaults(func=lambda a: (_apply_backend(a),
        __import__("scripts.phase_c0", fromlist=["run_phase_c0"]).run_phase_c0(
            a.config, a.out_dir))[1])

    for name, phase in [("train", "Phase C"), ("evaluate", "Phase D"),
                        ("analyze", "Phase D")]:
        p = sub.add_parser(name, help=f"({phase})")
        _add_common(p)
        p.set_defaults(func=_not_yet(name, phase))

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
