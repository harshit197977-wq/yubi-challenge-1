"""Command-line interface for yubi_bond."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
import gc
from pathlib import Path
import time

from yubi_bond.config import EngineConfig
from yubi_bond.curves import DiscountCurve
from yubi_bond.elasticity import analyze
from yubi_bond.engine import prepare, price_fast, price_reference, to_results
from yubi_bond.exceptions import (
    DataContractError,
    DayCountError,
    ElasticityError,
    ParityError,
    PrecisionError,
    ScheduleError,
    SolverError,
    YubiPricingError,
)
from yubi_bond.fast.packing import pack, replicate
from yubi_bond.fast.warmup import warmup
from yubi_bond.io import generate_sample, load_inputs, sha256_of, write_json_atomic
from yubi_bond.parity import check_invariants, check_parity
from yubi_bond.report import RunArtifacts, build_report, render_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yubi_bond",
        description="High-precision bond pricing, solver, and demand elasticity engine.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run",
        help="Run portfolio pricing, parity, invariants, elasticity, and benchmark.",
    )
    run_parser.add_argument("--seed", type=int, default=20261205)
    run_parser.add_argument("--out", default="artifacts/report.json")
    run_parser.add_argument("--input", default=None)
    run_parser.add_argument("--batch-size", type=int, default=None)
    run_parser.add_argument("--repeats", type=int, default=None)
    run_parser.add_argument("--value-date", default=None)
    return parser


def _execute_run(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    cfg = EngineConfig(seed=args.seed)
    if args.batch_size is not None:
        cfg = replace(cfg, batch_size=args.batch_size)
    if args.repeats is not None:
        cfg = replace(cfg, repeats=args.repeats)
    if args.value_date is not None:
        cfg = replace(cfg, value_date=date.fromisoformat(args.value_date))

    if args.input is not None:
        terms, market = load_inputs(Path(args.input))
    else:
        terms, market = generate_sample(cfg)

    input_sha = sha256_of({"terms": terms, "market": market})
    bonds = prepare(terms, market, cfg)
    ref_by_isin = {}

    t_ref_0 = time.perf_counter_ns()
    ref_results = price_reference(bonds, market, cfg)
    t_ref_1 = time.perf_counter_ns()
    for r in ref_results:
        ref_by_isin[r.isin] = r

    curve = DiscountCurve(market.curve)
    batch = pack(
        [b.view for b in bonds],
        [b.terms for b in bonds],
        [b.quote for b in bonds],
        curve,
        market.value_date,
    )
    warm_stats = warmup(cfg)
    fast_arrays = price_fast(batch, cfg)
    fast_results = to_results(batch, fast_arrays, cfg)

    # Benchmark replicated batch across cfg.repeats
    rep_batch = replicate(batch, cfg.batch_size)
    # One steady-state untimed call before timed repeats
    _ = price_fast(rep_batch, cfg)
    fast_samples_ns: list[int] = []
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(cfg.repeats):
            b0 = time.perf_counter_ns()
            _ = price_fast(rep_batch, cfg)
            b1 = time.perf_counter_ns()
            fast_samples_ns.append(b1 - b0)
    finally:
        if was_enabled:
            gc.enable()

    # Elasticity analysis over market.demand
    bond_by_isin = {b.terms.isin: b for b in bonds}
    el_results = []
    for dp in market.demand:
        b = bond_by_isin.get(dp.isin)
        if b is None:
            raise DataContractError(f"Demand params reference unknown ISIN: {dp.isin}", isin=dp.isin)
        el_results.append(analyze(dp, b.view, ref_by_isin[dp.isin], b.terms.freq, cfg))

    parity_chk = check_parity(ref_results, fast_results, cfg)
    inv_chks = check_invariants(bonds, ref_results, cfg)
    all_checks = tuple(sorted((*inv_chks, parity_chk), key=lambda c: c.id))

    total_s = time.perf_counter() - t_start
    artifacts = RunArtifacts(
        input_sha256=input_sha,
        reference_results=ref_results,
        fast_results=fast_results,
        elasticity_results=tuple(el_results),
        checks=all_checks,
        warmup_ms=warm_stats.compile_ms,
        total_s=total_s,
        ref_samples_ns=(t_ref_1 - t_ref_0,),
        fast_samples_ns=tuple(fast_samples_ns),
        batch_size=cfg.batch_size,
    )
    report = build_report(artifacts, cfg)
    write_json_atomic(Path(args.out), report)
    print(render_table(report))
    return 0 if report["status"] == "PASS" else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _execute_run(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (DataContractError, ScheduleError, DayCountError) as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}")
        return 2
    except (SolverError, PrecisionError, ElasticityError) as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}")
        return 3
    except ParityError as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}")
        return 1
    except YubiPricingError as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}")
        return 1
