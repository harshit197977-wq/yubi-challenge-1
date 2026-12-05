"""Reporting utilities, runtime metadata, latency statistics, and terminal table rendering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
import os
import platform
from typing import Any

import llvmlite
import numba
import numpy as np
import pydantic

from yubi_bond.config import EngineConfig
from yubi_bond.contracts.results import ElasticityResult, PricingResult
from yubi_bond.io import sha256_of
from yubi_bond.parity import CheckResult


@dataclass(frozen=True, slots=True)
class RunArtifacts:
    input_sha256: str
    reference_results: tuple[PricingResult, ...]
    fast_results: tuple[PricingResult, ...]
    elasticity_results: tuple[ElasticityResult, ...]
    checks: tuple[CheckResult, ...]
    warmup_ms: float
    total_s: float
    ref_samples_ns: tuple[int, ...]
    fast_samples_ns: tuple[int, ...]
    batch_size: int
    errors: tuple[str, ...] = ()


def runtime_metadata() -> dict[str, str | int]:
    """Capture non-deterministic runtime environment metadata."""
    return {
        "arch": platform.machine(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "llvmlite": llvmlite.__version__,
        "pydantic": pydantic.__version__,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        "numba_cpu_name": os.environ.get("NUMBA_CPU_NAME", ""),
        "numba_cache_dir": os.environ.get("NUMBA_CACHE_DIR", ""),
    }


def latency_stats(samples_ns: Sequence[int], n_items: int) -> dict[str, float]:
    """Compute batch ms percentiles and amortized bonds/sec from nanosecond samples."""
    if not samples_ns or n_items <= 0:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "bonds_per_s": 0.0}
    arr_ms = np.asarray(samples_ns, dtype=np.float64) / 1e6
    p50 = float(np.percentile(arr_ms, 50))
    p95 = float(np.percentile(arr_ms, 95))
    p99 = float(np.percentile(arr_ms, 99))
    bonds_per_s = (n_items / (p50 / 1e3)) if p50 > 0.0 else 0.0
    return {
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "bonds_per_s": bonds_per_s,
    }


def build_report(run: RunArtifacts, cfg: EngineConfig) -> dict[str, Any]:
    """Assemble structured JSON report splitting deterministic and runtime sections."""
    det_payload = {
        "config": {
            "seed": cfg.seed,
            "value_date": cfg.value_date.isoformat(),
            "n_sample_bonds": cfg.n_sample_bonds,
            "decimal_prec": cfg.decimal_prec,
            "output_grid": str(cfg.output_grid),
            "parity_tol": str(cfg.parity_tol),
            "parity_max_dirty": str(cfg.parity_max_dirty),
        },
        "input_sha256": run.input_sha256,
        "reference_results": [r.model_dump(mode="python") for r in run.reference_results],
        "elasticity": [e.model_dump(mode="python") for e in run.elasticity_results],
    }
    results_sha = sha256_of(det_payload)
    deterministic = dict(det_payload)
    deterministic["results_sha256"] = results_sha

    all_passed = all(c.passed for c in run.checks) and not run.errors
    fast_stats = latency_stats(run.fast_samples_ns, run.batch_size)
    ref_stats = latency_stats(run.ref_samples_ns, len(run.reference_results))

    meta = runtime_metadata()
    meta["warmup_ms"] = round(run.warmup_ms, 3)
    meta["total_s"] = round(run.total_s, 4)
    meta["batch_size"] = run.batch_size
    meta["repeats"] = len(run.fast_samples_ns)
    meta["latency"] = {
        "reference": ref_stats,
        "fast": fast_stats,
    }
    meta["throughput_bonds_per_s"] = round(fast_stats["bonds_per_s"], 2)

    return {
        "schema_version": "1.0",
        "status": "PASS" if all_passed else "FAIL",
        "deterministic": deterministic,
        "checks": [c.model_dump(mode="python") for c in run.checks],
        "fast": {
            "results": [f.model_dump(mode="python") for f in run.fast_results],
        },
        "runtime": meta,
        "errors": list(run.errors),
    }


def render_table(report: Mapping[str, Any]) -> str:
    """Render concise CLI summary table from report dict."""
    det = report["deterministic"]
    cfg = det["config"]
    rt = report["runtime"]
    n_bonds = len(det["reference_results"])
    lines = [
        f"YUBI BOND  seed={cfg['seed']}  bonds={n_bonds}  arch={rt['arch']}",
        f"{'CHECK':<24} {'CHECKED':>8} {'SKIPPED':>8} {'MAX_ERR':>14} {'STATUS':>8}",
    ]
    for chk in sorted(report["checks"], key=lambda c: int(c["id"])):
        status_str = "PASS" if chk["passed"] else "FAIL"
        lines.append(
            f"{chk['id']} {chk['name']:<22} {chk['checked']:>8} {chk['skipped']:>8} "
            f"{str(chk['max_error']):>14} {status_str:>8}"
        )

    lat = rt["latency"]
    ref_l = lat["reference"]
    fast_l = lat["fast"]
    lines.append(f"{'PATH':<12} {'BONDS':>8} {'p50_ms':>10} {'p95_ms':>10} {'p99_ms':>10} {'bonds/s':>12}")
    lines.append(
        f"{'reference':<12} {n_bonds:>8} {ref_l['p50_ms']:>10.3f} {ref_l['p95_ms']:>10.3f} "
        f"{ref_l['p99_ms']:>10.3f} {ref_l['bonds_per_s']:>12.1f}"
    )
    lines.append(
        f"{'fast':<12} {rt['batch_size']:>8} {fast_l['p50_ms']:>10.3f} {fast_l['p95_ms']:>10.3f} "
        f"{fast_l['p99_ms']:>10.3f} {fast_l['bonds_per_s']:>12.1f}"
    )

    el_list = det["elasticity"]
    no_clr = sum(1 for e in el_list if str(e["regime"]) == "NO_CLEARING")
    lines.append(f"elasticity  analyzed={len(el_list)}  no_clearing={no_clr}")
    lines.append(f"RESULT: {report['status']}")
    return "\n".join(lines)
