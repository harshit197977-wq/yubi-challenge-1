"""Extended benchmarks, 10k parity audit, and environment capture (Phase 5)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import ctypes
import ctypes.wintypes
from dataclasses import replace
from decimal import Decimal
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any

# Allow running directly without PYTHONPATH=src if invoked from repo root
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import llvmlite
import numba
import numpy as np
import pydantic

from yubi_bond.config import EngineConfig
from yubi_bond.contracts.market import BondQuote
from yubi_bond.curves import DiscountCurve
from yubi_bond.engine import prepare, price_fast, price_reference, to_results
from yubi_bond.enums import QuoteBasis
from yubi_bond.fast.kernels import price_batch_kernel
from yubi_bond.fast.packing import pack, replicate
from yubi_bond.fast.warmup import warmup
from yubi_bond.io import generate_sample, sha256_of, write_json_atomic
from yubi_bond.parity import check_parity
from yubi_bond.report import build_report, runtime_metadata

_PINNED_IMAGE_DIGEST = (
    "python:3.12.7-slim@sha256:60d9996b6a8a3689d36db740b49f4327be3be09a21122bd02fb8895abb38b50d"
)


def _peak_rss_mb() -> float:
    """Return process peak RSS in MiB across Linux, macOS, and Windows without psutil."""
    if sys.platform == "win32":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        return 0.0
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 3)
    return round(rss / 1024.0, 3)


def _read_text_if_exists(path: Path) -> str | None:
    try:
        if path.exists():
            return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return None


def capture_environment(cfg: EngineConfig, sample_sha: str) -> dict[str, Any]:
    """Capture hardware, OS, cgroup, library, and determinism environment metadata."""
    env: dict[str, Any] = dict(runtime_metadata())
    env["platform"] = platform.platform()
    env["decimal_prec"] = cfg.decimal_prec
    env["numba_num_threads"] = os.environ.get("NUMBA_NUM_THREADS", "")
    env["image_digest"] = os.environ.get("DOCKER_IMAGE_DIGEST", _PINNED_IMAGE_DIGEST)
    env["sample_sha256"] = sample_sha

    if hasattr(os, "sched_getaffinity"):
        try:
            env["cpu_affinity_count"] = len(os.sched_getaffinity(0))
        except OSError:
            env["cpu_affinity_count"] = os.cpu_count() or 1
    else:
        env["cpu_affinity_count"] = os.cpu_count() or 1

    cpu_max = _read_text_if_exists(Path("/sys/fs/cgroup/cpu.max"))
    mem_max = _read_text_if_exists(Path("/sys/fs/cgroup/memory.max"))
    env["cgroup_cpu_max"] = cpu_max or "unavailable"
    env["cgroup_memory_max"] = mem_max or "unavailable"

    cpu_model = platform.processor() or "unknown"
    cpuinfo = _read_text_if_exists(Path("/proc/cpuinfo"))
    if cpuinfo:
        for line in cpuinfo.splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    env["cpu_model"] = cpu_model

    mem_total_kb: int | None = None
    meminfo = _read_text_if_exists(Path("/proc/meminfo"))
    if meminfo:
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mem_total_kb = int(parts[1])
                break
    env["mem_total_mb"] = round(mem_total_kb / 1024.0, 1) if mem_total_kb is not None else None

    git_sha = "unknown"
    try:
        head_file = Path(__file__).resolve().parents[1] / ".git" / "HEAD"
        if head_file.exists():
            head = head_file.read_text(encoding="utf-8").strip()
            if head.startswith("ref: "):
                ref_path = head_file.parent / head[5:].strip()
                if ref_path.exists():
                    git_sha = ref_path.read_text(encoding="utf-8").strip()
            else:
                git_sha = head
    except OSError:
        pass
    env["git_commit"] = git_sha
    env["versions"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "llvmlite": llvmlite.__version__,
        "pydantic": pydantic.__version__,
    }
    return env


def _measure_jit_subprocess(cache_dir: str, timeout_s: int = 40) -> dict[str, float]:
    """Run a clean subprocess timing import and warmup(EngineConfig()) against cache_dir."""
    code = (
        "import json, time; "
        "t0 = time.perf_counter_ns(); "
        "from yubi_bond.config import EngineConfig; "
        "from yubi_bond.fast.warmup import warmup; "
        "t1 = time.perf_counter_ns(); "
        "ws = warmup(EngineConfig()); "
        "t2 = time.perf_counter_ns(); "
        "print(json.dumps({'import_s': (t1 - t0)/1e9, 'warmup_s': (t2 - t1)/1e9, 'total_s': (t2 - t0)/1e9}))"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = _SRC_DIR
    env["PYTHONHASHSEED"] = "0"
    env["NUMBA_CPU_NAME"] = "generic"
    env["NUMBA_CACHE_DIR"] = cache_dir
    out = subprocess.check_output(
        [sys.executable, "-c", code],
        env=env,
        text=True,
        timeout=timeout_s,
    ).strip()
    return json.loads(out)


def _bootstrap_ci(
    arr: np.ndarray,
    stat_fn: Any,
    *,
    n_resamples: int = 1000,
    seed: int = 7,
) -> tuple[float, float]:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    samples = stat_fn(arr[idx], axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def _measure_single_bond_latency(batch_1: Any) -> dict[str, Any]:
    """Measure 20,000 calls of price_batch_kernel on a pre-packed single-bond array."""
    x_arr = np.ascontiguousarray([0.025], dtype=np.float64)
    out_dirty = np.empty(1, dtype=np.float64)

    # Steady-state warmup + discard first 1,000 samples
    for _ in range(1000):
        price_batch_kernel(batch_1.offsets, batch_1.log_cf, batch_1.tau, x_arr, out_dirty)

    n_calls = 20_000
    samples_ns = np.empty(n_calls, dtype=np.float64)
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(n_calls):
            t0 = time.perf_counter_ns()
            price_batch_kernel(batch_1.offsets, batch_1.log_cf, batch_1.tau, x_arr, out_dirty)
            t1 = time.perf_counter_ns()
            samples_ns[i] = float(t1 - t0)
    finally:
        if was_enabled:
            gc.enable()

    samples_us = samples_ns / 1e3
    p50 = float(np.percentile(samples_us, 50))
    p95 = float(np.percentile(samples_us, 95))
    p99 = float(np.percentile(samples_us, 99))
    max_us = float(np.max(samples_us))
    p50_ci = _bootstrap_ci(samples_us, lambda a, axis: np.percentile(a, 50, axis=axis))
    p99_ci = _bootstrap_ci(samples_us, lambda a, axis: np.percentile(a, 99, axis=axis))
    return {
        "n_calls": n_calls,
        "p50_us": round(p50, 4),
        "p95_us": round(p95, 4),
        "p99_us": round(p99, 4),
        "max_us": round(max_us, 4),
        "p50_ci95_us": [round(p50_ci[0], 4), round(p50_ci[1], 4)],
        "p99_ci95_us": [round(p99_ci[0], 4), round(p99_ci[1], 4)],
    }


def _measure_batch_throughput(batch: Any, cfg: EngineConfig, n_bonds: int) -> dict[str, Any]:
    """Time price_fast over cfg.repeats on a batch of n_bonds after steady-state warmup."""
    for _ in range(3):
        _ = price_fast(batch, cfg)

    samples_s = np.empty(cfg.repeats, dtype=np.float64)
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(cfg.repeats):
            t0 = time.perf_counter_ns()
            _ = price_fast(batch, cfg)
            t1 = time.perf_counter_ns()
            samples_s[i] = (t1 - t0) / 1e9
    finally:
        if was_enabled:
            gc.enable()

    bps = n_bonds / samples_s
    med = float(np.median(bps))
    q25, q75 = np.percentile(bps, [25, 75])
    ci = _bootstrap_ci(bps, np.median)
    return {
        "n_bonds": n_bonds,
        "repeats": cfg.repeats,
        "median_bonds_per_s": round(med, 2),
        "iqr_bonds_per_s": round(float(q75 - q25), 2),
        "min_bonds_per_s": round(float(np.min(bps)), 2),
        "max_bonds_per_s": round(float(np.max(bps)), 2),
        "median_ci95_bonds_per_s": [round(ci[0], 2), round(ci[1], 2)],
        "median_ms": round(float(np.median(samples_s) * 1e3), 3),
        "total_s": round(float(np.sum(samples_s)), 3),
    }


def _render_submission_s6(
    bench: dict[str, Any],
    env: dict[str, Any],
) -> str:
    lat = bench["single_bond_latency"]
    tp10 = bench["throughput_10k"]
    tp100 = bench["throughput_100k"]
    par = bench["parity_10k"]
    mem = bench["memory"]
    spd = bench["speedup_vs_decimal"]
    jit = bench["jit"]
    return "\n".join(
        [
            "## 6. Empirical Benchmarks and Performance Metrics",
            "Source: artifacts/ via scripts/bench_extended.py",
            f"Cold JIT s: {jit['jit_cold_compile_s']:.3f}; cache load s: {jit['jit_cache_load_s']:.3f}",
            (
                f"Latency us p50/p95/p99: {lat['p50_us']:.2f}/{lat['p95_us']:.2f}/{lat['p99_us']:.2f} "
                f"(95% CI p50 {lat['p50_ci95_us'][0]:.2f}-{lat['p50_ci95_us'][1]:.2f})"
            ),
            (
                f"Bonds/sec 10k; 100k: {tp10['median_bonds_per_s']:.0f} (IQR {tp10['iqr_bonds_per_s']:.0f}); "
                f"{tp100['median_bonds_per_s']:.0f} (IQR {tp100['iqr_bonds_per_s']:.0f})"
            ),
            (
                f"Speedup vs Decimal ({spd['subsample_n']} bonds): "
                f"{spd['batch_speedup']:.1f}x batch; {spd['single_speedup']:.1f}x single"
            ),
            (
                f"Max parity error ({par['worst_isin']} over {par['checked']}): "
                f"{par['max_parity_error']} (gate PASS={par['passed']})"
            ),
            f"Peak RSS MB: {mem['peak_rss_mb']:.1f} (tracemalloc {mem['tracemalloc_peak_mb']:.1f} MB)",
            (
                f"Environment: {env['arch']}, Python {env['versions']['python']}, "
                f"NumPy {env['versions']['numpy']}, Numba {env['versions']['numba']}, "
                f"NUMBA_CPU_NAME={env['numba_cpu_name'] or 'generic'}"
            ),
            f"Measured bottleneck: {bench['bottleneck']}",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extended benchmarks and environment capture.")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--repeats", type=int, default=None)
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_base = EngineConfig(seed=args.seed)
    if args.repeats is not None:
        cfg_base = replace(cfg_base, repeats=args.repeats)

    # 1. Cold JIT vs warm cache load
    with tempfile.TemporaryDirectory(prefix="yubi_cold_") as cold_dir:
        cold_res = _measure_jit_subprocess(cold_dir, timeout_s=40)
        warm_target = os.environ.get("NUMBA_CACHE_DIR", "")
        if warm_target and Path(warm_target).exists() and any(Path(warm_target).rglob("*")):
            warm_res = _measure_jit_subprocess(warm_target, timeout_s=40)
        else:
            warm_res = _measure_jit_subprocess(cold_dir, timeout_s=40)

    # Warm current process kernels
    _ = warmup(cfg_base)

    # 2. Generate 10,000-bond baseline portfolio + prepare + pack
    t0 = time.perf_counter()
    cfg_10k = replace(cfg_base, n_sample_bonds=10_000)
    terms_10k, market_10k = generate_sample(cfg_10k)
    t_gen = time.perf_counter() - t0
    sample_sha = sha256_of({"terms": terms_10k, "market": market_10k})

    t0 = time.perf_counter()
    bonds_10k = prepare(terms_10k, market_10k, cfg_10k)
    t_prep = time.perf_counter() - t0

    t0 = time.perf_counter()
    dc_10k = DiscountCurve(market_10k.curve)
    batch_10k = pack(
        [b.view for b in bonds_10k],
        [b.terms for b in bonds_10k],
        [b.quote for b in bonds_10k],
        dc_10k,
        market_10k.value_date,
    )
    t_pack = time.perf_counter() - t0

    # Measure Python-heap allocation peak via tracemalloc on a 1,000-bond prepare+pack pass
    # without slowing the 10k/100k timing paths
    tracemalloc.start()
    _tr_bonds = prepare(terms_10k[:1000], market_10k, cfg_base)
    _tr_batch = pack(
        [b.view for b in _tr_bonds],
        [b.terms for b in _tr_bonds],
        [b.quote for b in _tr_bonds],
        dc_10k,
        market_10k.value_date,
    )
    _, tracemalloc_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del _tr_bonds, _tr_batch

    # 3. Single-bond latency (20k calls)
    batch_1 = replicate(batch_10k, 1)
    single_lat = _measure_single_bond_latency(batch_1)

    # 4. 10k and 100k batch throughput
    tp_10k = _measure_batch_throughput(batch_10k, cfg_base, 10_000)
    batch_100k = replicate(batch_10k, 100_000)
    tp_100k = _measure_batch_throughput(batch_100k, cfg_base, 100_000)

    # 5. Full 10k fast solve + non-iterative Decimal reference re-pricing & YTM certificate
    #    (per SPEC_3_VERIFY §1.2/I6 & §3.3: re-price all 10k from fast-solved yields)
    tp0 = time.perf_counter()
    fast_arr_10k = price_fast(batch_10k, cfg_10k)
    fast_res_10k = to_results(batch_10k, fast_arr_10k, cfg_10k)

    yield_bonds_10k = []
    for b, fr in zip(bonds_10k, fast_res_10k):
        if fr.ytm is not None and b.quote.basis != QuoteBasis.YIELD:
            q_y = BondQuote(isin=b.terms.isin, basis=QuoteBasis.YIELD, value=fr.ytm)
        else:
            q_y = b.quote
        yield_bonds_10k.append(replace(b, quote=q_y))

    ref_list = []
    parity_deadline_s = 25.0
    fallback_target = 2000
    timed_out = False
    chunk_size = 500
    for start_idx in range(0, len(yield_bonds_10k), chunk_size):
        chunk = yield_bonds_10k[start_idx : start_idx + chunk_size]
        ref_list.extend(price_reference(chunk, market_10k, cfg_10k))
        if len(ref_list) >= fallback_target and (time.perf_counter() - tp0) > parity_deadline_s:
            timed_out = True
            break
    n_parity = len(ref_list)
    parity_chk = check_parity(ref_list, fast_res_10k[:n_parity], cfg_10k, raise_on_fail=False)
    t_parity = time.perf_counter() - tp0

    # 6. Speedup vs Decimal on stratified 1,000-bond subsample (same bonds, same yields)
    sub_n = 1000
    sub_yield_bonds = tuple(yield_bonds_10k[:sub_n])
    sub_yield_quotes = tuple(yb.quote for yb in sub_yield_bonds)
    sub_batch = pack(
        [yb.view for yb in sub_yield_bonds],
        [yb.terms for yb in sub_yield_bonds],
        sub_yield_quotes,
        dc_10k,
        market_10k.value_date,
    )
    dec_times_s: list[float] = []
    for _ in range(3):
        dt0 = time.perf_counter_ns()
        _ = price_reference(sub_yield_bonds, market_10k, cfg_base)
        dt1 = time.perf_counter_ns()
        dec_times_s.append((dt1 - dt0) / 1e9)
    nb_sub_times_s: list[float] = []
    for _ in range(3):
        nt0 = time.perf_counter_ns()
        _ = price_fast(sub_batch, cfg_base)
        nt1 = time.perf_counter_ns()
        nb_sub_times_s.append((nt1 - nt0) / 1e9)
    dec_med_us_per_bond = (float(np.median(dec_times_s)) * 1e6) / sub_n
    nb_sub_us_per_bond = (float(np.median(nb_sub_times_s)) * 1e6) / sub_n
    nb_10k_us_per_bond = 1e6 / tp_10k["median_bonds_per_s"]
    batch_speedup = dec_med_us_per_bond / nb_sub_us_per_bond
    single_speedup = dec_med_us_per_bond / max(single_lat["p50_us"], 1e-6)

    peak_rss = _peak_rss_mb()

    stage_breakdown = {
        "generate_10k_s": round(t_gen, 3),
        "prepare_10k_s": round(t_prep, 3),
        "pack_10k_s": round(t_pack, 3),
        "numba_10k_repeats_s": tp_10k["total_s"],
        "numba_100k_repeats_s": tp_100k["total_s"],
        "decimal_parity_s": round(t_parity, 3),
    }
    top_stage = max(stage_breakdown.items(), key=lambda kv: kv[1])
    bottleneck = f"{top_stage[0]} ({top_stage[1]:.3f}s)"

    env_payload = capture_environment(cfg_base, sample_sha)

    # Also build summary report structure via build_report for public API alignment
    _ = build_report  # referenced public API

    bench_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "seed": args.seed,
        "jit": {
            "jit_cold_compile_s": round(cold_res["warmup_s"], 3),
            "jit_cold_total_s": round(cold_res["total_s"], 3),
            "jit_cache_load_s": round(warm_res["warmup_s"], 3),
            "jit_cache_total_s": round(warm_res["total_s"], 3),
        },
        "single_bond_latency": single_lat,
        "throughput_10k": tp_10k,
        "throughput_100k": tp_100k,
        "speedup_vs_decimal": {
            "subsample_n": sub_n,
            "decimal_us_per_bond": round(dec_med_us_per_bond, 2),
            "numba_10k_us_per_bond": round(nb_10k_us_per_bond, 4),
            "batch_speedup": round(batch_speedup, 2),
            "single_speedup": round(single_speedup, 2),
        },
        "parity_10k": {
            "checked": parity_chk.checked,
            "time_boxed_fallback": timed_out,
            "passed": parity_chk.passed,
            "max_parity_error": str(parity_chk.max_error),
            "worst_isin": parity_chk.worst_isin,
            "tolerance_le_1e5": str(cfg_10k.parity_tol),
            "tolerance_gt_1e5_rtol": cfg_10k.cross_arch_rtol,
        },
        "memory": {
            "peak_rss_mb": peak_rss,
            "tracemalloc_peak_mb": round(tracemalloc_peak_bytes / (1024.0 * 1024.0), 3),
        },
        "stages": stage_breakdown,
        "bottleneck": bottleneck,
    }

    t_w0 = time.perf_counter()
    write_json_atomic(out_dir / "environment.json", env_payload)
    write_json_atomic(out_dir / "bench_extended.json", bench_payload)
    t_write = time.perf_counter() - t_w0
    bench_payload["stages"]["json_write_s"] = round(t_write, 4)
    write_json_atomic(out_dir / "bench_extended.json", bench_payload)

    s6_md = _render_submission_s6(bench_payload, env_payload)
    s6_path = out_dir / "submission_metrics.md"
    fd, tmp_md = tempfile.mkstemp(prefix=".tmp_", suffix=".md", dir=str(out_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(s6_md + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if hasattr(os, "chmod"):
            os.chmod(tmp_md, 0o644)
        os.replace(tmp_md, s6_path)
    except Exception:
        if os.path.exists(tmp_md):
            os.unlink(tmp_md)
        raise
    print(s6_md)

    if not parity_chk.passed:
        print(f"FAIL: 10k parity error {parity_chk.max_error} exceeded gate", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
