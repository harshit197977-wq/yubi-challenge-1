"""Build-time and startup Numba JIT warmup compiling all production kernel signatures."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np

from yubi_bond.config import EngineConfig
from yubi_bond.fast.curve import curve_price_batch, interp_log_df
from yubi_bond.fast.elasticity import demand_grid_kernel, shock_grid_kernel
from yubi_bond.fast.kernels import price_batch_kernel, risk_batch_kernel
from yubi_bond.fast.solver import solve_batch


@dataclass(frozen=True, slots=True)
class WarmupStats:
    compile_ms: float
    n_kernels: int


def warmup(cfg: EngineConfig) -> WarmupStats:
    """Compile every production Numba kernel signature and persist to NUMBA_CACHE_DIR."""
    t0 = time.perf_counter_ns()

    # Two-bond dummy batch: bond 0 triggers normal Newton, bond 1 triggers Brent fallback (newton_max=1)
    offsets = np.ascontiguousarray([0, 2, 4], dtype=np.int64)
    tau = np.ascontiguousarray([1.0, 2.0, 1.0, 2.0], dtype=np.float64)
    log_cf = np.ascontiguousarray([math.log(3.0), math.log(103.0), math.log(3.0), math.log(103.0)], dtype=np.float64)
    t_curve = np.ascontiguousarray([0.5, 1.0, 0.5, 1.0], dtype=np.float64)
    log_df = np.ascontiguousarray([-0.02, -0.04, -0.02, -0.04], dtype=np.float64)
    x = np.ascontiguousarray([math.log(1.025), math.log(1.04)], dtype=np.float64)
    freq = np.ascontiguousarray([2.0, 2.0], dtype=np.float64)
    z = np.ascontiguousarray([0.0, 0.01], dtype=np.float64)

    out_dirty = np.empty(2, dtype=np.float64)
    out_mac = np.empty(2, dtype=np.float64)
    out_mod = np.empty(2, dtype=np.float64)
    out_conv = np.empty(2, dtype=np.float64)
    out_dv01 = np.empty(2, dtype=np.float64)

    price_batch_kernel(offsets, log_cf, tau, x, out_dirty)
    risk_batch_kernel(offsets, log_cf, tau, x, freq, out_dirty, out_mac, out_mod, out_conv, out_dv01)

    log_target = np.ascontiguousarray([math.log(100.0), math.log(25.0)], dtype=np.float64)
    x0 = np.ascontiguousarray([math.log(1.03), math.log(1.03)], dtype=np.float64)
    out_x = np.empty(2, dtype=np.float64)
    out_iter = np.empty(2, dtype=np.int32)
    out_status = np.empty(2, dtype=np.int8)

    # Normal Newton + Brent fallback warmup
    solve_batch(
        offsets,
        log_cf,
        tau,
        log_target,
        x0,
        cfg.ytm_xtol_float,
        cfg.ytm_ftol_float,
        cfg.newton_max_iter,
        cfg.brent_max_iter,
        cfg.bracket_max_expand,
        cfg.x_abs_max,
        out_x,
        out_iter,
        out_status,
    )
    solve_batch(
        offsets,
        log_cf,
        tau,
        log_target,
        x0,
        cfg.ytm_xtol_float,
        cfg.ytm_ftol_float,
        1,
        cfg.brent_max_iter,
        cfg.bracket_max_expand,
        cfg.x_abs_max,
        out_x,
        out_iter,
        out_status,
    )

    pillar_t = np.ascontiguousarray([0.5, 1.0, 2.0], dtype=np.float64)
    pillar_val = np.ascontiguousarray([-0.02, -0.04, -0.08], dtype=np.float64)
    out_ldf = np.empty(4, dtype=np.float64)
    interp_log_df(t_curve, pillar_t, pillar_val, 0, out_ldf)
    interp_log_df(t_curve, pillar_t, np.ascontiguousarray([0.04, 0.04, 0.04], dtype=np.float64), 1, out_ldf)
    curve_price_batch(offsets, log_cf, t_curve, log_df, z, out_dirty)

    shocks = np.ascontiguousarray([s * 1e-4 for s in cfg.shocks_bp], dtype=np.float64)
    out_sp = np.empty((2, len(shocks)), dtype=np.float64)
    out_sdp = np.empty((2, len(shocks)), dtype=np.float64)
    shock_grid_kernel(offsets, log_cf, tau, x, freq, shocks, out_sp, out_sdp)

    dm_models = np.ascontiguousarray([0, 1, 2], dtype=np.int8)
    dm_q0 = np.ascontiguousarray([1000.0, 1000.0, 1000.0], dtype=np.float64)
    dm_y0 = np.ascontiguousarray([0.05, 0.05, 0.05], dtype=np.float64)
    dm_beta = np.ascontiguousarray([10.0, 10.0, 0.0], dtype=np.float64)
    dm_eta = np.ascontiguousarray([0.0, 0.0, 2.0], dtype=np.float64)
    dm_qmax = np.ascontiguousarray([0.0, 2000.0, 0.0], dtype=np.float64)
    dm_p0 = np.ascontiguousarray([100.0, 100.0, 100.0], dtype=np.float64)
    dm_y = np.ascontiguousarray([0.06, 0.06, 0.06], dtype=np.float64)
    dm_p = np.ascontiguousarray([95.0, 95.0, 95.0], dtype=np.float64)
    dm_out = np.empty(3, dtype=np.float64)
    demand_grid_kernel(dm_models, dm_q0, dm_y0, dm_beta, dm_eta, dm_qmax, dm_p0, dm_y, dm_p, dm_out)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    return WarmupStats(compile_ms=elapsed_ms, n_kernels=7)
