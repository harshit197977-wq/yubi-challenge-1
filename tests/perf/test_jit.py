"""Numba JIT cache, array layout, and zero-recompilation guard tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from yubi_bond.config import EngineConfig
from yubi_bond.curves import DiscountCurve
from yubi_bond.engine import prepare, price_fast
from yubi_bond.fast.curve import curve_price_batch, interp_log_df
from yubi_bond.fast.elasticity import demand_grid_kernel, shock_grid_kernel
from yubi_bond.fast.kernels import price_batch_kernel, risk_batch_kernel
from yubi_bond.fast.packing import pack, replicate
from yubi_bond.fast.solver import solve_batch
from yubi_bond.fast.warmup import warmup
from yubi_bond.io import generate_sample


@pytest.mark.perf
def test_pack_dtypes_and_c_contiguity() -> None:
    """Verify pack() and replicate() produce aligned C-contiguous arrays across sizes."""
    cfg = EngineConfig(n_sample_bonds=16)
    terms, market = generate_sample(cfg)
    bonds = prepare(terms, market, cfg)
    dc = DiscountCurve(market.curve)

    for n_sub in (0, 1, len(bonds)):
        b = pack(
            [x.view for x in bonds[:n_sub]],
            [x.terms for x in bonds[:n_sub]],
            [x.quote for x in bonds[:n_sub]],
            dc,
            market.value_date,
        )
        for arr, dt in (
            (b.offsets, np.int64),
            (b.tau, np.float64),
            (b.log_cf, np.float64),
            (b.t_curve, np.float64),
            (b.log_df, np.float64),
            (b.freq, np.float64),
            (b.accrued, np.float64),
            (b.quote_basis, np.int8),
            (b.quote_value, np.float64),
            (b.guess_x, np.float64),
        ):
            assert arr.dtype == dt
            assert arr.flags["C_CONTIGUOUS"]
            assert arr.flags["ALIGNED"]

    rep = replicate(
        pack(
            [x.view for x in bonds],
            [x.terms for x in bonds],
            [x.quote for x in bonds],
            dc,
            market.value_date,
        ),
        10_000,
    )
    assert len(rep.isins) == 10_000
    assert rep.tau.flags["C_CONTIGUOUS"]
    assert rep.offsets.dtype == np.int64


@pytest.mark.perf
def test_zero_recompilation_after_warmup() -> None:
    """Assert kernel.signatures count does not increase across 1-bond, edge, and 10k batches."""
    cfg = EngineConfig(n_sample_bonds=32)
    warmup(cfg)

    tracked = {
        "price_batch_kernel": price_batch_kernel,
        "risk_batch_kernel": risk_batch_kernel,
        "solve_batch": solve_batch,
        "interp_log_df": interp_log_df,
        "curve_price_batch": curve_price_batch,
        "shock_grid_kernel": shock_grid_kernel,
        "demand_grid_kernel": demand_grid_kernel,
    }
    before_sigs = {name: len(fn.signatures) for name, fn in tracked.items()}
    for name, count in before_sigs.items():
        assert count >= 1, f"{name} was not compiled during warmup"

    terms, market = generate_sample(cfg)
    bonds = prepare(terms, market, cfg)
    dc = DiscountCurve(market.curve)
    batch_full = pack(
        [x.view for x in bonds],
        [x.terms for x in bonds],
        [x.quote for x in bonds],
        dc,
        market.value_date,
    )

    # 1. Single-bond batch
    b_one = replicate(batch_full, 1)
    _ = price_fast(b_one, cfg)

    # 2. Empty-adjacent batch (slice containing matured + active bond)
    b_edge = pack(
        [bonds[10].view, bonds[0].view],
        [bonds[10].terms, bonds[0].terms],
        [bonds[10].quote, bonds[0].quote],
        dc,
        market.value_date,
    )
    _ = price_fast(b_edge, cfg)

    # 3. 10k replicated batch
    b_10k = replicate(batch_full, 10_000)
    arrays_10k = price_fast(b_10k, cfg)
    assert np.isfinite(arrays_10k.dirty[0])

    # 4. Shock grid & demand grid calls
    x_arr = np.ascontiguousarray(
        [math.log1p(0.05 / 2.0) for _ in range(len(batch_full.isins))], dtype=np.float64
    )
    shocks = np.ascontiguousarray([s * 1e-4 for s in cfg.shocks_bp], dtype=np.float64)
    out_p = np.empty((len(batch_full.isins), len(shocks)), dtype=np.float64)
    out_dp = np.empty((len(batch_full.isins), len(shocks)), dtype=np.float64)
    shock_grid_kernel(
        batch_full.offsets,
        batch_full.log_cf,
        batch_full.tau,
        x_arr,
        batch_full.freq,
        shocks,
        out_p,
        out_dp,
    )
    dm_m = np.ascontiguousarray([0, 1, 2], dtype=np.int8)
    dm_f = np.ascontiguousarray([1000.0, 1000.0, 1000.0], dtype=np.float64)
    dm_y = np.ascontiguousarray([0.05, 0.05, 0.05], dtype=np.float64)
    dm_b = np.ascontiguousarray([10.0, 10.0, 0.0], dtype=np.float64)
    dm_e = np.ascontiguousarray([0.0, 0.0, 2.0], dtype=np.float64)
    dm_qm = np.ascontiguousarray([0.0, 2000.0, 0.0], dtype=np.float64)
    dm_p = np.ascontiguousarray([100.0, 100.0, 100.0], dtype=np.float64)
    dm_out = np.empty(3, dtype=np.float64)
    demand_grid_kernel(dm_m, dm_f, dm_y, dm_b, dm_e, dm_qm, dm_p, dm_y, dm_p, dm_out)

    after_sigs = {name: len(fn.signatures) for name, fn in tracked.items()}
    assert after_sigs == before_sigs, f"Recompilation detected: {before_sigs} -> {after_sigs}"
