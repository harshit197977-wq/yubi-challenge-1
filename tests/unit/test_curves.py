"""Unit tests for continuously compounded zero curves and DF interpolation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.curves import DiscountCurve
from yubi_bond.enums import Interpolation
from yubi_bond.exceptions import DataContractError
from yubi_bond.fast.curve import interp_log_df
from yubi_bond.ref.decimal_ctx import pricing_context


def test_discount_curve_linear_zero_and_log_linear_df() -> None:
    t = (Decimal("1"), Decimal("5"), Decimal("10"))
    z = (Decimal("0.08"), Decimal("0.04"), Decimal("0.03"))  # inverted curve

    yc_lin = YieldCurve(as_of=date(2026, 12, 5), pillars_t=t, zero_rates=z, interpolation=Interpolation.LINEAR_ZERO)
    dc_lin = DiscountCurve(yc_lin)

    with pricing_context(50):
        assert dc_lin.df(Decimal("0")) == Decimal("1")
        # Flat zero extrapolation below t_1 and above t_n
        assert dc_lin.zero_rate(Decimal("0.25")) == Decimal("0.08")
        assert dc_lin.zero_rate(Decimal("20")) == Decimal("0.03")
        # Midpoint between 1 and 5 => 0.06
        assert abs(dc_lin.zero_rate(Decimal("3")) - Decimal("0.06")) <= Decimal("1E-48")
        assert abs(dc_lin.df(Decimal("3")) - (-Decimal("0.06") * Decimal("3")).exp()) <= Decimal("1E-48")

        # Equivalence between zero_rates and discount_factors construction
        dfs = tuple((-zi * ti).exp() for zi, ti in zip(z, t))
        yc_df = YieldCurve(
            as_of=date(2026, 12, 5),
            pillars_t=t,
            discount_factors=dfs,
            interpolation=Interpolation.LOG_LINEAR_DF,
        )
        dc_df = DiscountCurve(yc_df)
        assert abs(dc_df.df(Decimal("3")) - ((-Decimal("0.08") * Decimal("1") + (-Decimal("0.04") * Decimal("5"))) / Decimal("2")).exp()) <= Decimal("1E-48")

        # Numba interp_log_df matches Decimal curve
        pt, pv = dc_df.pillars_float()
        t_q = np.ascontiguousarray([0.0, 0.25, 1.0, 3.0, 7.5, 20.0], dtype=np.float64)
        out = np.empty(len(t_q), dtype=np.float64)
        interp_log_df(t_q, pt, pv, 0, out)
        for ti, ldf in zip(t_q, out):
            dec_df = float(dc_df.df(Decimal(str(ti))))
            assert abs(np.exp(ldf) - dec_df) <= 1e-13 * max(1.0, dec_df)

    with pytest.raises(DataContractError):
        dc_lin.df(Decimal("-0.1"))
