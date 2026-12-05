"""Continuously compounded zero curve interpolation and discount factors."""

from __future__ import annotations

from bisect import bisect_right
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.enums import Interpolation
from yubi_bond.exceptions import DataContractError
from yubi_bond.ref.decimal_ctx import pricing_context


class DiscountCurve:
    """Decimal zero-rate and discount-factor curve with flat-zero extrapolation."""

    def __init__(self, spec: YieldCurve) -> None:
        self.spec = spec
        self._t: tuple[Decimal, ...] = spec.pillars_t
        with pricing_context(50):
            if spec.zero_rates is not None:
                self._z = spec.zero_rates
                self._ln_df = tuple(-z * t for z, t in zip(self._z, self._t))
            else:
                assert spec.discount_factors is not None
                self._ln_df = tuple(df.ln() for df in spec.discount_factors)
                self._z = tuple(-ln_df / t for ln_df, t in zip(self._ln_df, self._t))

    def zero_rate(self, t: Decimal) -> Decimal:
        if t < 0:
            raise DataContractError("Curve time t must be non-negative", context={"t": str(t)})
        with pricing_context(50):
            if t <= self._t[0]:
                return self._z[0]
            if t >= self._t[-1]:
                return self._z[-1]
            idx = bisect_right(self._t, t) - 1
            t0, t1 = self._t[idx], self._t[idx + 1]
            if self.spec.interpolation == Interpolation.LINEAR_ZERO:
                z0, z1 = self._z[idx], self._z[idx + 1]
                return z0 + (z1 - z0) * (t - t0) / (t1 - t0)
            ln0, ln1 = self._ln_df[idx], self._ln_df[idx + 1]
            ln_df = ln0 + (ln1 - ln0) * (t - t0) / (t1 - t0)
            return -ln_df / t

    def df(self, t: Decimal) -> Decimal:
        if t < 0:
            raise DataContractError("Curve time t must be non-negative", context={"t": str(t)})
        if t == 0:
            return Decimal("1")
        with pricing_context(50):
            if self.spec.interpolation == Interpolation.LOG_LINEAR_DF:
                if t <= self._t[0]:
                    return (-self._z[0] * t).exp()
                if t >= self._t[-1]:
                    return (-self._z[-1] * t).exp()
                idx = bisect_right(self._t, t) - 1
                t0, t1 = self._t[idx], self._t[idx + 1]
                ln0, ln1 = self._ln_df[idx], self._ln_df[idx + 1]
                ln_df = ln0 + (ln1 - ln0) * (t - t0) / (t1 - t0)
                return ln_df.exp()
            z = self.zero_rate(t)
            return (-z * t).exp()

    def pillars_float(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        t_arr = np.ascontiguousarray([float(x) for x in self._t], dtype=np.float64)
        if self.spec.interpolation == Interpolation.LINEAR_ZERO:
            val_arr = np.ascontiguousarray([float(x) for x in self._z], dtype=np.float64)
        else:
            val_arr = np.ascontiguousarray([float(x) for x in self._ln_df], dtype=np.float64)
        return t_arr, val_arr
