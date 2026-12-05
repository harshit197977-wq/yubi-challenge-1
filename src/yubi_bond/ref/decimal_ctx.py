"""Scoped Decimal arithmetic context and output quantization helpers."""

from __future__ import annotations

import decimal
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal

from yubi_bond.exceptions import PrecisionError

MAGNITUDE_LIMIT = Decimal("1E12")


def make_context(prec: int = 50) -> decimal.Context:
    """Create an isolated ROUND_HALF_EVEN Decimal context with strict traps."""
    return decimal.Context(
        prec=prec,
        rounding=decimal.ROUND_HALF_EVEN,
        traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow],
        Emin=-999999,
        Emax=999999,
    )


@contextmanager
def pricing_context(prec: int = 50) -> Iterator[decimal.Context]:
    """Thread-safe local Decimal context scope."""
    with decimal.localcontext(make_context(prec)) as ctx:
        yield ctx


def to_grid(x: Decimal, grid: Decimal = Decimal("1E-16")) -> Decimal:
    """Quantize a finite Decimal onto the canonical output grid."""
    if not x.is_finite():
        raise PrecisionError("Cannot quantize non-finite Decimal", context={"value": str(x)})
    if abs(x) >= MAGNITUDE_LIMIT:
        raise PrecisionError(
            "Decimal magnitude exceeds precision boundary",
            context={"value": str(x), "limit": str(MAGNITUDE_LIMIT)},
        )
    q = x.quantize(grid, rounding=decimal.ROUND_HALF_EVEN)
    if q == 0:
        return Decimal("0").quantize(grid)
    return q
