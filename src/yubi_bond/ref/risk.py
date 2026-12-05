"""Decimal reference analytic risk measures (durations, convexity, DV01)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from yubi_bond.exceptions import SolverError

if TYPE_CHECKING:
    from yubi_bond.cashflows import SettlementView
from yubi_bond.ref.decimal_ctx import pricing_context


@dataclass(frozen=True, slots=True)
class RiskMeasures:
    macaulay: Decimal
    modified: Decimal
    convexity: Decimal
    dv01: Decimal


def risk_measures(view: SettlementView, y: Decimal, freq: int) -> RiskMeasures:
    """Compute analytic Macaulay/modified duration, convexity, and DV01 per 100 notional."""
    if not view.flows or all(tau_i == 0 for tau_i in view.tau):
        return RiskMeasures(
            macaulay=Decimal("0"),
            modified=Decimal("0"),
            convexity=Decimal("0"),
            dv01=Decimal("0"),
        )

    eff_freq = Decimal(freq if freq > 0 else 1)
    with pricing_context(50):
        one_plus = Decimal("1") + y / eff_freq
        if one_plus <= 0:
            raise SolverError(
                "Yield outside domain (1 + y/f <= 0)",
                context={"y": str(y), "freq": str(freq)},
            )
        x = one_plus.ln()
        n_s = view.flows[0].notional_outstanding
        scale = Decimal("100") / n_s

        pvs = [
            Decimal("0") if cf.total == 0 else cf.total * scale * (-tau_i * x).exp()
            for cf, tau_i in zip(view.flows, view.tau)
        ]
        dirty = sum(pvs, Decimal("0"))
        if dirty <= 0:
            raise SolverError("Dirty price must be positive for risk measures")

        d_mac = sum(
            (pv / dirty) * tau_i / eff_freq for pv, tau_i in zip(pvs, view.tau)
        )
        d_mod = d_mac / one_plus
        conv = sum(
            (pv / dirty) * tau_i * (tau_i + Decimal("1"))
            for pv, tau_i in zip(pvs, view.tau)
        ) / (eff_freq * eff_freq * one_plus * one_plus)
        dv01 = d_mod * dirty * Decimal("1E-4")

        return RiskMeasures(
            macaulay=d_mac,
            modified=d_mod,
            convexity=conv,
            dv01=dv01,
        )


def delta_price_exact(view: SettlementView, y: Decimal, dy: Decimal, freq: int) -> Decimal:
    """Compute exact Decimal dirty price change for a yield shock dy."""
    from yubi_bond.ref.pricing import dirty_from_yield

    with pricing_context(50):
        return dirty_from_yield(view, y + dy, freq) - dirty_from_yield(view, y, freq)
