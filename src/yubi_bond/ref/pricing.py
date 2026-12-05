"""Decimal reference pricing routines."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

from yubi_bond.config import EngineConfig

if TYPE_CHECKING:
    from yubi_bond.cashflows import SettlementView
    from yubi_bond.curves import DiscountCurve
from yubi_bond.contracts.market import BondQuote
from yubi_bond.contracts.results import PricingResult, SolverMeta
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.enums import PricingPath, QuoteBasis, SolverStatus
from yubi_bond.exceptions import DataContractError, PrecisionError, SolverError
from yubi_bond.ref.decimal_ctx import pricing_context, to_grid
from yubi_bond.ref.risk import risk_measures
from yubi_bond.ref.solver import solve_ytm


def pv_vector(view: SettlementView, y: Decimal, freq: int) -> tuple[Decimal, ...]:
    """Return present value per 100 outstanding notional for each remaining cash flow."""
    if not view.flows:
        return ()
    eff_freq = Decimal(freq if freq > 0 else 1)
    with pricing_context(50):
        one_plus = Decimal("1") + y / eff_freq
        if one_plus <= 0:
            raise SolverError(
                "Yield outside domain (1 + y/f <= 0)",
                context={"y": str(y), "freq": str(freq)},
            )
        n_s = view.flows[0].notional_outstanding
        scale = Decimal("100") / n_s
        if all(t == 0 for t in view.tau):
            return tuple(cf.total * scale for cf in view.flows)
        x = one_plus.ln()
        if abs(x) > Decimal("50"):
            raise SolverError(
                "Log-yield magnitude exceeds domain bound",
                context={"x": str(x)},
            )
        out: list[Decimal] = []
        for cf, tau_i in zip(view.flows, view.tau):
            if cf.total == 0:
                out.append(Decimal("0"))
            else:
                df = Decimal("1") if tau_i == 0 else (-tau_i * x).exp()
                out.append(cf.total * scale * df)
        return tuple(out)


def dirty_from_yield(view: SettlementView, y: Decimal, freq: int) -> Decimal:
    """Compute unquantized Decimal dirty price per 100 outstanding notional from yield."""
    with pricing_context(50):
        return sum(pv_vector(view, y, freq), Decimal("0"))


def dirty_from_curve(
    view: SettlementView,
    curve: DiscountCurve,
    times: Sequence[Decimal],
    z: Decimal = Decimal("0"),
) -> Decimal:
    """Compute unquantized Decimal dirty price per 100 outstanding notional from zero curve."""
    if not view.flows:
        return Decimal("0")
    if len(times) != len(view.flows):
        raise DataContractError(
            "Curve times length must match remaining cash flows",
            context={"n_times": str(len(times)), "n_flows": str(len(view.flows))},
        )
    with pricing_context(50):
        n_s = view.flows[0].notional_outstanding
        scale = Decimal("100") / n_s
        total = Decimal("0")
        for cf, t_i in zip(view.flows, times):
            if cf.total != 0:
                df = curve.df(t_i) * (-z * t_i).exp()
                total += cf.total * scale * df
        return total


def price_from_quote(
    ts: BondTermSheet,
    view: SettlementView,
    quote: BondQuote,
    curve: DiscountCurve | None,
    cfg: EngineConfig,
    *,
    settle_date: date | None = None,
) -> PricingResult:
    """Price a bond on the Decimal reference path from a yield, clean, dirty, or z-spread quote."""
    with pricing_context(cfg.decimal_prec):
        zero_g = to_grid(Decimal("0"), cfg.output_grid)
        if not view.flows:
            return PricingResult(
                isin=ts.isin,
                ytm=None,
                clean=zero_g,
                accrued=zero_g,
                dirty=zero_g,
                macaulay=None,
                modified=None,
                convexity=None,
                dv01=None,
                solver=SolverMeta(
                    status=SolverStatus.MATURED,
                    iterations=0,
                    residual=Decimal("0"),
                    used_fallback=False,
                ),
                path=PricingPath.REFERENCE,
            )

        accrued_g = to_grid(view.accrued, cfg.output_grid)
        eff_freq = ts.freq if ts.freq > 0 else 1

        # Zero-time edge case (e.g. 30/360 BOND settling on 30th with maturity on 31st)
        if all(t == 0 for t in view.tau):
            n_s = view.flows[0].notional_outstanding
            undiscounted = sum((cf.total for cf in view.flows), Decimal("0")) * Decimal("100") / n_s
            if quote.basis == QuoteBasis.YIELD:
                one_plus = Decimal("1") + quote.value / Decimal(eff_freq)
                if one_plus <= 0 or abs(one_plus.ln()) > Decimal(str(cfg.x_abs_max)):
                    raise SolverError(
                        "Yield outside valid domain",
                        isin=ts.isin,
                        context={"y": str(quote.value)},
                    )
                dirty_g = to_grid(undiscounted, cfg.output_grid)
                clean_g = dirty_g - accrued_g
                return PricingResult(
                    isin=ts.isin,
                    ytm=None,
                    clean=clean_g,
                    accrued=accrued_g,
                    dirty=dirty_g,
                    macaulay=Decimal("0"),
                    modified=Decimal("0"),
                    convexity=Decimal("0"),
                    dv01=Decimal("0"),
                    solver=SolverMeta(
                        status=SolverStatus.YIELD_UNDEFINED,
                        iterations=0,
                        residual=Decimal("0"),
                        used_fallback=False,
                    ),
                    path=PricingPath.REFERENCE,
                )
            if quote.basis == QuoteBasis.CLEAN:
                clean_g = to_grid(quote.value, cfg.output_grid)
                dirty_g = clean_g + accrued_g
            elif quote.basis == QuoteBasis.DIRTY:
                dirty_g = to_grid(quote.value, cfg.output_grid)
                clean_g = dirty_g - accrued_g
            else:
                dirty_g = to_grid(undiscounted, cfg.output_grid)
                clean_g = dirty_g - accrued_g
            return PricingResult(
                isin=ts.isin,
                ytm=None,
                clean=clean_g,
                accrued=accrued_g,
                dirty=dirty_g,
                macaulay=Decimal("0"),
                modified=Decimal("0"),
                convexity=Decimal("0"),
                dv01=Decimal("0"),
                solver=SolverMeta(
                    status=SolverStatus.YIELD_UNDEFINED,
                    iterations=0,
                    residual=Decimal("0"),
                    used_fallback=False,
                ),
                path=PricingPath.REFERENCE,
            )

        if quote.basis == QuoteBasis.YIELD:
            one_plus = Decimal("1") + quote.value / Decimal(eff_freq)
            if one_plus <= 0:
                raise SolverError(
                    "Yield outside domain (1 + y/f <= 0)",
                    isin=ts.isin,
                    context={"y": str(quote.value)},
                )
            if abs(one_plus.ln()) > Decimal(str(cfg.x_abs_max)):
                raise SolverError(
                    "Yield magnitude exceeds x_abs_max",
                    isin=ts.isin,
                    context={"y": str(quote.value), "x_abs_max": str(cfg.x_abs_max)},
                )
            try:
                dirty_raw = dirty_from_yield(view, quote.value, ts.freq)
            except ArithmeticError as exc:
                raise PrecisionError(
                    f"Decimal arithmetic error pricing {ts.isin}: {exc}",
                    isin=ts.isin,
                ) from None
            dirty_g = to_grid(dirty_raw, cfg.output_grid)
            clean_g = dirty_g - accrued_g
            rm = risk_measures(view, quote.value, ts.freq)
            return PricingResult(
                isin=ts.isin,
                ytm=quote.value,
                clean=clean_g,
                accrued=accrued_g,
                dirty=dirty_g,
                macaulay=rm.macaulay,
                modified=rm.modified,
                convexity=rm.convexity,
                dv01=rm.dv01,
                solver=SolverMeta(
                    status=SolverStatus.QUOTED,
                    iterations=0,
                    residual=Decimal("0"),
                    used_fallback=False,
                ),
                path=PricingPath.REFERENCE,
            )

        if quote.basis == QuoteBasis.CLEAN:
            clean_g = to_grid(quote.value, cfg.output_grid)
            dirty_g = clean_g + accrued_g
            target = dirty_g
        elif quote.basis == QuoteBasis.DIRTY:
            dirty_g = to_grid(quote.value, cfg.output_grid)
            clean_g = dirty_g - accrued_g
            target = dirty_g
        elif quote.basis == QuoteBasis.Z_SPREAD:
            if curve is None or settle_date is None:
                raise DataContractError(
                    "Z_SPREAD pricing requires curve and settle_date",
                    isin=ts.isin,
                )
            times = [
                Decimal(max(0, (cf.pay_date_adj - settle_date).days)) / Decimal(365)
                for cf in view.flows
            ]
            dirty_raw = dirty_from_curve(view, curve, times, quote.value)
            dirty_g = to_grid(dirty_raw, cfg.output_grid)
            clean_g = dirty_g - accrued_g
            target = dirty_raw
        else:
            raise DataContractError(f"Unsupported quote basis: {quote.basis}", isin=ts.isin)

        coupon_guess = view.flows[0].rate
        ytm, meta = solve_ytm(view, target, ts.freq, coupon_guess, cfg, isin=ts.isin)
        assert ytm is not None
        rm = risk_measures(view, ytm, ts.freq)
        return PricingResult(
            isin=ts.isin,
            ytm=ytm,
            clean=clean_g,
            accrued=accrued_g,
            dirty=dirty_g,
            macaulay=rm.macaulay,
            modified=rm.modified,
            convexity=rm.convexity,
            dv01=rm.dv01,
            solver=meta,
            path=PricingPath.REFERENCE,
        )
