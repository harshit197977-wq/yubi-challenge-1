"""Cash flow generation and settlement view calculation."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from yubi_bond.contracts.results import CashFlow
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.daycount import period_fraction, year_fraction
from yubi_bond.enums import CouponType
from yubi_bond.exceptions import ScheduleError
from yubi_bond.ref.decimal_ctx import pricing_context
from yubi_bond.schedule import Period


def rate_on(ts: BondTermSheet, d: date) -> Decimal:
    """Return the active annual coupon rate on date d."""
    if ts.coupon_type == CouponType.ZERO:
        return Decimal("0")
    if ts.coupon_type == CouponType.FIXED:
        return ts.rate
    starts = [step.start for step in ts.steps]
    idx = bisect_right(starts, d) - 1
    if idx < 0:
        return ts.rate
    return ts.steps[idx].rate


def _step_subinterval_accrual(
    ts: BondTermSheet,
    start: date,
    end: date,
    quasi: tuple[tuple[date, date], ...],
    eff_freq: int,
) -> Decimal:
    """Integrate rate * alpha over [start, end], splitting at any interior step dates."""
    if start >= end or ts.coupon_type == CouponType.ZERO:
        return Decimal("0")
    if ts.coupon_type == CouponType.FIXED:
        alpha = year_fraction(
            start,
            end,
            ts.day_count,
            freq=eff_freq,
            quasi=quasi,
            eom=ts.eom,
            maturity=ts.maturity,
        )
        return ts.rate * alpha

    cuts = [start]
    for step in ts.steps:
        if start < step.start < end:
            cuts.append(step.start)
    cuts.append(end)

    acc = Decimal("0")
    for i in range(len(cuts) - 1):
        a, b = cuts[i], cuts[i + 1]
        alpha_sub = year_fraction(
            a,
            b,
            ts.day_count,
            freq=eff_freq,
            quasi=quasi,
            eom=ts.eom,
            maturity=ts.maturity,
        )
        acc += rate_on(ts, a) * alpha_sub
    return acc


def build_cashflows(ts: BondTermSheet, periods: Sequence[Period]) -> tuple[CashFlow, ...]:
    """Generate all scheduled cash flows under the 50-digit Decimal context."""
    if not periods:
        raise ScheduleError("Schedule cannot be empty", isin=ts.isin)

    eff_freq = ts.freq if ts.freq > 0 else 1
    period_ends = {p.accrual_end for p in periods}
    amort_by_date: dict[date, Decimal] = {}
    for step in ts.amort:
        if step.date not in period_ends:
            raise ScheduleError(
                "Amortisation date must match a coupon period end",
                isin=ts.isin,
                context={"amort_date": step.date.isoformat()},
            )
        amort_by_date[step.date] = step.pct_of_face

    with pricing_context(50):
        outstanding = ts.face
        flows: list[CashFlow] = []
        n_periods = len(periods)

        for idx, p in enumerate(periods):
            pf = period_fraction(
                p.accrual_start,
                p.accrual_end,
                ts.day_count,
                freq=eff_freq,
                quasi=p.quasi,
                eom=ts.eom,
                maturity=ts.maturity,
            )
            alpha = year_fraction(
                p.accrual_start,
                p.accrual_end,
                ts.day_count,
                freq=eff_freq,
                quasi=p.quasi,
                eom=ts.eom,
                maturity=ts.maturity,
            )
            rate = rate_on(ts, p.accrual_start)
            if ts.coupon_type == CouponType.ZERO:
                coupon = Decimal("0")
            else:
                acc_rate_alpha = _step_subinterval_accrual(
                    ts, p.accrual_start, p.accrual_end, p.quasi, eff_freq
                )
                coupon = outstanding * acc_rate_alpha

            amort_pct = amort_by_date.get(p.accrual_end, Decimal("0"))
            amort_principal = ts.face * amort_pct / Decimal("100")
            principal = amort_principal
            if idx == n_periods - 1:
                remaining = outstanding - amort_principal
                if remaining < 0:
                    raise ScheduleError(
                        "Amortisation exceeds outstanding notional",
                        isin=ts.isin,
                        context={"outstanding": str(outstanding), "amort": str(amort_principal)},
                    )
                principal = amort_principal + remaining * ts.redemption / Decimal("100")

            total = coupon + principal
            if coupon < 0 or principal < 0 or total < 0:
                raise ScheduleError(
                    "Negative cash flow encountered",
                    isin=ts.isin,
                    context={"period": str(idx)},
                )

            flows.append(
                CashFlow(
                    index=idx,
                    accrual_start=p.accrual_start,
                    accrual_end=p.accrual_end,
                    pay_date_adj=p.payment_date,
                    notional_outstanding=outstanding,
                    rate=rate,
                    pf=pf,
                    alpha=alpha,
                    coupon=coupon,
                    principal=principal,
                    total=total,
                    is_stub=p.is_stub,
                )
            )
            outstanding -= amort_principal

        return tuple(flows)


@dataclass(frozen=True, slots=True)
class SettlementView:
    flows: tuple[CashFlow, ...]
    tau: tuple[Decimal, ...]
    accrued: Decimal
    ex_div: bool


def settlement_view(
    ts: BondTermSheet,
    flows: Sequence[CashFlow],
    periods: Sequence[Period],
    settle: date,
) -> SettlementView:
    """Slice remaining cash flows, compute discounting exponents tau and accrued interest."""
    if settle < ts.issue or settle > ts.maturity:
        raise ScheduleError(
            "Settlement date outside [issue, maturity]",
            isin=ts.isin,
            context={"settle": settle.isoformat()},
        )
    if settle == ts.maturity:
        return SettlementView(flows=(), tau=(), accrued=Decimal("0"), ex_div=False)

    eff_freq = ts.freq if ts.freq > 0 else 1

    with pricing_context(50):
        rem_indices = [i for i, cf in enumerate(flows) if cf.accrual_end > settle]
        if not rem_indices:
            return SettlementView(flows=(), tau=(), accrued=Decimal("0"), ex_div=False)

        cur_idx = rem_indices[0]
        cur_p = periods[cur_idx]
        cur_cf = flows[cur_idx]

        ex_div = cur_p.ex_date is not None and cur_p.ex_date <= settle < cur_p.accrual_end

        w = period_fraction(
            settle,
            cur_p.accrual_end,
            ts.day_count,
            freq=eff_freq,
            quasi=cur_p.quasi,
            eom=ts.eom,
            maturity=ts.maturity,
        )
        taus: list[Decimal] = [w]
        for idx in rem_indices[1:]:
            taus.append(taus[-1] + flows[idx].pf)

        if settle == ts.issue or settle == cur_p.accrual_start or ts.coupon_type == CouponType.ZERO:
            accrued_to_date = Decimal("0")
        else:
            acc_rate_alpha = _step_subinterval_accrual(
                ts, cur_p.accrual_start, settle, cur_p.quasi, eff_freq
            )
            accrued_to_date = Decimal("100") * acc_rate_alpha

        rem_flows: list[CashFlow] = []
        if ex_div:
            full_cpn_per_100 = cur_cf.coupon * Decimal("100") / cur_cf.notional_outstanding
            accrued = accrued_to_date - full_cpn_per_100
            rem_flows.append(
                CashFlow(
                    index=cur_cf.index,
                    accrual_start=cur_cf.accrual_start,
                    accrual_end=cur_cf.accrual_end,
                    pay_date_adj=cur_cf.pay_date_adj,
                    notional_outstanding=cur_cf.notional_outstanding,
                    rate=cur_cf.rate,
                    pf=cur_cf.pf,
                    alpha=cur_cf.alpha,
                    coupon=Decimal("0"),
                    principal=cur_cf.principal,
                    total=cur_cf.principal,
                    is_stub=cur_cf.is_stub,
                )
            )
        else:
            accrued = accrued_to_date
            rem_flows.append(cur_cf)

        for idx in rem_indices[1:]:
            rem_flows.append(flows[idx])

        return SettlementView(
            flows=tuple(rem_flows),
            tau=tuple(taus),
            accrued=accrued,
            ex_div=ex_div,
        )
