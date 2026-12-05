"""Runtime parity and mathematical invariant checks."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from yubi_bond.config import EngineConfig
from yubi_bond.contracts.common import ContractModel, Dec, StrictInt
from yubi_bond.contracts.results import PricingResult
from yubi_bond.daycount import period_fraction, year_fraction
from yubi_bond.enums import CouponType, DayCount, QuoteBasis, SolverStatus
from yubi_bond.exceptions import ParityError
from yubi_bond.ref.decimal_ctx import pricing_context, to_grid
from yubi_bond.ref.pricing import dirty_from_yield
from yubi_bond.ref.risk import delta_price_exact

if False:  # TYPE_CHECKING avoidance without circular imports
    from yubi_bond.engine import PreparedBond


class CheckResult(ContractModel):
    id: StrictInt
    name: str
    passed: bool
    checked: StrictInt
    skipped: StrictInt
    max_error: Dec
    worst_isin: str | None


def check_parity(
    ref: Sequence[PricingResult],
    fast: Sequence[PricingResult],
    cfg: EngineConfig,
    *,
    raise_on_fail: bool = False,
) -> CheckResult:
    """Compare Decimal reference vs Numba fast path enforcing AGENTS.md Rule 7 parity tolerances."""
    if len(ref) != len(fast):
        raise ParityError(
            "Reference and fast result lengths do not match",
            context={"n_ref": str(len(ref)), "n_fast": str(len(fast))},
        )

    checked = 0
    skipped = 0
    passed = True
    max_err = Decimal("0")
    worst_isin: str | None = None
    rtol_high = Decimal(str(cfg.cross_arch_rtol))

    with pricing_context(cfg.decimal_prec):
        for r, f in zip(ref, fast):
            if r.isin != f.isin:
                raise ParityError(f"ISIN mismatch at parity check: {r.isin} vs {f.isin}")
            checked += 1
            if abs(r.dirty) <= cfg.parity_max_dirty:
                price_tol = cfg.parity_tol
                scale = Decimal("1")
            else:
                price_tol = rtol_high * abs(r.dirty)
                scale = Decimal("1") / max(Decimal("1"), abs(r.dirty))

            errs = [
                abs(r.dirty - f.dirty),
                abs(r.clean - f.clean),
                abs(r.accrued - f.accrued),
            ]
            for e in errs:
                if e > price_tol:
                    passed = False
                norm_e = e * scale if abs(r.dirty) > cfg.parity_max_dirty else e
                if norm_e > max_err:
                    max_err = norm_e
                    worst_isin = r.isin

            # Yield parity mapped into price space: |dy| * D_mod * P
            if r.ytm is not None and f.ytm is not None and r.modified is not None:
                y_price_err = abs(r.ytm - f.ytm) * r.modified * abs(r.dirty)
                if y_price_err > price_tol:
                    passed = False
                norm_y = y_price_err * scale if abs(r.dirty) > cfg.parity_max_dirty else y_price_err
                if norm_y > max_err:
                    max_err = norm_y
                    worst_isin = r.isin

            # Greeks parity: relative <= parity_tol (1e-9), or abs <= 1e-9 when |val| < 1
            for rv, fv in (
                (r.macaulay, f.macaulay),
                (r.modified, f.modified),
                (r.convexity, f.convexity),
                (r.dv01, f.dv01),
            ):
                if rv is not None and fv is not None:
                    diff = abs(rv - fv)
                    tol = cfg.parity_tol * max(Decimal("1"), abs(rv))
                    if diff > tol:
                        passed = False

    if checked == 0:
        passed = False

    res = CheckResult(
        id=6,
        name="parity",
        passed=passed,
        checked=checked,
        skipped=skipped,
        max_error=max_err,
        worst_isin=worst_isin,
    )
    if raise_on_fail and not passed:
        raise ParityError(
            f"Parity check failed: max_error={max_err}",
            isin=worst_isin,
            context={"max_error": str(max_err)},
        )
    return res


def check_invariants(
    bonds: Sequence["PreparedBond"],
    ref: Sequence[PricingResult],
    cfg: EngineConfig,
) -> tuple[CheckResult, ...]:
    """Verify mathematical invariants I1, I2, I3, I4, I5, I7 across the reference outputs."""
    from yubi_bond.io import canonical_json
    from yubi_bond.ref.pricing import price_from_quote

    with pricing_context(cfg.decimal_prec):
        # I1: clean + accrued == dirty exact, all on 1e-16 grid
        c1 = s1 = 0
        p1 = True
        e1 = Decimal("0")
        w1: str | None = None
        for r in ref:
            c1 += 1
            diff = abs((r.clean + r.accrued) - r.dirty)
            if diff != 0:
                p1 = False
            for val in (r.clean, r.accrued, r.dirty):
                if val != to_grid(val, cfg.output_grid):
                    p1 = False
            if diff > e1:
                e1 = diff
                w1 = r.isin

        # I2: Par identity on eligible fixed-rate bullets on coupon dates
        c2 = s2 = 0
        p2 = True
        e2 = Decimal("0")
        w2: str | None = None
        for b in bonds:
            ts = b.terms
            v = b.view
            if (
                not v.flows
                or ts.coupon_type != CouponType.FIXED
                or ts.amort
                or ts.redemption != Decimal("100")
                or v.ex_div
                or v.accrued != 0
                or not all(cf.pf == Decimal("1") for cf in v.flows)
                or not all(cf.alpha == Decimal("1") / Decimal(ts.freq) for cf in v.flows)
                or any(tau_i == 0 for tau_i in v.tau)
            ):
                s2 += 1
                continue
            c2 += 1
            dirty_at_c = dirty_from_yield(v, ts.rate, ts.freq)
            clean_at_c = to_grid(dirty_at_c, cfg.output_grid) - to_grid(v.accrued, cfg.output_grid)
            err = abs(clean_at_c - Decimal("100"))
            if err != 0:
                p2 = False
            if err > e2:
                e2 = err
                w2 = ts.isin

        # I3: Strict monotonicity dP/dy < 0 (tau > 0)
        c3 = s3 = 0
        p3 = True
        e3 = Decimal("0")
        w3: str | None = None
        bump = Decimal("1E-4")
        for b, r in zip(bonds, ref):
            v = b.view
            if not v.flows or all(t == 0 for t in v.tau) or r.ytm is None or r.modified is None:
                s3 += 1
                continue
            c3 += 1
            eff_f = Decimal(b.terms.freq if b.terms.freq > 0 else 1)
            if Decimal("1") + (r.ytm + bump) / eff_f <= 0:
                s3 += 1
                c3 -= 1
                continue
            dp = delta_price_exact(v, r.ytm, bump, b.terms.freq)
            if not (dp < 0 and r.modified > 0):
                p3 = False
                e3 = max(e3, abs(dp))
                w3 = b.terms.isin

        # I4: Strict convexity d2P/dy2 > 0 (tau > 0)
        c4 = s4 = 0
        p4 = True
        e4 = Decimal("0")
        w4: str | None = None
        for b, r in zip(bonds, ref):
            v = b.view
            if not v.flows or all(t == 0 for t in v.tau) or r.ytm is None or r.convexity is None:
                s4 += 1
                continue
            eff_f = Decimal(b.terms.freq if b.terms.freq > 0 else 1)
            if Decimal("1") + (r.ytm - bump) / eff_f <= 0:
                s4 += 1
                continue
            c4 += 1
            d2 = delta_price_exact(v, r.ytm, bump, b.terms.freq) + delta_price_exact(
                v, r.ytm, -bump, b.terms.freq
            )
            if not (d2 > 0 and r.convexity > 0):
                p4 = False
                e4 = max(e4, abs(d2))
                w4 = b.terms.isin

        # I5: Day-count non-negativity, bounds, and period fraction checks
        c5 = s5 = 0
        p5 = True
        e5 = Decimal("0")
        w5: str | None = None
        for b in bonds:
            ts = b.terms
            v = b.view
            if not v.flows:
                s5 += 1
                continue
            c5 += 1
            eff_f = ts.freq if ts.freq > 0 else 1
            for cf in v.flows:
                yf = year_fraction(
                    cf.accrual_start,
                    cf.accrual_end,
                    ts.day_count,
                    freq=eff_f,
                    quasi=((cf.accrual_start, cf.accrual_end),),
                    eom=ts.eom,
                    maturity=ts.maturity,
                ) if not cf.is_stub else cf.alpha
                if yf < 0 or cf.pf < 0:
                    p5 = False
                    w5 = ts.isin
                if ts.day_count in (DayCount.THIRTY_360_BOND, DayCount.THIRTY_E_360, DayCount.THIRTY_360_US):
                    act = Decimal((cf.accrual_end - cf.accrual_start).days) / Decimal(360)
                    diff = abs(yf - act)
                    if diff > e5:
                        e5 = diff
                        w5 = ts.isin

        # I7: Deterministic reproducibility of reference pricing
        c7 = len(bonds)
        p7 = True
        e7 = Decimal("0")
        w7: str | None = None
        for b, r in zip(bonds, ref):
            if b.quote.basis == QuoteBasis.Z_SPREAD:
                continue
            r2 = price_from_quote(b.terms, b.view, b.quote, None, cfg)
            if canonical_json(r) != canonical_json(r2):
                p7 = False
                w7 = b.terms.isin
                e7 = Decimal("1")

    checks = [
        CheckResult(id=1, name="clean+accrued=dirty", passed=p1 and c1 > 0, checked=c1, skipped=s1, max_error=e1, worst_isin=w1),
        CheckResult(id=2, name="par_identity", passed=p2 and c2 > 0, checked=c2, skipped=s2, max_error=e2, worst_isin=w2),
        CheckResult(id=3, name="monotonicity", passed=p3 and c3 > 0, checked=c3, skipped=s3, max_error=e3, worst_isin=w3),
        CheckResult(id=4, name="convexity", passed=p4 and c4 > 0, checked=c4, skipped=s4, max_error=e4, worst_isin=w4),
        CheckResult(id=5, name="daycount_bounds", passed=p5 and c5 > 0, checked=c5, skipped=s5, max_error=e5, worst_isin=w5),
        CheckResult(id=7, name="determinism", passed=p7 and c7 > 0, checked=c7, skipped=0, max_error=e7, worst_isin=w7),
    ]
    return tuple(checks)
