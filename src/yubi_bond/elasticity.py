"""Decimal demand elasticity, market clearing, and yield-shock analysis."""

from __future__ import annotations

from decimal import Decimal

from yubi_bond.cashflows import SettlementView
from yubi_bond.config import EngineConfig
from yubi_bond.contracts.demand import DemandCurveParams
from yubi_bond.contracts.results import ElasticityResult, PricingResult, ShockResult
from yubi_bond.enums import DemandModel, ElasticityRegime
from yubi_bond.exceptions import ElasticityError, SolverError
from yubi_bond.ref.decimal_ctx import pricing_context, to_grid
from yubi_bond.ref.pricing import dirty_from_yield
from yubi_bond.ref.risk import risk_measures
from yubi_bond.ref.solver import solve_ytm

_SAT_LOG_BOUND = Decimal("700")


def _logistic_u(p: DemandCurveParams, y: Decimal) -> Decimal:
    assert p.beta is not None and p.q_max is not None
    return p.beta * (y - p.y0) - (p.q_max / p.q0 - Decimal("1")).ln()


def _log_quantity(p: DemandCurveParams, y: Decimal, price: Decimal, p0: Decimal) -> Decimal | None:
    if p.model == DemandModel.LOG_LINEAR:
        assert p.beta is not None
        return p.q0.ln() + p.beta * (y - p.y0)
    if p.model == DemandModel.LOGISTIC:
        assert p.beta is not None and p.q_max is not None
        if p.beta == 0:
            return p.q0.ln()
        u = _logistic_u(p, y)
        lqm = p.q_max.ln()
        if u > _SAT_LOG_BOUND:
            return lqm
        if u < -_SAT_LOG_BOUND:
            return lqm + u
        return lqm - (Decimal("1") + (-u).exp()).ln()
    if p.model == DemandModel.CONST_ELAST:
        assert p.eta is not None
        if price <= 0 or p0 <= 0:
            return None
        return p.q0.ln() - p.eta * (price / p0).ln()
    raise ElasticityError(f"Unsupported demand model: {p.model}", isin=p.isin)


def quantity(p: DemandCurveParams, y: Decimal, price: Decimal, p0: Decimal) -> Decimal | None:
    """Evaluate demand Q_d(y, P) in Decimal; returns None when saturated (|ln Q| > 700)."""
    with pricing_context(50):
        ln_q = _log_quantity(p, y, price, p0)
        if ln_q is None or abs(ln_q) > _SAT_LOG_BOUND:
            return None
        return ln_q.exp()


def point_elasticity(
    p: DemandCurveParams,
    y: Decimal,
    modified: Decimal,
) -> Decimal | None:
    """Compute dirty-price point elasticity eps_d = -(dlnQ/dy) / D_mod <= 0."""
    with pricing_context(50):
        if p.model == DemandModel.CONST_ELAST:
            assert p.eta is not None
            return -p.eta
        if p.model == DemandModel.LOG_LINEAR:
            assert p.beta is not None
            if p.beta == 0:
                return Decimal("0")
            if modified == 0:
                return None
            return -p.beta / modified
        if p.model == DemandModel.LOGISTIC:
            assert p.beta is not None and p.q_max is not None
            if p.beta == 0:
                return Decimal("0")
            if modified == 0:
                return None
            u = _logistic_u(p, y)
            if u > _SAT_LOG_BOUND:
                q_ratio = Decimal("1")
            elif u < -_SAT_LOG_BOUND:
                q_ratio = Decimal("0")
            else:
                q_ratio = Decimal("1") / (Decimal("1") + (-u).exp())
            return -p.beta * (Decimal("1") - q_ratio) / modified
        raise ElasticityError(f"Unsupported demand model: {p.model}", isin=p.isin)


def arc_elasticity(q1: Decimal, q2: Decimal, p1: Decimal, p2: Decimal) -> Decimal | None:
    """Compute midpoint arc elasticity; returns None if relative price move < 1e-10."""
    with pricing_context(50):
        p_mid = (p1 + p2) / Decimal("2")
        q_mid = (q1 + q2) / Decimal("2")
        if p_mid == 0 or q_mid == 0:
            return None
        dp_rel = (p2 - p1) / p_mid
        if abs(dp_rel) < Decimal("1E-10"):
            return None
        dq_rel = (q2 - q1) / q_mid
        return dq_rel / dp_rel


def _classify_regime(eps: Decimal | None) -> ElasticityRegime:
    if eps is None:
        return ElasticityRegime.SATURATED
    if eps == 0:
        return ElasticityRegime.PERFECTLY_INELASTIC
    if abs(eps + Decimal("1")) <= Decimal("1E-12"):
        return ElasticityRegime.UNIT
    if eps < Decimal("-1"):
        return ElasticityRegime.ELASTIC
    return ElasticityRegime.INELASTIC


def clear_market(
    p: DemandCurveParams,
    view: SettlementView,
    freq: int,
    cfg: EngineConfig,
) -> tuple[Decimal | None, Decimal | None, ElasticityRegime, str | None]:
    """Solve clearing yield y* and dirty price P* at fixed supply_qty."""
    with pricing_context(cfg.decimal_prec):
        if not view.flows:
            return None, None, ElasticityRegime.NO_CLEARING, "matured"
        if all(tau_i == 0 for tau_i in view.tau):
            return None, None, ElasticityRegime.NO_CLEARING, "zero_duration_tau_zero"

        eff_freq = Decimal(freq if freq > 0 else 1)
        x_max = Decimal(str(cfg.x_abs_max))

        if p.order_book:
            bids = sorted(p.order_book, key=lambda b: b.yield_)
            cum = Decimal("0")
            y_star: Decimal | None = None
            for bid in bids:
                cum += bid.qty
                if cum >= p.supply_qty:
                    y_star = bid.yield_
                    break
            if y_star is None:
                return None, None, ElasticityRegime.NO_CLEARING, "order_book_undersubscribed"
            one_plus = Decimal("1") + y_star / eff_freq
            if one_plus <= 0 or abs(one_plus.ln()) > x_max:
                return None, None, ElasticityRegime.NO_CLEARING, "clearing_yield_out_of_domain"
            p_star = dirty_from_yield(view, y_star, freq)
            rm = risk_measures(view, y_star, freq)
            eps = point_elasticity(p, y_star, rm.modified)
            return y_star, p_star, _classify_regime(eps), None

        if p.model == DemandModel.LOG_LINEAR:
            assert p.beta is not None
            if p.beta == 0:
                reason = (
                    "perfectly_inelastic_unique"
                    if p.supply_qty == p.q0
                    else "perfectly_inelastic_no_clearing"
                )
                return None, None, ElasticityRegime.PERFECTLY_INELASTIC, reason
            y_star = p.y0 + (p.supply_qty / p.q0).ln() / p.beta
        elif p.model == DemandModel.LOGISTIC:
            assert p.beta is not None and p.q_max is not None
            if p.beta == 0:
                reason = (
                    "perfectly_inelastic_unique"
                    if p.supply_qty == p.q0
                    else "perfectly_inelastic_no_clearing"
                )
                return None, None, ElasticityRegime.PERFECTLY_INELASTIC, reason
            if p.supply_qty >= p.q_max:
                return None, None, ElasticityRegime.NO_CLEARING, "supply_exceeds_q_max"
            ym = p.y0 + (p.q_max / p.q0 - Decimal("1")).ln() / p.beta
            y_star = ym - (p.q_max / p.supply_qty - Decimal("1")).ln() / p.beta
        elif p.model == DemandModel.CONST_ELAST:
            assert p.eta is not None
            if p.eta == 0:
                reason = (
                    "perfectly_inelastic_unique"
                    if p.supply_qty == p.q0
                    else "perfectly_inelastic_no_clearing"
                )
                return None, None, ElasticityRegime.PERFECTLY_INELASTIC, reason
            one_plus_0 = Decimal("1") + p.y0 / eff_freq
            if one_plus_0 <= 0 or abs(one_plus_0.ln()) > x_max:
                return None, None, ElasticityRegime.NO_CLEARING, "reference_yield_out_of_domain"
            p0 = dirty_from_yield(view, p.y0, freq)
            ln_p_star = p0.ln() - (p.supply_qty / p.q0).ln() / p.eta
            if abs(ln_p_star) > _SAT_LOG_BOUND:
                return None, None, ElasticityRegime.NO_CLEARING, "clearing_price_overflow"
            p_star = ln_p_star.exp()
            try:
                y_sol, _ = solve_ytm(view, p_star, freq, p.y0, cfg, isin=p.isin)
            except SolverError:
                return None, None, ElasticityRegime.NO_CLEARING, "clearing_price_out_of_bracket"
            if y_sol is None:
                return None, None, ElasticityRegime.NO_CLEARING, "clearing_yield_undefined"
            return y_sol, p_star, _classify_regime(-p.eta), None
        else:
            raise ElasticityError(f"Unsupported demand model: {p.model}", isin=p.isin)

        one_plus = Decimal("1") + y_star / eff_freq
        if one_plus <= 0 or abs(one_plus.ln()) > x_max:
            return None, None, ElasticityRegime.NO_CLEARING, "clearing_yield_out_of_domain"
        p_star = dirty_from_yield(view, y_star, freq)
        rm = risk_measures(view, y_star, freq)
        eps = point_elasticity(p, y_star, rm.modified)
        return y_star, p_star, _classify_regime(eps), None


def analyze(
    p: DemandCurveParams,
    view: SettlementView,
    base: PricingResult,
    freq: int,
    cfg: EngineConfig,
) -> ElasticityResult:
    """Run full elasticity, market-clearing, and shock-grid analysis in Decimal."""
    with pricing_context(cfg.decimal_prec):
        if not view.flows:
            return ElasticityResult(
                isin=p.isin,
                point=None,
                arc=None,
                proceeds=None,
                regime=ElasticityRegime.NO_CLEARING,
                clearing_y=None,
                clearing_p=None,
                shocks=(),
                reason="matured",
            )
        if base.ytm is None or base.modified is None or base.convexity is None or base.modified == 0:
            pt_zero = point_elasticity(p, Decimal("0"), Decimal("0"))
            proc_zero = (Decimal("1") + pt_zero) if pt_zero is not None else None
            return ElasticityResult(
                isin=p.isin,
                point=pt_zero,
                arc=pt_zero,
                proceeds=proc_zero,
                regime=ElasticityRegime.PERFECTLY_INELASTIC,
                clearing_y=None,
                clearing_p=None,
                shocks=(),
                reason="zero_duration_tau_zero",
            )

        eff_freq = Decimal(freq if freq > 0 else 1)
        x_max = Decimal(str(cfg.x_abs_max))
        one_plus_0 = Decimal("1") + p.y0 / eff_freq
        if one_plus_0 <= 0 or abs(one_plus_0.ln()) > x_max:
            raise ElasticityError(
                "Demand reference yield y0 outside valid domain",
                isin=p.isin,
                context={"y0": str(p.y0)},
            )

        y_base = base.ytm
        p_base = dirty_from_yield(view, y_base, freq)
        p0 = dirty_from_yield(view, p.y0, freq)
        q_base = quantity(p, y_base, p_base, p0)
        pt = point_elasticity(p, y_base, base.modified)

        # Midpoint arc elasticity over a tiny +1 bp reference step (falls back to point if too small)
        dy_arc = Decimal("1E-4")
        arc: Decimal | None = pt
        if Decimal("1") + (y_base + dy_arc) / eff_freq > 0 and q_base is not None:
            p_arc = dirty_from_yield(view, y_base + dy_arc, freq)
            q_arc = quantity(p, y_base + dy_arc, p_arc, p0)
            if q_arc is not None:
                arc_val = arc_elasticity(q_base, q_arc, p_base, p_arc)
                if arc_val is not None:
                    arc = arc_val

        proceeds = (Decimal("1") + pt) if pt is not None else None

        shock_bps = p.shocks if p.shocks else tuple(Decimal(s) for s in cfg.shocks_bp)
        shock_results: list[ShockResult] = []
        for s_bp in shock_bps:
            dy = s_bp * Decimal("1E-4")
            y_sh = y_base + dy
            one_plus_sh = Decimal("1") + y_sh / eff_freq
            if one_plus_sh <= 0 or abs(one_plus_sh.ln()) > x_max:
                raise ElasticityError(
                    "Shocked yield outside valid domain",
                    isin=p.isin,
                    context={"shock_bp": str(s_bp), "y": str(y_sh)},
                )
            p_sh = dirty_from_yield(view, y_sh, freq)
            dp_first = -base.modified * p_base * dy
            dp_second = dp_first + Decimal("0.5") * base.convexity * p_base * dy * dy
            q_sh = quantity(p, y_sh, p_sh, p0)
            shock_results.append(
                ShockResult(
                    shock_bp=s_bp,
                    y=y_sh,
                    price=to_grid(p_sh, cfg.output_grid),
                    dp_first=dp_first,
                    dp_second=dp_second,
                    qty=q_sh,
                )
            )

        clr_y, clr_p, clr_regime, clr_reason = clear_market(p, view, freq, cfg)
        if q_base is None:
            regime = ElasticityRegime.SATURATED
            reason: str | None = "demand_saturated"
        elif clr_regime in (ElasticityRegime.NO_CLEARING, ElasticityRegime.PERFECTLY_INELASTIC):
            regime = clr_regime
            reason = clr_reason
        else:
            regime = _classify_regime(pt)
            reason = clr_reason

        clr_p_grid = to_grid(clr_p, cfg.output_grid) if clr_p is not None else None
        return ElasticityResult(
            isin=p.isin,
            point=pt,
            arc=arc,
            proceeds=proceeds,
            regime=regime,
            clearing_y=clr_y,
            clearing_p=clr_p_grid,
            shocks=tuple(shock_results),
            reason=reason,
        )
