"""Decimal reference YTM solver (safeguarded Newton-Raphson + Brent fallback)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING

from yubi_bond.config import EngineConfig

if TYPE_CHECKING:
    from yubi_bond.cashflows import SettlementView
from yubi_bond.contracts.results import SolverMeta
from yubi_bond.enums import SolverStatus
from yubi_bond.exceptions import SolverError
from yubi_bond.ref.decimal_ctx import pricing_context


def brent(
    g: Callable[[Decimal], Decimal],
    a: Decimal,
    b: Decimal,
    cfg: EngineConfig,
    *,
    isin: str | None = None,
) -> tuple[Decimal, int]:
    """Safeguarded Brent-Dekker root finder on [a, b] in the active Decimal context."""
    fa = g(a)
    fb = g(b)
    if fa == 0:
        return a, 0
    if fb == 0:
        return b, 0
    if (fa > 0 and fb > 0) or (fa < 0 and fb < 0):
        raise SolverError(
            "Brent bracket does not straddle zero",
            isin=isin,
            context={"a": str(a), "b": str(b), "fa": str(fa), "fb": str(fb)},
        )

    c = a
    fc = fa
    d = b - a
    e = d
    xtol = Decimal("1E-42")
    ftol = cfg.ytm_ftol_decimal

    for it in range(1, cfg.brent_max_iter + 1):
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c = a
            fc = fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = Decimal("2") * Decimal("1E-48") * abs(b) + Decimal("0.5") * xtol * max(
            Decimal("1"), abs(b)
        )
        xm = Decimal("0.5") * (c - b)
        if abs(xm) <= tol1 or abs(fb) <= ftol:
            return b, it

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = Decimal("2") * xm * s
                q = Decimal("1") - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (
                    Decimal("2") * xm * q * (q - r) - (b - a) * (r - Decimal("1"))
                )
                q = (q - Decimal("1")) * (r - Decimal("1")) * (s - Decimal("1"))
            if p > 0:
                q = -q
            p = abs(p)
            min1 = Decimal("3") * xm * q - abs(tol1 * q)
            min2 = abs(e * q)
            if Decimal("2") * p < (min1 if min1 < min2 else min2):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a = b
        fa = fb
        if abs(d) > tol1:
            b = b + d
        else:
            b = b + (tol1 if xm >= 0 else -tol1)
        fb = g(b)

    raise SolverError(
        "Brent solver exceeded maximum iterations",
        isin=isin,
        context={"max_iter": str(cfg.brent_max_iter), "b": str(b), "fb": str(fb)},
    )


def solve_x(
    cf: Sequence[Decimal],
    t: Sequence[Decimal],
    target: Decimal,
    x0: Decimal,
    cfg: EngineConfig,
    *,
    isin: str | None = None,
) -> tuple[Decimal, SolverMeta]:
    """Solve sum(cf_i * exp(-t_i * x)) == target for x = ln(1 + y/f)."""
    if target <= 0:
        raise SolverError(
            "Target dirty price must be strictly positive",
            isin=isin,
            context={"target": str(target)},
        )

    pos_cf: list[Decimal] = []
    pos_t: list[Decimal] = []
    for c, tau_i in zip(cf, t):
        if c > 0:
            pos_cf.append(c)
            pos_t.append(tau_i)

    if not pos_cf:
        raise SolverError("No positive cash flows to solve YTM", isin=isin)

    if all(tau_i == 0 for tau_i in pos_t):
        return (
            Decimal("0"),
            SolverMeta(
                status=SolverStatus.YIELD_UNDEFINED,
                iterations=0,
                residual=Decimal("0"),
                used_fallback=False,
            ),
        )

    log_ratios = [(c / target).ln() for c in pos_cf]
    x_max = Decimal(str(cfg.x_abs_max))
    ftol = min(cfg.ytm_ftol_decimal, cfg.ytm_ftol_decimal / max(Decimal("1"), target))
    xtol = Decimal("1E-42")

    def eval_g_dg(xv: Decimal) -> tuple[Decimal, Decimal]:
        terms = [lr - tau_i * xv for lr, tau_i in zip(log_ratios, pos_t)]
        m = max(terms)
        exps = [(term - m).exp() for term in terms]
        s = sum(exps)
        g_val = m + s.ln()
        dg_val = -sum(e * tau_i for e, tau_i in zip(exps, pos_t)) / s
        return g_val, dg_val

    def eval_g(xv: Decimal) -> Decimal:
        return eval_g_dg(xv)[0]

    x = min(max(x0, -x_max), x_max)
    lo: Decimal | None = None
    hi: Decimal | None = None
    prev_abs_g: Decimal | None = None
    stall_count = 0
    newton_iters = 0
    need_brent = False

    for it in range(cfg.newton_max_iter):
        g_val, dg_val = eval_g_dg(x)
        abs_g = abs(g_val)
        if g_val > 0:
            if lo is None or x > lo:
                lo = x
        elif g_val < 0:
            if hi is None or x < hi:
                hi = x
        else:
            return (
                x,
                SolverMeta(
                    status=SolverStatus.CONVERGED_NEWTON,
                    iterations=it,
                    residual=Decimal("0"),
                    used_fallback=False,
                ),
            )

        if abs_g <= ftol:
            return (
                x,
                SolverMeta(
                    status=SolverStatus.CONVERGED_NEWTON,
                    iterations=it,
                    residual=abs_g,
                    used_fallback=False,
                ),
            )

        if prev_abs_g is not None and abs_g > Decimal("0.5") * prev_abs_g:
            stall_count += 1
        else:
            stall_count = 0
        prev_abs_g = abs_g

        if stall_count >= 3 or dg_val == 0:
            need_brent = True
            break

        dx = -g_val / dg_val
        if abs(dx) <= xtol * max(Decimal("1"), abs(x)):
            x_cand = min(max(x + dx, -x_max), x_max)
            g_cand = abs(eval_g(x_cand))
            if g_cand <= cfg.ytm_ftol_decimal:
                return (
                    x_cand,
                    SolverMeta(
                        status=SolverStatus.CONVERGED_NEWTON,
                        iterations=it + 1,
                        residual=g_cand,
                        used_fallback=False,
                    ),
                )

        x_next = x + dx
        if abs(x_next) > x_max:
            need_brent = True
            break
        if lo is not None and x_next <= lo:
            need_brent = True
            break
        if hi is not None and x_next >= hi:
            need_brent = True
            break

        x = x_next
        newton_iters = it + 1
    else:
        need_brent = True

    if not need_brent:
        need_brent = True

    # Bracket expansion before Brent fallback
    step = Decimal("1")
    for _ in range(cfg.bracket_max_expand):
        if lo is not None and hi is not None:
            break
        if lo is None:
            cand_lo = max(-x_max, x - step)
            if eval_g(cand_lo) >= 0:
                lo = cand_lo
            elif cand_lo == -x_max:
                break
        if hi is None:
            cand_hi = min(x_max, x + step)
            if eval_g(cand_hi) <= 0:
                hi = cand_hi
            elif cand_hi == x_max:
                break
        step *= Decimal("2")

    if lo is None:
        g_min = eval_g(-x_max)
        if g_min >= 0:
            lo = -x_max
    if hi is None:
        g_max = eval_g(x_max)
        if g_max <= 0:
            hi = x_max

    if lo is None or hi is None:
        raise SolverError(
            "Target price is outside solver bracket [-x_abs_max, x_abs_max]",
            isin=isin,
            context={"target": str(target), "x_abs_max": str(x_max)},
        )

    x_root, brent_iters = brent(eval_g, lo, hi, cfg, isin=isin)
    res = abs(eval_g(x_root))
    return (
        x_root,
        SolverMeta(
            status=SolverStatus.CONVERGED_BRENT,
            iterations=newton_iters + brent_iters,
            residual=res,
            used_fallback=True,
        ),
    )


def solve_ytm(
    view: SettlementView,
    target_dirty: Decimal,
    freq: int,
    coupon_guess: Decimal,
    cfg: EngineConfig,
    *,
    isin: str | None = None,
) -> tuple[Decimal | None, SolverMeta]:
    """Solve annualized periodic yield y from target dirty price per 100 notional."""
    with pricing_context(cfg.decimal_prec):
        if not view.flows:
            return (
                None,
                SolverMeta(
                    status=SolverStatus.MATURED,
                    iterations=0,
                    residual=Decimal("0"),
                    used_fallback=False,
                ),
            )
        if all(tau_i == 0 for tau_i in view.tau):
            return (
                None,
                SolverMeta(
                    status=SolverStatus.YIELD_UNDEFINED,
                    iterations=0,
                    residual=Decimal("0"),
                    used_fallback=False,
                ),
            )
        eff_freq = Decimal(freq if freq > 0 else 1)
        n_s = view.flows[0].notional_outstanding
        scale = Decimal("100") / n_s
        cf_100 = [cf.total * scale for cf in view.flows]
        one_plus_guess = Decimal("1") + coupon_guess / eff_freq
        x0 = one_plus_guess.ln() if one_plus_guess > 0 else Decimal("0")
        x_sol, meta = solve_x(cf_100, view.tau, target_dirty, x0, cfg, isin=isin)
        y_sol = eff_freq * (x_sol.exp() - Decimal("1"))
        # Compute exact price residual at y_sol
        x_chk = (Decimal("1") + y_sol / eff_freq).ln()
        p_chk = sum(c * (-tau_i * x_chk).exp() for c, tau_i in zip(cf_100, view.tau))
        price_res = abs(p_chk - target_dirty)
        return (
            y_sol,
            SolverMeta(
                status=meta.status,
                iterations=meta.iterations,
                residual=price_res,
                used_fallback=meta.used_fallback,
            ),
        )
