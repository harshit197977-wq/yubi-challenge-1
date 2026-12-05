"""Cash flow, pricing, solver, and elasticity result contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from yubi_bond.contracts.common import ContractModel, Dec, StrictInt
from yubi_bond.enums import ElasticityRegime, PricingPath, SolverStatus


@dataclass(frozen=True, slots=True)
class CashFlow:
    index: int
    accrual_start: date
    accrual_end: date
    pay_date_adj: date
    notional_outstanding: Decimal
    rate: Decimal
    pf: Decimal
    alpha: Decimal
    coupon: Decimal
    principal: Decimal
    total: Decimal
    is_stub: bool


class SolverMeta(ContractModel):
    status: SolverStatus
    iterations: StrictInt
    residual: Dec
    used_fallback: bool


class PricingResult(ContractModel):
    isin: str
    ytm: Dec | None
    clean: Dec
    accrued: Dec
    dirty: Dec
    macaulay: Dec | None
    modified: Dec | None
    convexity: Dec | None
    dv01: Dec | None
    solver: SolverMeta
    path: PricingPath


class ShockResult(ContractModel):
    shock_bp: Dec
    y: Dec
    price: Dec
    dp_first: Dec
    dp_second: Dec
    qty: Dec | None


class ElasticityResult(ContractModel):
    isin: str
    point: Dec | None
    arc: Dec | None
    proceeds: Dec | None
    regime: ElasticityRegime
    clearing_y: Dec | None
    clearing_p: Dec | None
    shocks: tuple[ShockResult, ...]
    reason: str | None
