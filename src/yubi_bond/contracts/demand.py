"""Demand curve, order-book bid, and shock data contracts."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, model_validator

from yubi_bond.contracts.common import ContractModel, Dec, NonNegDec, PosDec
from yubi_bond.enums import DemandModel
from yubi_bond.exceptions import DataContractError


class Bid(ContractModel):
    yield_: Dec
    qty: PosDec


class DemandCurveParams(ContractModel):
    isin: Annotated[str, Field(min_length=1)]
    model: DemandModel
    q0: PosDec
    y0: Dec
    beta: NonNegDec | None = None
    eta: NonNegDec | None = None
    q_max: PosDec | None = None
    supply_qty: PosDec
    order_book: tuple[Bid, ...] = ()
    shocks: tuple[Dec, ...] = ()

    @model_validator(mode="after")
    def _validate_demand(self) -> DemandCurveParams:
        if self.model == DemandModel.LOG_LINEAR:
            if self.beta is None:
                raise DataContractError(
                    "LOG_LINEAR demand requires beta",
                    isin=self.isin,
                    context={"field": "beta"},
                )
        elif self.model == DemandModel.LOGISTIC:
            if self.beta is None:
                raise DataContractError(
                    "LOGISTIC demand requires beta",
                    isin=self.isin,
                    context={"field": "beta"},
                )
            if self.q_max is None or self.q_max <= self.q0:
                raise DataContractError(
                    "LOGISTIC demand requires q_max > q0",
                    isin=self.isin,
                    context={"field": "q_max"},
                )
        elif self.model == DemandModel.CONST_ELAST:
            if self.eta is None:
                raise DataContractError(
                    "CONST_ELAST demand requires eta",
                    isin=self.isin,
                    context={"field": "eta"},
                )
        return self
