"""Market snapshot and bond quote data contracts."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from pydantic import Field, model_validator

from yubi_bond.contracts.common import ContractModel, Dec
from yubi_bond.contracts.curve import YieldCurve
from yubi_bond.contracts.demand import DemandCurveParams
from yubi_bond.enums import QuoteBasis
from yubi_bond.exceptions import DataContractError


class BondQuote(ContractModel):
    isin: Annotated[str, Field(min_length=1)]
    basis: QuoteBasis
    value: Dec


class MarketSnapshot(ContractModel):
    value_date: date
    quotes: tuple[BondQuote, ...]
    curve: YieldCurve
    demand: tuple[DemandCurveParams, ...] = ()

    @model_validator(mode="after")
    def _validate_snapshot(self) -> MarketSnapshot:
        if self.curve.as_of != self.value_date:
            raise DataContractError(
                "curve.as_of must equal market value_date",
                context={"field": "curve.as_of"},
            )
        seen_quotes: set[str] = set()
        for q in self.quotes:
            if q.isin in seen_quotes:
                raise DataContractError(
                    f"duplicate quote for ISIN {q.isin}",
                    isin=q.isin,
                    context={"field": "quotes"},
                )
            seen_quotes.add(q.isin)
        seen_demand: set[str] = set()
        for d in self.demand:
            if d.isin in seen_demand:
                raise DataContractError(
                    f"duplicate demand params for ISIN {d.isin}",
                    isin=d.isin,
                    context={"field": "demand"},
                )
            seen_demand.add(d.isin)
        return self
