"""Yield curve data contract."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from pydantic import Field, model_validator

from yubi_bond.contracts.common import ContractModel, Dec, PosDec
from yubi_bond.enums import Interpolation
from yubi_bond.exceptions import DataContractError


class YieldCurve(ContractModel):
    as_of: date
    pillars_t: Annotated[tuple[PosDec, ...], Field(min_length=1)]
    zero_rates: tuple[Dec, ...] | None = None
    discount_factors: tuple[PosDec, ...] | None = None
    interpolation: Interpolation = Interpolation.LOG_LINEAR_DF

    @model_validator(mode="after")
    def _validate_curve(self) -> YieldCurve:
        for idx in range(1, len(self.pillars_t)):
            if self.pillars_t[idx] <= self.pillars_t[idx - 1]:
                raise DataContractError(
                    "pillars_t must be strictly increasing",
                    context={"field": f"pillars_t.{idx}"},
                )
        has_zero = self.zero_rates is not None
        has_df = self.discount_factors is not None
        if has_zero == has_df:
            raise DataContractError(
                "supply exactly one of zero_rates or discount_factors",
                context={"field": "zero_rates"},
            )
        arr = self.zero_rates if has_zero else self.discount_factors
        assert arr is not None
        if len(arr) != len(self.pillars_t):
            raise DataContractError(
                "rate/DF array length must match pillars_t",
                context={"field": "zero_rates" if has_zero else "discount_factors"},
            )
        return self
