"""Bond term sheet data contracts."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import Field, model_validator

from yubi_bond.contracts.common import ContractModel, NonNegDec, PosDec, StrictInt
from yubi_bond.enums import BDC, CouponType, DayCount, StubType
from yubi_bond.exceptions import DataContractError

VALID_COUPON_FREQUENCIES: frozenset[int] = frozenset({1, 2, 3, 4, 6, 12})


class RateStep(ContractModel):
    start: date
    rate: NonNegDec


class AmortStep(ContractModel):
    date: date
    pct_of_face: Annotated[PosDec, Field(le=Decimal("100"))]


class Lag(ContractModel):
    ex_div_days: Annotated[StrictInt, Field(ge=0)] = 0
    payment_lag_days: Annotated[StrictInt, Field(ge=0)] = 0


class BondTermSheet(ContractModel):
    isin: Annotated[str, Field(min_length=1)]
    ccy: Annotated[str, Field(min_length=1)]
    face: PosDec
    issue: date
    first_coupon: date | None = None
    maturity: date
    coupon_type: CouponType
    rate: NonNegDec
    steps: tuple[RateStep, ...] = ()
    freq: StrictInt
    day_count: DayCount
    bdc: BDC
    eom: bool = False
    holidays: tuple[date, ...] = ()
    weekend: tuple[Annotated[StrictInt, Field(ge=0, le=6)], ...] = (5, 6)
    amort: tuple[AmortStep, ...] = ()
    stub: StubType = StubType.NONE
    lag: Lag = Lag()
    redemption: PosDec = Decimal("100")

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> BondTermSheet:
        if self.issue >= self.maturity:
            raise DataContractError(
                "issue date must be strictly before maturity date",
                isin=self.isin,
                context={"field": "maturity"},
            )
        if self.first_coupon is not None:
            if self.first_coupon <= self.issue or self.first_coupon > self.maturity:
                raise DataContractError(
                    "first_coupon must lie in (issue, maturity]",
                    isin=self.isin,
                    context={"field": "first_coupon"},
                )
        if self.coupon_type == CouponType.ZERO:
            if self.freq != 0 and self.freq not in VALID_COUPON_FREQUENCIES:
                raise DataContractError(
                    "ZERO bond frequency must be 0 or in {1,2,3,4,6,12}",
                    isin=self.isin,
                    context={"field": "freq"},
                )
            if self.rate != Decimal("0"):
                raise DataContractError(
                    "ZERO coupon bond must have rate == 0",
                    isin=self.isin,
                    context={"field": "rate"},
                )
            if self.steps:
                raise DataContractError(
                    "ZERO coupon bond cannot have rate steps",
                    isin=self.isin,
                    context={"field": "steps"},
                )
        else:
            if self.freq not in VALID_COUPON_FREQUENCIES:
                raise DataContractError(
                    "coupon frequency must be in {1,2,3,4,6,12}",
                    isin=self.isin,
                    context={"field": "freq"},
                )
            if self.coupon_type == CouponType.FIXED and self.steps:
                raise DataContractError(
                    "FIXED coupon bond cannot have rate steps",
                    isin=self.isin,
                    context={"field": "steps"},
                )
            if self.coupon_type == CouponType.STEP:
                if not self.steps:
                    raise DataContractError(
                        "STEP coupon bond requires non-empty steps",
                        isin=self.isin,
                        context={"field": "steps"},
                    )
                for idx in range(1, len(self.steps)):
                    if self.steps[idx].start <= self.steps[idx - 1].start:
                        raise DataContractError(
                            "step dates must be strictly increasing",
                            isin=self.isin,
                            context={"field": f"steps.{idx}.start"},
                        )

        if self.amort:
            total_pct = Decimal("0")
            for idx, step in enumerate(self.amort):
                if step.date <= self.issue or step.date > self.maturity:
                    raise DataContractError(
                        "amortisation date must lie in (issue, maturity]",
                        isin=self.isin,
                        context={"field": f"amort.{idx}.date"},
                    )
                if idx > 0 and step.date <= self.amort[idx - 1].date:
                    raise DataContractError(
                        "amortisation dates must be strictly increasing",
                        isin=self.isin,
                        context={"field": f"amort.{idx}.date"},
                    )
                total_pct += step.pct_of_face
            if total_pct > Decimal("100"):
                raise DataContractError(
                    "total amortisation pct_of_face cannot exceed 100",
                    isin=self.isin,
                    context={"field": "amort"},
                )
        return self
