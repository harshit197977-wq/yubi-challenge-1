HANDOFF: Yubi Challenge Problem 1, High-Precision Bond Pricing Engine (Engineering Specification)
1. Mathematical & Domain Formulation
1.1 Notation and conventions
f ∈ {1,2,4,12} is the coupon frequency and m = 12/f is the regular period in months.
y is the annualized nominal yield compounded f times a year, with domain Y_MIN=-0.5 < y ≤ Y_MAX=50.0, enforced together with 1+y/f>0.
All dates are Python date ordinals (integer arithmetic). Prices are per 100 of outstanding notional at settlement.
D(a,b)=(b−a).days.
1.2 Day-count conventions
Convention	Day numerator	DCF
ACT/360	D(a,b)	D/360
ACT/365F	D(a,b)	D/365
30/360 US (NASD)	360ΔY+30ΔM+(D2−D1), with the adjustments below applied in order	days/360
30E/360	D1=min(D1,30), D2=min(D2,30)	days/360
ACT/ACT ICMA	D(a,b) against a reference period [p0,p1]	D(a,b)/(f·D(p0,p1)), summed across quasi-coupon periods

The 30/360 US adjustment order is:

If both dates are the last day of Feb, then D2=30.
If d1 is the last day of Feb, then D1=30.
If D2=31 and D1≥30, then D2=30.
If D1=31, then D1=30.

Period fraction pf(a,b | ref). Define pf = Dconv(a,b)/Dconv(ref). Here Dconv is actual days for ACT/ACT ICMA and the 30/360 day numerator for the 30/360 family. The reference period is the regular or quasi-coupon period containing [a,b].

A full regular period has pf≡1 by construction. This keeps the Feb quirk of 30/360 from breaking continuity at coupon dates.

Accrual mode (α_k is the year-fraction accrual of period k, N_{k-1} the notional outstanding at its start, c_k the coupon rate in effect):

PERIODIC mode, for ICMA, 30/360 and 30E/360: α_k = pf_k/f and coupon_k = N_{k-1}·c_k·pf_k/f.
DCF mode, for ACT/360 and ACT/365F: α_k = DCF(t_{k-1},t_k), coupon_k = N_{k-1}·c_k·α_k and pf_k = f·α_k.
1.3 Business-day and EOM rules
A business day is not in weekend (default Sat/Sun) and not in the term sheet's calendar holiday set. Nothing is hardcoded.
Following: roll to the next business day.
Preceding: roll to the previous business day.
Modified Following: roll Following, but if the result crosses a month boundary, roll Preceding.
Unadjusted vs adjusted dates: accrual and exponent structure use unadjusted dates. Payment and curve-discounting use adjusted dates.
Settlement: s = value_date + settlement_lag business days.
Date generation: each date is derived by index from the anchor, never iteratively, so Jan 31 → Feb 28 → Mar 28 drift cannot occur. U_k = anchor ± k·m months with day=min(anchor.day, dim).
EOM: if eom is true and the anchor is the last calendar day of its month, every U_k is the last day of its month.
1.4 Schedule generation
Backward anchor (default; NONE, SHORT_FIRST, LONG_FIRST). U_k = M − k·m. K = max{k : U_k > issue}.
If issue = U_{K+1}, there is no stub.
Otherwise there is a short first stub issue→U_K.
LONG_FIRST drops U_K, so the first coupon is U_{K-1}.
A supplied first_coupon_date must equal the computed one, otherwise StubInconsistencyError.
Forward anchor (SHORT_LAST, LONG_LAST). U_k = issue + k·m for U_k < M, with a last stub U_K→M. Long drops U_K.
Stub period fractions:
Short first stub: pf = Dconv(issue,R_1)/Dconv(Q,R_1), where Q = R_1 − m is the quasi start.
Long first stub: pf = 1 + Dconv(issue,Q_1)/Dconv(Q_2,Q_1), with Q_1=R_1−m and Q_2=Q_1−m.
Short last stub: pf = Dconv(U_K,M)/Dconv(U_K,U_K+m).
Long last stub: pf = 1 + Dconv(Q,M)/Dconv(Q,Q+m).
Bond types:
Fixed: c_k ≡ c.
Zero-coupon: a single flow N·redemption/100 at M. Exponents use a synthetic regular grid of frequency f anchored at M.
Step-up: c_k is the rate whose effective_from ≤ period start. Step dates are strictly increasing and begin at or before issue.
Amortizing: amortization dates ⊂ coupon dates. Outstanding notional is N_k = N_{k-1} − A_k, with coupon on N_{k-1}.
EQUAL_PRINCIPAL: A_k = N_0/n.
ANNUITY: PMT = N_0·r/(1−(1+r)^{-n}) with r=c/f, A_k = PMT − N_{k-1}·r.
CUSTOM: fractions of N_0 that sum to exactly 1.
The last principal is N_{n-1} exactly, so ΣA_k = N_0 holds exactly in Decimal.
All CFs are ≥ 0. A negative CF raises ScheduleError.
1.5 Pricing and accrued interest

Let R = {k : U_k > s} (the remaining flows), t_0 the last period end ≤ s, t_1 the next one, and N_s the notional outstanding at s.

Exponents: e_1 = pf(s,t_1) and e_k = e_{k-1} + pf_k. Equivalently e_1 = 1 − pf(t_0,s).
Dirty price: P_d(y) = (100/N_s) Σ_{k∈R} CF_k (1+y/f)^{−e_k}.
Accrued interest: AI = 100·c_cur·α(t_0,s), with α per the accrual mode above.
Clean price: P_c = P_d − AI.
Quote-to-yield: the solver targets P_d* = P_c_quote + AI.
Unsupported: ex-coupon periods raise UnsupportedConventionError.
1.6 Yield solver (hybrid Newton–Raphson + Brent)
Objective: g(y) = P_d(y) − P_d*, with g'(y) = −(1/f)(100/N_s) Σ e_k CF_k (1+y/f)^{−e_k−1}.
Strict monotonicity: g is strictly decreasing, so the root is unique when it exists.
Bracket: [a,b]=[Y_MIN,Y_MAX]. If g(a)<0 or g(b)>0, raise PriceOutOfBracketError. A target ≤ 0 raises PriceOutOfBracketError before any iteration.
Seed: y_0 = (c + (100−P_c)/T)/((100+P_c)/2), clipped into (a,b).
Newton step: after each evaluation, update the bracket (g>0 → a=y, else b=y). Accept the Newton step only if it lies strictly inside (a,b) and |g'|>1e-300.
Brent fallback: switch to Brent–Dekker (bisection safeguard) on [a,b] on any of these:
a rejected Newton step
three consecutive iterations without halving |g|
30 Newton iterations
Brent caps at 200 iterations, then raises SolverConvergenceError.
Stop (float): |g| ≤ 1e-12 per 100 or |Δy| ≤ 1e-15·max(1,|y|).
Stop (Decimal reference): the same algorithm with |Δy| ≤ 1e-22.
Numerical safety (float): evaluate (1+y/f)^{−e} as exp(−e·log1p(y/f)) and guard against overflow.
1.7 Risk measures

Using v=(1+y/f)^{-1} and dirty price P≡P_d:

dP/dy = −(1/f) Σ e_k CF_k v^{e_k+1} (scaled by 100/N_s)
Macaulay duration: D_mac = (1/P) Σ (e_k/f) CF_k v^{e_k}
Modified duration: D_mod = D_mac/(1+y/f) = −(1/P) dP/dy
Convexity: C = (1/(P f²)) Σ e_k(e_k+1) CF_k v^{e_k+2}
DV01 per 100: −(dP/dy)·1e-4. In currency: DV01·N_s/100.
Curve-priced bonds: effective duration and convexity by ±1 bp parallel zero-rate bump (central difference).
1.8 Zero curve and discount factors
Inputs: pillars t_i (strictly increasing, ACT/365F years from as_of) with either continuously-compounded zero rates z_i or DFs, converted by DF=exp(−z t).
Interpolation:
LOG_LINEAR_DF (default): ln DF is linear in t, with ln DF(0)=0, giving piecewise-constant forwards.
LINEAR_ZERO: z is linear in t.
PCHIP_ZERO: monotone Fritsch–Carlson cubic on z, written in-house with no SciPy.
Extrapolation: flat zero rate below t_1. Above t_n, flat forward (ln DF continues linearly with the last segment's slope).
Forward pricing at settlement: P_d = Σ CF_k·DF(τ_k)/DF(τ_s)·100/N_s, with τ from adjusted pay dates.
Z-spread: solved by the same hybrid solver on z+ζ.
1.9 Price-elasticity-of-demand model

Definition. ε_d = (∂Q/Q)/(∂P/P) = ∂lnQ/∂lnP w.r.t. clean price.

Chain rule through yield. Because AI is independent of y:

∂lnP_c/∂y = −D_mod·P_d/P_c
ε_d = (∂lnQ/∂y) / (∂lnP_c/∂y) = −(∂lnQ/∂y)·P_c/(D_mod·P_d)

Demand curves (Q_d is quantity demanded at yield y, in face units):

Model	Q_d(y)	∂lnQ/∂y
LOG_LINEAR_YIELD	Q_0·exp(β(y−y_0))	β
LOGISTIC	Q_max/(1+exp(−β(y−y*)))	β(1−Q/Q_max)
CONSTANT_ELASTICITY	Q_0 (P_c/P_0)^{−η}	η·D_mod·P_d/P_c, giving ε_d ≡ −η

All require β>0 or η>0, so Q_d is strictly increasing in y (law of demand).

Order-book calibration. For LOG_LINEAR_YIELD, ordinary least squares of lnQ on y over the cumulative-demand ladder gives closed-form β, Q_0. Ladders with non-monotone cumulative demand raise DemandCurveError.

Arc elasticity (midpoint, over finite sweeps): ε_arc = [(Q_2−Q_1)/((Q_1+Q_2)/2)] / [(P_2−P_1)/((P_1+P_2)/2)].

Proceeds elasticity: R = P·Q, so dlnR/dlnP = 1+ε_d. The regime is ELASTIC if ε_d<−1, UNIT if ε_d=−1, and INELASTIC if −1<ε_d<0.

Clearing:

For a fixed supply Q_s, solve lnQ_d(y*) = lnQ_s by Brent on the monotone function in [Y_MIN,Y_MAX]. Then P*=P_c(y*).
No sign change raises ClearingNotFoundError.

Shocks:

SPREAD_SHIFT_BPS Δs: Q'(y)=Q(y−Δs). This translation gives exactly y*' = y* + Δs.
VOLUME_SCALE λ: Q'=λQ.
LOG_LINEAR: Δy* = −lnλ/β.
LOGISTIC: solved numerically.
Clearing-price impact: ΔP* = P*(y*')−P*(y*). The report adds the first-order term −D_mod·P_d·Δy* and the second-order term +½·C·P_d·Δy*², plus the residual.
1.10 Precision boundary

Decimal is mandated (prec=28, ROUND_HALF_EVEN, traps on InvalidOperation, DivisionByZero and Overflow; context applied via localcontext, thread-safe, never mutating global state):

date and day-count arithmetic, pf/α ratios, schedule generation
coupon, principal and annuity amounts, notional tracking
AI, the reference pricer and Greeks, and the reference YTM (tol 1e-22)
input parsing and output serialization (no float ingestion)
invariants 1, 2 and 5 (exact/Decimal-only)

Price grid. AI, dirty and clean are quantized to PRICE_Q = 1e-16 per 100. The magnitude guard is |P|<1e12, otherwise PrecisionBoundaryError. This guarantees Clean+AI==Dirty exactly in 28 digits.

float64 + Numba is permitted only for:

batch pricing and YTM solving over CSR-packed arrays (offsets[], e[], cf[])
Greeks, curve interpolation and DF sweeps
demand-curve evaluation, elasticity sweeps and clearing-price Brent
all with fastmath=False

Boundary crossing. float(Decimal) happens only in packing.py. Float results are never fed back into schedules or the Decimal path.

Parity tolerances (Decimal reference vs Numba, over randomized and stress inputs):

Quantity	Tolerance
Clean / dirty / accrued price	≤ 1e-9 per 100 par
Yield (via reprice)	|P(y_nb)−P*| ≤ 1e-10 per 100. Direct |Δy| ≤ 1e-12 only where D_mod·P ≥ 1e-2
Duration / convexity / DV01	relative ≤ 1e-8
Elasticity outputs	relative ≤ 1e-9

The float64 error budget is ~n·u·P ≈ 1e-13 for n ≤ 10³, which leaves a 4-order margin under the price tolerance.

2. Non-Negotiable System Invariants

All of these are enforced as hypothesis property tests and as runtime assertions in parity.py.

I1. Clean + Accrued == Dirty (exact).

P_c + AI == P_d as Decimal equality, with all three ∈ 10^{-16}ℤ.
Naive violation: computing clean from the yield independently of dirty, so rounding diverges. Quantizing the three at different exponents. Computing in float.

I2. Par Bond Identity.

If s is a coupon date, the remaining periods are all regular (pf≡1), the coupon is constant, the convention is in PERIODIC mode, and y = c, then P_c = 100 = P_d and AI = 0.
Tolerance in Decimal: |P_c−100| ≤ 10^{-22}. A Fraction-arithmetic oracle confirms exactly.
Holds for amortizing bonds, with price per 100 of outstanding.
Scope: excludes stubs, mid-period settlement, step-ups and DCF-mode conventions, where the identity is not mathematically valid.
Naive violation: discounting with DCF days/365 exponents on a periodic coupon. Using coupon = c·days/360 under a 30/360 bond. Floating 1/f exponents. Treating Feb-end 30/360 periods as ≠1/f.

I3. Strict monotonicity: ∂P/∂y < 0.

Given all CF_k ≥ 0, at least one >0, and y ∈ (Y_MIN, Y_MAX], then P(y_1) > P(y_2) for every y_1 < y_2 (strict in Decimal).
Float tests use steps h ≥ 1e-8.
Naive violation: a negative final principal from rounding or amortization bugs. Clamping y in the solver. Non-monotone tail bracketing. Evaluating (1+y/f) with y ≤ −f. Mixing a clean-price discontinuity at coupon dates into the solver objective.

I4. Strict convexity: ∂²P/∂y² > 0.

Σ e_k(e_k+1) CF_k v^{e_k+2}/f² > 0, which holds because e_k > 0 and CF_k ≥ 0 (flows ≤ s are excluded).
The test also asserts the analytic value against the central second difference (P(y+h)−2P(y)+P(y−h))/h² within tolerance.
Naive violation: omitting the (e_k+1) factor (Macaulay-style e_k²). Using too-large finite-difference steps. Including a flow at e_k=0. Reusing the modified-duration denominator.

I5. Day-count additivity and bounds.

ACT/360, ACT/365F: DCF(a,b)+DCF(b,c) = DCF(a,c) exactly, since integer-day additivity.
ACT/ACT ICMA: exactly additive when the same reference periods are used.
30/360 US and 30E/360: additive up to ≤ 3/360 (Feb-end and 31st adjustments).
Universally: DCF ≥ 0, non-decreasing in the end date, pf(full regular period)=1 exactly, and 0 ≤ AI < coupon inside a period.
Naive violation: float date differences. A fixed 365.25 divisor. Skipping the Feb-last-day rule. Using the ACT/365 leap-year denominator for ICMA. Dropping the quasi-period decomposition for stubs.

I6. Decimal–Numba parity.

For every priced bond and yield: |P_numba − P_decimal|·100/N ≤ 1e-9. Yield parity per §1.10.
Naive violation: summing in different orders. fastmath=True reassociation. Float32. Using (d2−d1).days/365 computed in float for exponents. A loose Newton tolerance. Power underflow or overflow at extreme yields (no log1p/exp form).

I7. Deterministic reproducibility.

Repeated runs produce identical canonical output bytes, with SHA-256 over canonical JSON (sorted keys, Decimal as strings).
Decimal-path outputs are bit-identical across runs and CPU architectures.
Float-path outputs are bit-identical across runs on the same arch and thread count, and within 1e-13 relative across amd64/arm64. The latter is a documented limitation from libm differences.
Floating results are excluded from the canonical hash. They are checked by parity.
Execution constraints: PYTHONHASHSEED=0, NUMBA_CPU_NAME=generic, fastmath=False, no unordered iteration, no RNG without a fixed seed, no wall-clock reads in computation. Parallelism is only across independent bonds, never inside a reduction.
Naive violation: iterating over a set or dict. A global Decimal context mutated by a thread. prange with reductions. Default hash randomization. datetime.today(). repr(float) in output. An unseeded hypothesis/random generator.

Supplementary property tests (beyond the 7):

Yield round-trip: y → P → y'.
Elasticity sign: ε_d < 0.
y*' = y* + Δs under a spread shift.
Schedule sums: ΣA_k = N_0.
D_mod·(1+y/f) = D_mac.
Curve DF positivity.
3. Data Contracts and Interfaces
3.1 Shared definitions
python
Dec  = Annotated[Decimal, BeforeValidator(reject_float), Field(allow_inf_nan=False, max_digits=28)]
Pos  = Annotated[Dec, Field(gt=0)]
Rate = Annotated[Dec, Field(ge=Decimal("-0.5"), le=Decimal("50"))]
class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

class DayCount(StrEnum): ACT_ACT_ICMA, ACT_360, ACT_365F, THIRTY_360_US, THIRTY_E_360
class BDC(StrEnum): FOLLOWING, MOD_FOLLOWING, PRECEDING
class CouponType(StrEnum): FIXED, ZERO, STEP_UP
class AmortType(StrEnum): BULLET, EQUAL_PRINCIPAL, ANNUITY, CUSTOM
class StubType(StrEnum): NONE, SHORT_FIRST, LONG_FIRST, SHORT_LAST, LONG_LAST
class QuoteBasis(StrEnum): YIELD, CLEAN_PRICE, DIRTY_PRICE
class Interp(StrEnum): LOG_LINEAR_DF, LINEAR_ZERO, PCHIP_ZERO
class DemandModel(StrEnum): LOG_LINEAR_YIELD, LOGISTIC, CONSTANT_ELASTICITY
class ShockType(StrEnum): SPREAD_SHIFT_BPS, VOLUME_SCALE
class Regime(StrEnum): ELASTIC, UNIT, INELASTIC
3.2 BondTermSheet
python
class StepRate(Frozen):   effective_from: date;  rate: Rate
class AmortStep(Frozen):  pay_date: date;  fraction_of_face: Annotated[Dec, Field(gt=0, le=1)]

class BondTermSheet(Frozen):
    isin: Annotated[str, Field(pattern=r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")]
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    face_value: Pos
    issue_date: date
    first_coupon_date: date | None = None
    maturity_date: date
    coupon_type: CouponType
    coupon_rate: Rate | None = None            # None iff ZERO
    step_schedule: tuple[StepRate, ...] = ()   # STEP_UP only; strictly increasing dates
    frequency: Literal[1, 2, 4, 12]
    day_count: DayCount
    bdc: BDC
    eom: bool = False
    holidays: tuple[date, ...] = ()            # sorted, unique
    weekend: tuple[Annotated[int, Field(ge=0, le=6)], ...] = (5, 6)
    amortization: AmortType = AmortType.BULLET
    amort_schedule: tuple[AmortStep, ...] = () # CUSTOM only; fractions sum to exactly 1
    stub: StubType = StubType.NONE
    settlement_lag: Annotated[int, Field(ge=0, le=5)] = 2
    redemption_pct: Pos = Decimal("100")
    # model_validator(mode="after"): issue < first_coupon < maturity;
    # ZERO ⇒ no coupon/steps; STEP_UP ⇒ non-empty steps; amort dates ⊂ coupon grid;
    # each failure raises TermSheetValidationError (no silent coercion)
3.3 Market, curve and demand
python
class YieldCurve(Frozen):
    as_of: date
    pillars_t: tuple[Pos, ...]                       # ACT/365F years, strictly increasing
    zero_rates: tuple[Dec, ...] | None = None        # cont. compounded; XOR discount_factors
    discount_factors: tuple[Pos, ...] | None = None
    interpolation: Interp = Interp.LOG_LINEAR_DF
    # validator: len match, exactly one of zero_rates / discount_factors, DF>0

class BondQuote(Frozen):  isin: str;  basis: QuoteBasis;  value: Dec

class OrderBookLevel(Frozen):  yield_level: Rate;  cumulative_qty: Pos

class DemandShock(Frozen):  kind: ShockType;  magnitude: Dec    # bps, or λ>0

class DemandCurveParams(Frozen):
    isin: str
    model: DemandModel
    q0: Pos | None = None;  y0: Rate | None = None
    beta: Pos | None = None;  eta: Pos | None = None
    q_max: Pos | None = None;  y_star: Rate | None = None
    supply_qty: Pos
    order_book: tuple[OrderBookLevel, ...] = ()      # if set: OLS calibration (LOG_LINEAR)
    shocks: tuple[DemandShock, ...] = ()
    # validator: required params per model

class MarketSnapshot(Frozen):
    value_date: date
    quotes: tuple[BondQuote, ...]                    # sorted by isin
    curve: YieldCurve | None = None
    demand: tuple[DemandCurveParams, ...] = ()
3.4 Results
python
@dataclass(frozen=True, slots=True)
class CashFlow:
    index: int
    accrual_start: date;  accrual_end: date      # unadjusted
    pay_date_adj: date
    notional_outstanding: Decimal
    rate: Decimal
    pf: Decimal                                  # period fraction
    alpha: Decimal                               # year-fraction accrual
    coupon: Decimal;  principal: Decimal;  total: Decimal
    is_stub: bool

@dataclass(frozen=True, slots=True)
class PricingResult:
    isin: str;  settlement_date: date;  path: Literal["DECIMAL", "NUMBA"]
    ytm: Decimal;  clean: Decimal;  accrued: Decimal;  dirty: Decimal
    mac_duration: Decimal;  mod_duration: Decimal;  convexity: Decimal
    dv01_per_100: Decimal;  dv01_ccy: Decimal
    solver_method: Literal["NEWTON", "BRENT", "NONE"];  solver_iters: int
    residual: Decimal;  n_cashflows: int

@dataclass(frozen=True, slots=True)
class ElasticityResult:
    isin: str
    point_elasticity: Decimal;  arc_elasticity: Decimal
    yield_semi_elasticity: Decimal;  dP_dy: Decimal
    proceeds_elasticity: Decimal;  regime: Regime
    clearing_yield: Decimal;  clearing_price: Decimal
    shock: DemandShock | None
    shocked_clearing_yield: Decimal | None;  shocked_clearing_price: Decimal | None
    delta_price: Decimal | None
    delta_price_first_order: Decimal | None;  delta_price_second_order: Decimal | None
3.5 Exception taxonomy

All exceptions derive from YubiPricingError(code: str, message: str, isin: str | None, context: Mapping).

YubiPricingError
├─ DataContractError
│   ├─ TermSheetValidationError
│   ├─ MarketDataError
│   └─ CurveConstructionError
├─ ScheduleError
│   ├─ StubInconsistencyError
│   └─ CalendarError
├─ DayCountError
│   └─ UnsupportedConventionError
├─ SolverError
│   ├─ SolverConvergenceError
│   ├─ PriceOutOfBracketError
│   └─ YieldDomainError
├─ PrecisionBoundaryError
├─ ParityViolationError
└─ ElasticityError
    ├─ DemandCurveError
    └─ ClearingNotFoundError
4. Directory & Module Blueprint
yubi-challenge-1/
├─ README.md                  run instructions, architecture, invariants map
├─ SUBMISSION.md              ≤800-word defence summary
├─ Dockerfile                 pinned multi-arch image, hash-checked wheel-only install, numba cache warm-up
├─ Makefile                   `make run` (build+run), `make test`, `make lock-verify`
├─ pyproject.toml             package metadata, pinned deps, pytest/hypothesis config
├─ requirements.txt           hashed runtime pins
├─ requirements-dev.txt       hashed test pins
├─ .dockerignore              excludes tests caches, data/out
├─ data/sample/               term_sheets.json, market_snapshot.json (inputs only; no precomputed outputs)
├─ src/yubi_bond/
│   ├─ __init__.py            version, public API exports
│   ├─ __main__.py            `python -m yubi_bond` entry point
│   ├─ cli.py                 argument parsing and `run` command
│   ├─ config.py              constants (Y_MIN, Y_MAX, PRICE_Q, tolerances)
│   ├─ enums.py               all StrEnum definitions
│   ├─ exceptions.py          error taxonomy
│   ├─ calendars.py           business-day logic, BDC rolls, EOM
│   ├─ daycount.py            five day-count conventions plus `pf`
│   ├─ schedule.py            date/stub generation (index-anchored)
│   ├─ cashflows.py           coupon, principal, amortization; builds CashFlow list
│   ├─ curves.py              curve construction, interpolation, DF
│   ├─ elasticity.py          demand models, elasticity, clearing, shocks
│   ├─ engine.py              orchestrates Decimal vs Numba paths per bond
│   ├─ parity.py              runtime parity and invariant assertions
│   ├─ io.py                  strict JSON loading, canonical serialization and hash
│   ├─ report.py              result tables and summary output
│   ├─ contracts/
│   │   ├─ termsheet.py       BondTermSheet, StepRate, AmortStep
│   │   ├─ market.py          MarketSnapshot, BondQuote
│   │   ├─ curve.py           YieldCurve
│   │   ├─ demand.py          DemandCurveParams, OrderBookLevel, DemandShock
│   │   └─ results.py         CashFlow, PricingResult, ElasticityResult
│   ├─ ref/
│   │   ├─ decimal_ctx.py     scoped Decimal context (prec 28, traps)
│   │   ├─ pricing.py         Decimal dirty/clean/AI pricer and price-grid quantization
│   │   ├─ solver.py          Decimal Newton+Brent YTM
│   │   └─ risk.py            Decimal duration/convexity/DV01
│   └─ fast/
│       ├─ packing.py         Decimal → CSR float64 arrays
│       ├─ kernels.py         njit batch pricing and Greeks
│       ├─ solver.py          njit Newton+Brent YTM
│       ├─ curve.py           njit interpolation and DF
│       ├─ elasticity.py      njit elasticity sweeps and clearing solves
│       └─ warmup.py          pre-compiles all kernels at build time
└─ tests/
    ├─ conftest.py            shared fixtures and hypothesis profile
    ├─ strategies.py          term-sheet/yield generators
    ├─ oracle/fraction_oracle.py   independent rational-arithmetic reference
    ├─ unit/
    │   ├─ test_daycount.py
    │   ├─ test_calendars.py
    │   ├─ test_schedule.py
    │   ├─ test_cashflows.py
    │   ├─ test_solver.py
    │   ├─ test_curves.py
    │   ├─ test_elasticity.py
    │   └─ test_contracts.py
    ├─ property/test_invariants.py   I1–I7 plus supplementary properties
    ├─ golden/test_vectors.py        independently published reference values (never imported by src)
    ├─ integration/test_cli_e2e.py   full run on sample data
    └─ perf/test_throughput.py       solve/s and runtime-budget assertions
5. Pinned Dependency Stack
Component	Pin
Base image	python:3.12.7-slim@sha256:<manifest-list digest>
numpy	2.0.2
numba	0.60.0
llvmlite	0.43.0
pydantic	2.9.2
pydantic-core	2.23.4
annotated-types	0.7.0
typing-extensions	4.12.2
pytest	8.3.3
hypothesis	6.115.3
pluggy / iniconfig / packaging	1.5.0 / 2.0.0 / 24.1
attrs / sortedcontainers	24.2.0 / 2.4.0

I chose these from the Numba 0.60 / NumPy 2.0 / Python 3.12 compatibility matrix. I did not verify wheel availability live, so run the gate below before the deadline.

Docker multi-arch notes:

Digest: resolve it with docker buildx imagetools inspect python:3.12.7-slim and commit the manifest-list digest, so both architectures share one pin.
Wheel-only install: pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements.txt. No gcc or build-essential is installed in the image. Any sdist fallback fails the build immediately.
Wheel gate: run this in CI for both manylinux2014_x86_64 and manylinux2014_aarch64 with --python-version 3.12 --only-binary=:all::
pip download -r requirements.txt --platform <tag> --python-version 3.12 --only-binary=:all: -d /tmp/w

Collect hashes for both platforms into one requirements.txt.

Numba: llvmlite bundles LLVM, so no system LLVM is needed.
Environment variables:
PYTHONHASHSEED=0
NUMBA_CPU_NAME=generic. This gives a portable cache and avoids host-specific FMA/AVX variation.
NUMBA_CACHE_DIR=/app/.numba_cache
NUMBA_THREADING_LAYER=workqueue
Warm-up: RUN python -m yubi_bond.fast.warmup in the build stage. The runtime JIT budget is ≤ 20 s even on a cache miss, within the < 3 min end-to-end limit.
Runtime: non-root user. ENTRYPOINT ["python","-m","yubi_bond","run","--input","/app/data/sample","--out","/app/out"]. make run performs docker build then docker run.
Build commands: docker buildx build --platform linux/amd64,linux/arm64 ....
yaml
HANDOFF_SPEC_1:
  problem: "Yubi Challenge 1 - High-Precision Bond Pricing Engine"
  stack:
    image: "python:3.12.7-slim@sha256:<manifest-list-digest>"
    numpy: 2.0.2
    numba: 0.60.0
    llvmlite: 0.43.0
    pydantic: 2.9.2
    pydantic_core: 2.23.4
    pytest: 8.3.3
    hypothesis: 6.115.3
    platforms: [linux/amd64, linux/arm64]
    install: "--only-binary=:all: --require-hashes"
    env: [PYTHONHASHSEED=0, NUMBA_CPU_NAME=generic]
  file_tree:
    root: [README.md, SUBMISSION.md, Dockerfile, Makefile, pyproject.toml, requirements.txt, requirements-dev.txt, data/sample/]
    src/yubi_bond: [__main__, cli, config, enums, exceptions, calendars, daycount, schedule, cashflows, curves, elasticity, engine, parity, io, report]
    src/yubi_bond/contracts: [termsheet, market, curve, demand, results]
    src/yubi_bond/ref: [decimal_ctx, pricing, solver, risk]
    src/yubi_bond/fast: [packing, kernels, solver, curve, elasticity, warmup]
    tests: [conftest, strategies, oracle/fraction_oracle, unit/*, property/test_invariants, golden/test_vectors, integration/test_cli_e2e, perf/test_throughput]
  contracts:
    BondTermSheet: "frozen pydantic; isin, ccy, face, issue/first_coupon/maturity, coupon_type, rate, steps, freq, day_count, bdc, eom, holidays, amort, stub, lag, redemption"
    MarketSnapshot: "value_date, quotes[BondQuote(basis,value)], curve, demand[]"
    YieldCurve: "as_of, pillars_t, zero_rates XOR discount_factors, interpolation"
    DemandCurveParams: "model(LOG_LINEAR|LOGISTIC|CONST_ELAST), q0,y0,beta,eta,q_max,supply_qty, order_book, shocks"
    CashFlow: "dates, notional, rate, pf, alpha, coupon, principal, total, is_stub"
    PricingResult: "ytm, clean, accrued, dirty, durations, convexity, dv01, solver meta, path"
    ElasticityResult: "point/arc/proceeds elasticity, regime, clearing y/P, shocked y/P, dP first/second order"
    exceptions: "YubiPricingError > DataContract, Schedule, DayCount, Solver, Precision, Parity, Elasticity families"
  invariants:
    1: "Clean+Accrued==Dirty exact; all on 1e-16 grid"
    2: "Par identity: s on coupon date, regular periods, y==c => Clean==100"
    3: "Strict monotonicity dP/dy<0"
    4: "Strict convexity d2P/dy2>0"
    5: "Day-count additivity/bounds (exact ACT, <=3/360 for 30/360, pf(full)=1)"
    6: "Decimal-Numba parity <=1e-9 per 100 par"
    7: "Deterministic reproducibility: Decimal bit-exact across runs/archs, float <=1e-13 cross-arch"