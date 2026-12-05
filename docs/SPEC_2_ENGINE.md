# `yubi_bond` implementation blueprint (`src/`)

Nothing here has been run. Timings are targets, not measurements.

## 0. Interpretations to confirm

HANDOFF_SPEC_1 leaves these open. I chose the following without changing the architecture.

| # | Item | Decision |
|---|---|---|
| A | `src/main.py` vs the file tree | The tree has `yubi_bond/__main__.py` (the `_main_` is a markdown artefact) and `cli.py`. The entrypoint is `python -m yubi_bond`, and no `src/main.py` is added. |
| B | `lag` | Holds `ex_div_days` and `payment_lag_days`, both in business days. |
| C | `pf` / `alpha` | `pf` is the fraction of a quasi-coupon period (full = 1) and drives discounting. `alpha` is the year fraction and drives coupon and accrual. |
| D | `value_date` | It is the settlement date. `curve.as_of` must equal it. |
| E | Curve | Zero rates are continuously compounded. Curve time is ACT/365F. Interpolation is `LINEAR_ZERO` or `LOG_LINEAR_DF`. |
| F | Quote basis | `CLEAN`, `DIRTY`, `YIELD`, `Z_SPREAD`. |
| G | Zero coupon | Compounds at `freq` if positive, otherwise annually. |
| H | Final period | Compounded street convention, not money-market simple interest. |
| I | Float tolerance (inv. 7) | Relative: `abs(a-b) <= 1e-13*max(1,abs(a))`. Absolute 1e-13 is below float spacing for values in the thousands. Ill-conditioned yields are compared in price space. |
| J | 1e-16 grid (inv. 1) | Enforced on `Decimal` outputs. float64 cannot represent that grid near 100. |
| K | Par identity (inv. 2) | Applies when every remaining `pf = 1`, `alpha = 1/freq`, redemption = 100, with no amortisation or step-up. It does not hold for ACT/360 or ACT/365F coupons. |

All prices are per 100 of original face. `face` scales only proceeds and reporting.

## 1. Module execution spec

Each subpackage also needs an `__init__.py`. `__init__.py` files export names only, with no import-time computation.

### 1.1 Foundation

**`__main__.py`**
```python
# raise SystemExit(cli.main())
```

**`cli.py`**
```python
def build_parser() -> argparse.ArgumentParser: ...
def main(argv: Sequence[str] | None = None) -> int: ...
```
- Subcommands: `run`, `generate`, `price`.
- Exit codes: 0 pass, 1 invariant or parity failure, 2 data contract, schedule or day-count error, 3 solver, precision or elasticity error.
- Only `cli` catches `YubiPricingError` for exit mapping. Unexpected exceptions keep their traceback.

**`config.py`**
```python
@dataclass(frozen=True, slots=True)
class EngineConfig:
    seed: int = 20261205
    value_date: date = date(2026, 12, 5)
    n_sample_bonds: int = 64
    batch_size: int = 100_000
    repeats: int = 30
    decimal_prec: int = 50
    output_grid: Decimal = Decimal("1E-16")
    newton_max_iter: int = 50
    brent_max_iter: int = 200
    bracket_max_expand: int = 64
    ytm_xtol_float: float = 1e-15
    ytm_ftol_float: float = 1e-15
    ytm_ftol_decimal: Decimal = Decimal("1E-40")
    x_abs_max: float = 50.0
    max_periods: int = 2400
    parity_tol: Decimal = Decimal("1E-9")
    parity_max_dirty: Decimal = Decimal("1E5")
    cross_arch_rtol: float = 1e-13
    shocks_bp: tuple[int, ...] = (-200, -100, -50, -1, 1, 50, 100, 200)
```
The default `value_date` is fixed. The code never reads today's date.

**`enums.py`** (all `StrEnum`)

| Enum | Members |
|---|---|
| `CouponType` | FIXED, ZERO, STEP |
| `DayCount` | ACT_ACT_ICMA, ACT_ACT_ISDA, ACT_365F, ACT_360, THIRTY_360_BOND, THIRTY_E_360, THIRTY_360_US |
| `BDC` | UNADJUSTED, FOLLOWING, MODIFIED_FOLLOWING, PRECEDING |
| `StubType` | NONE, SHORT_FIRST, LONG_FIRST, SHORT_LAST, LONG_LAST |
| `Interpolation`, `QuoteBasis` | per E and F |
| `DemandModel` | LOG_LINEAR, LOGISTIC, CONST_ELAST |
| `ElasticityRegime` | PERFECTLY_INELASTIC, INELASTIC, UNIT, ELASTIC, SATURATED, NO_CLEARING |
| `SolverStatus` | CONVERGED_NEWTON, CONVERGED_BRENT, QUOTED, YIELD_UNDEFINED, MATURED, FAILED |
| `PricingPath` | REFERENCE, FAST |

**`exceptions.py`**
```python
class YubiPricingError(Exception):
    def __init__(self, message: str, *, isin: str | None = None,
                 context: Mapping[str, str] | None = None) -> None: ...
class DataContractError(YubiPricingError): ...
class ScheduleError(YubiPricingError): ...
class DayCountError(YubiPricingError): ...
class SolverError(YubiPricingError): ...
class PrecisionError(YubiPricingError): ...
class ParityError(YubiPricingError): ...
class ElasticityError(YubiPricingError): ...
```
Numba kernels never raise. They return `int8` status codes that Python maps to exceptions or statuses, so one bad bond does not abort a batch.

**`calendars.py`**
```python
@dataclass(frozen=True, slots=True)
class Calendar:
    holidays: frozenset[date]
    weekend: frozenset[int] = frozenset({5, 6})
    def is_business_day(self, d: date) -> bool: ...
    def adjust(self, d: date, bdc: BDC) -> date: ...
    def add_business_days(self, d: date, n: int) -> date: ...
```
- Holidays come only from the term sheet.
- Modified following rolls backward if rolling forward changes month.
- Rolling is capped at 366 steps, then `ScheduleError`.
- Membership is O(1). Adjustment is O(run of non-business days).

**`daycount.py`**
```python
def days_30_360(d1: date, d2: date, convention: DayCount, *,
                eom: bool, maturity: date) -> int: ...
def year_fraction(d1: date, d2: date, convention: DayCount, *, freq: int,
                  quasi: Sequence[tuple[date, date]], eom: bool,
                  maturity: date) -> Decimal: ...
def period_fraction(d1: date, d2: date, convention: DayCount, *, freq: int,
                    quasi: Sequence[tuple[date, date]], eom: bool,
                    maturity: date) -> Decimal: ...
```
- Compute integer numerators and denominators, then divide once under the Decimal context.
- ICMA: sum `overlap_days / quasi_days` over quasi periods. `alpha = pf/freq`.
- ISDA: split at each 1 January and use 365 or 366.
- 30/360 variants differ in day-31 and end-of-February handling. Table-test each one.
- 30/360 `pf = days/(360/freq)`. Other conventions use the actual-day quasi fraction.
- O(number of quasi periods or years). O(1) extra space.
- Exact additivity is checked for ACT/360, ACT/365F and ISDA with a 1e-48 tolerance, since Decimal division rounds. 30/360 is checked against the 3/360 bound.

**`schedule.py`**
```python
def add_months(anchor: date, months: int, *, eom: bool) -> date: ...
@dataclass(frozen=True, slots=True)
class Period:
    accrual_start: date
    accrual_end: date
    payment_date: date
    ex_date: date | None
    quasi: tuple[tuple[date, date], ...]
    is_stub: bool
def build_schedule(ts: BondTermSheet, cal: Calendar) -> tuple[Period, ...]: ...
```
1. Anchor on `first_coupon` and roll forward when it is supplied. Otherwise roll backward from maturity.
2. Compute date `k` as `add_months(anchor, k*12//freq)`, always from the anchor. This prevents a 31st sticking at the 28th after February.
3. If `eom` and the anchor is month-end, use month-end. Otherwise use `min(anchor.day, month_length)`.
4. Build quasi periods around stubs. A declared `stub` that contradicts the dates raises `ScheduleError`.
5. Apply BDC and payment lag to `payment_date` only. Accrual boundaries stay unadjusted.
6. Require strictly increasing dates and at most `max_periods`.

O(n) time and space. 100Y monthly is 1,200 periods.

**`cashflows.py`**
```python
def build_cashflows(ts: BondTermSheet, periods: Sequence[Period]) -> tuple[CashFlow, ...]: ...
def rate_on(ts: BondTermSheet, accrual_start: date) -> Decimal: ...
@dataclass(frozen=True, slots=True)
class SettlementView:
    flows: tuple[CashFlow, ...]
    tau: tuple[Decimal, ...]   # in quasi periods
    accrued: Decimal
    ex_div: bool
def settlement_view(ts: BondTermSheet, flows: Sequence[CashFlow],
                    periods: Sequence[Period], settle: date) -> SettlementView: ...
```
- `coupon = outstanding * rate * alpha`. `principal` is the amortisation, with the remainder times `redemption/100` at maturity.
- Step-ups are looked up by bisect. A step inside a period must split accrual by sub-interval.
- Include only flows with `accrual_end > settle`.
- `w = max(0, pf_full - pf(start, settle))`, and `tau_k = w + sum of later pf`.
- The clamp matters because some 30/360 end-of-month periods count more than `360/freq` days.
- Ex-div window is `ex_date <= settle < accrual_end`. Drop that coupon but keep principal. Accrued becomes `accrued_to_date - full_coupon`, which is negative in a regular period.
- `settle == issue`: accrued is exactly 0.
- `settle == maturity`: no flows, `MATURED`, clean, accrued and dirty all 0, yield `None`. The maturity payment is treated as belonging to the seller.
- `settle < issue` or `settle > maturity` raises `ScheduleError`.
- O(n) time and space.

**`curves.py`**
```python
class DiscountCurve:
    def __init__(self, spec: YieldCurve) -> None: ...
    def zero_rate(self, t: Decimal) -> Decimal: ...
    def df(self, t: Decimal) -> Decimal: ...
    def pillars_float(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
```
- Normalise either input to pillar `ln DF`.
- `LINEAR_ZERO` interpolates `z`. `LOG_LINEAR_DF` interpolates `ln DF`.
- Extrapolate with a flat zero rate at both ends, and `df(0) = 1`.
- `DF > 1` and inverted curves are valid. Negative forwards are reported, not rejected.
- O(log K) lookup, O(K) space.

### 1.2 `contracts/`

All models use `ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)` and tuples for collections. A before-validator rejects Python or JSON floats in Decimal fields. Inputs are strings or integers.

```python
# termsheet.py
class RateStep(BaseModel): start: date; rate: Decimal
class AmortStep(BaseModel): date: date; pct_of_face: Decimal
class Lag(BaseModel): ex_div_days: int = 0; payment_lag_days: int = 0
class BondTermSheet(BaseModel):
    isin: str; ccy: str; face: Decimal
    issue: date; first_coupon: date | None; maturity: date
    coupon_type: CouponType; rate: Decimal; steps: tuple[RateStep, ...] = ()
    freq: int; day_count: DayCount; bdc: BDC; eom: bool
    holidays: tuple[date, ...] = (); amort: tuple[AmortStep, ...] = ()
    stub: StubType; lag: Lag; redemption: Decimal = Decimal("100")
# market.py
class BondQuote(BaseModel): isin: str; basis: QuoteBasis; value: Decimal
class MarketSnapshot(BaseModel):
    value_date: date; quotes: tuple[BondQuote, ...]
    curve: YieldCurve; demand: tuple[DemandCurveParams, ...]
# curve.py
class YieldCurve(BaseModel):
    as_of: date; pillars_t: tuple[Decimal, ...]
    zero_rates: tuple[Decimal, ...] | None = None
    discount_factors: tuple[Decimal, ...] | None = None
    interpolation: Interpolation
# demand.py
class Bid(BaseModel): yield_: Decimal; qty: Decimal
class DemandCurveParams(BaseModel):
    isin: str; model: DemandModel; q0: Decimal; y0: Decimal
    beta: Decimal | None = None; eta: Decimal | None = None
    q_max: Decimal | None = None; supply_qty: Decimal
    order_book: tuple[Bid, ...] = (); shocks: tuple[Decimal, ...] = ()
# results.py
class SolverMeta(BaseModel):
    status: SolverStatus; iterations: int; residual: Decimal; used_fallback: bool
class PricingResult(BaseModel):
    isin: str; ytm: Decimal | None; clean: Decimal; accrued: Decimal; dirty: Decimal
    macaulay: Decimal | None; modified: Decimal | None
    convexity: Decimal | None; dv01: Decimal | None
    solver: SolverMeta; path: PricingPath
class ShockResult(BaseModel):
    shock_bp: Decimal; y: Decimal; price: Decimal
    dp_first: Decimal; dp_second: Decimal; qty: Decimal | None
class ElasticityResult(BaseModel):
    isin: str; point: Decimal | None; arc: Decimal | None; proceeds: Decimal | None
    regime: ElasticityRegime; clearing_y: Decimal | None; clearing_p: Decimal | None
    shocks: tuple[ShockResult, ...]; reason: str | None
```
`results.py` also defines `CashFlow` with exactly the HANDOFF_SPEC_1 fields.

**Malformed term sheets** raise `DataContractError`, wrapping Pydantic's `ValidationError` at `io`:
- Dates: `issue >= maturity`, or `first_coupon` outside `(issue, maturity]`.
- Frequency: not in {1,2,3,4,6,12}, with 0 allowed only for ZERO.
- Amounts: non-positive face or redemption, negative coupon rate, ZERO with a non-zero rate.
- Steps and amortisation: unsorted or duplicate dates, amortisation above 100%, amortisation off a period end.
- Curve: both or neither rate arrays, length mismatch, unsorted or non-positive pillars, DF ≤ 0.
- Demand: missing model parameters, `q0 <= 0`, supply ≤ 0, `beta < 0`, `eta > 0`, logistic `q_max <= q0`.
- Portfolio: duplicate ISINs or a quote with no term sheet.

Negative yields are valid. Negative coupons are rejected because the log-space solver needs non-negative cash flows.

### 1.3 `ref/` (Decimal oracle)

**`decimal_ctx.py`**
```python
def make_context(prec: int = 50) -> decimal.Context: ...
@contextmanager
def pricing_context(prec: int = 50) -> Iterator[decimal.Context]: ...
def to_grid(x: Decimal, grid: Decimal) -> Decimal: ...
```
Use `ROUND_HALF_EVEN`, trap `InvalidOperation`, `DivisionByZero` and `Overflow`, and set all context limits explicitly. Round only at the output boundary.

**`pricing.py`**
```python
def dirty_from_yield(view: SettlementView, y: Decimal, freq: int) -> Decimal: ...
def pv_vector(view: SettlementView, y: Decimal, freq: int) -> tuple[Decimal, ...]: ...
def dirty_from_curve(view: SettlementView, curve: DiscountCurve,
                     times: Sequence[Decimal], z: Decimal) -> Decimal: ...
def price_from_quote(ts: BondTermSheet, view: SettlementView, quote: BondQuote,
                     curve: DiscountCurve, cfg: EngineConfig) -> PricingResult: ...
```
- With `x = ln(1+y/f)`, `P = Σ CF_i·exp(-tau_i·x)`. Require `y > -f`.
- Compute `x` once. Reuse a running discount factor for repeated `pf` increments.
- Quantise `dirty` and `accrued`, then set `clean = dirty - accrued`. For a clean quote, `dirty = clean + accrued` after gridding.
- A clean quote with more than 16 decimals is rounded to the grid.
- O(n) time and space.

**`solver.py`**
```python
def solve_x(cf: Sequence[Decimal], t: Sequence[Decimal], target: Decimal,
            x0: Decimal, cfg: EngineConfig) -> tuple[Decimal, SolverMeta]: ...
def solve_ytm(view: SettlementView, target_dirty: Decimal, freq: int,
              coupon_guess: Decimal, cfg: EngineConfig) -> tuple[Decimal, SolverMeta]: ...
def brent(g: Callable[[Decimal], Decimal], a: Decimal, b: Decimal,
          cfg: EngineConfig) -> tuple[Decimal, int]: ...
```
1. Require `target > 0`. If all `tau = 0`, return `YIELD_UNDEFINED`.
2. Solve `g(x) = ln(Σ (CF_i/target)·exp(-tau_i·x)) = 0`.
3. `g` is convex and decreasing. Newton's first step lands at or left of the root, then iterates rise monotonically. A zero coupon is linear in `x` and solves in one step.
4. `g'(x)` is minus the PV-weighted mean `tau`.
5. On a non-finite step, domain exit or iteration cap, expand a bracket from [-1, 1] within `±x_abs_max`, then run Brent.
6. No bracket raises `SolverError`.
7. Recover `y = f·(exp(x) - 1)`.

The reference solver never warm-starts from the fast path, so it stays independent. O(I·n) time, O(n) space.

**`risk.py`**
```python
@dataclass(frozen=True, slots=True)
class RiskMeasures:
    macaulay: Decimal; modified: Decimal; convexity: Decimal; dv01: Decimal
def risk_measures(view: SettlementView, y: Decimal, freq: int) -> RiskMeasures: ...
def delta_price_exact(view: SettlementView, y: Decimal, dy: Decimal, freq: int) -> Decimal: ...
```
With `w_i = PV_i/P`:
- `Dmac = Σ w_i·tau_i/f`
- `Dmod = Dmac/(1+y/f)`
- `Conv = Σ w_i·tau_i·(tau_i+1) / (f²(1+y/f)²)`
- `DV01 = Dmod·P·1e-4`

All derivatives are analytic, with no finite differencing. O(n).

### 1.4 `fast/` (Numba)

**`packing.py`**
```python
@dataclass(frozen=True, slots=True)
class PackedBatch:
    offsets: NDArray[np.int64]     # n+1, CSR
    tau: NDArray[np.float64]       # M
    log_cf: NDArray[np.float64]    # M
    t_curve: NDArray[np.float64]   # M
    log_df: NDArray[np.float64]    # M
    freq: NDArray[np.float64]      # n
    accrued: NDArray[np.float64]   # n
    quote_basis: NDArray[np.int8]  # n
    quote_value: NDArray[np.float64]
    guess_x: NDArray[np.float64]
    isins: tuple[str, ...]
def pack(views: Sequence[SettlementView], terms: Sequence[BondTermSheet],
         quotes: Sequence[BondQuote], curve: DiscountCurve,
         value_date: date) -> PackedBatch: ...
def replicate(batch: PackedBatch, n_target: int) -> PackedBatch: ...
```
- Struct-of-arrays, C-contiguous, preserving input order.
- CSR avoids padding a 1-period bond to 1,200 periods.
- Zero cash flows are omitted before taking logs.
- Dates and day counts stay in Python and are shared by both paths.
- O(M+n) time and space.

Because schedules are shared, parity **cannot** catch schedule or day-count errors. Golden vectors and the Fraction oracle must cover them.

**`kernels.py`** (`@njit(cache=False, fastmath=False, nogil=True)`, serial)
```python
def logsumexp_moments(log_cf: F64, t: F64, start: int, end: int, x: float,
                      log_target: float) -> tuple[float, float]: ...   # g, mean_t
def price_one(log_cf: F64, t: F64, start: int, end: int, x: float) -> float: ...
def price_batch_kernel(offsets: I64, log_cf: F64, tau: F64, x: F64,
                       out_dirty: F64) -> None: ...
def risk_batch_kernel(offsets: I64, log_cf: F64, tau: F64, x: F64, freq: F64,
                      out_dirty: F64, out_mac: F64, out_mod: F64,
                      out_conv: F64, out_dv01: F64) -> None: ...
```
(`F64` and `I64` are NDArray aliases.)
- Pass 1 finds `m = max(log_cf_i - log_target - t_i·x)`.
- Pass 2 Neumaier-sums `exp(term_i - m)` and its `t` moment. Then `g = m + log(S)`.
- For price, return `exp(m)·S`. This avoids intermediate overflow and handles huge `tau`.
- No allocation in loops. O(M) time, O(1) scratch per bond.

**`solver.py`**
```python
def newton_one(log_cf: F64, t: F64, start: int, end: int, log_target: float,
               x0: float, xtol: float, ftol: float, max_iter: int,
               x_abs_max: float) -> tuple[float, int, int]: ...  # x, iters, status
def brent_one(...same data, bracket and tolerance arguments...) -> tuple[float, int, int]: ...
def solve_batch(offsets: I64, log_cf: F64, t: F64, log_target: F64, x0: F64,
                xtol: float, ftol: float, newton_max: int, brent_max: int,
                x_abs_max: float, out_x: F64, out_iter: I32, out_status: I8) -> None: ...
```
- The kernel is generic. For z-spread, pass `log_cf + log_df` and `t_curve`.
- Convergence is `|dx| <= xtol·max(1,|x|)` or `|g| <= ftol`.
- If steps stall at the float noise floor, accept only when `|g| <= 1e-13`.
- Otherwise fall back to Brent, then set `FAILED` with NaN. `engine` must surface every NaN as an error.
- O(I·M) time, O(n) outputs.

**`curve.py`**
```python
def interp_log_df(t: F64, pillar_t: F64, pillar_val: F64, mode: int,
                  out: F64) -> None: ...
def curve_price_batch(offsets: I64, log_cf: F64, t_curve: F64, log_df: F64,
                      z: F64, out_dirty: F64) -> None: ...
```
Interpolation is O(M log K). Pricing is O(M). It must mirror `curves.py` extrapolation exactly.

**`elasticity.py`**
```python
def shock_grid_kernel(offsets: I64, log_cf: F64, tau: F64, x: F64, freq: F64,
                      shocks: F64, out_price: F64, out_dp: F64) -> None: ...
def demand_grid_kernel(model: I8, q0: F64, y0: F64, beta: F64, eta: F64,
                       q_max: F64, p0: F64, y: F64, price: F64,
                       out_log_q: F64) -> None: ...
```
- `dx = log1p(dy/(f+y))` and `ΔP = Σ PV_i·expm1(-tau_i·dx)`. This avoids subtracting two nearly equal prices.
- Return `ln Q`. Exponentiate only in range.
- O(S·M) time, O(S·n) output.

**`warmup.py`**
```python
def warmup(cfg: EngineConfig) -> WarmupStats: ...  # compile_ms, n_kernels
```
- Call every kernel once with a two-bond dummy batch using production dtypes and layouts.
- Include a case that forces Brent.
- Report compile time separately from latency.
- `cache=False` avoids stale or unwritable caches and accepts a compile cost on each run.

### 1.5 Top level

**`elasticity.py`** (Decimal)
```python
def quantity(p: DemandCurveParams, y: Decimal, price: Decimal, p0: Decimal) -> Decimal | None: ...
def point_elasticity(p: DemandCurveParams, y: Decimal, modified: Decimal) -> Decimal | None: ...
def arc_elasticity(q1: Decimal, q2: Decimal, p1: Decimal, p2: Decimal) -> Decimal | None: ...
def clear_market(p: DemandCurveParams, view: SettlementView, freq: int,
                 cfg: EngineConfig) -> tuple[Decimal | None, Decimal | None, ElasticityRegime, str | None]: ...
def analyze(p: DemandCurveParams, view: SettlementView, base: PricingResult,
            freq: int, cfg: EngineConfig) -> ElasticityResult: ...
```
Model definitions (confirm these). `P0` is the dirty price at `y0`.

| Model | Demand | Price elasticity `ε = dlnQ/dlnP` | Clearing at supply S |
|---|---|---|---|
| LOG_LINEAR | `ln Q = ln q0 + β(y−y0)` | `−β/Dmod` | `y = y0 + ln(S/q0)/β` |
| LOGISTIC | `Q = qmax/(1+e^(−β(y−ym)))`, with `ym` set so `Q(y0)=q0` | `−β(1−Q/qmax)/Dmod` | `y = ym − ln(qmax/S − 1)/β` |
| CONST_ELAST | `Q = q0(P/P0)^η` | `η` | `ln P = ln P0 + ln(S/q0)/η` |

- Proceeds are `R = P·Q/100`, with elasticity `1 + ε`.
- Arc elasticity uses the midpoint formula. For `|ΔP/P| < 1e-10`, return the point value.
- **ε → 0:** if `β = 0` or `η = 0`, clearing is `None`. Report `PERFECTLY_INELASTIC`, with the reason distinguishing `S == q0` (not unique) from `S != q0` (none).
- **ε → −∞:** accept large finite `η`. Clearing price tends to `P0`. Work with `ln Q`, and report `SATURATED` with `qty=None` if `|ln Q|` exceeds 700.
- Logistic `S >= qmax` gives `NO_CLEARING`.
- With an order book, clearing uses it: sort bids by ascending yield, accumulate to supply, and take the marginal yield. Report undersubscription as `NO_CLEARING`. The model still supplies elasticity. Pro-rata allocation is outside the result contract.
- `dp_first = −Dmod·P·Δy`; `dp_second = dp_first + ½·Conv·P·Δy²`; the exact repriced value is also given.
- A shock that makes `y <= −f` raises `ElasticityError`.
- Cost is O(S·n + B log B) for B bids.

**`engine.py`**
```python
@dataclass(frozen=True, slots=True)
class PreparedBond:
    terms: BondTermSheet; quote: BondQuote; view: SettlementView
def prepare(terms: Sequence[BondTermSheet], market: MarketSnapshot,
            cfg: EngineConfig) -> tuple[PreparedBond, ...]: ...
def price_reference(bonds: Sequence[PreparedBond], market: MarketSnapshot,
                    cfg: EngineConfig) -> tuple[PricingResult, ...]: ...
def price_fast(batch: PackedBatch, cfg: EngineConfig) -> FastArrays: ...
def to_results(batch: PackedBatch, arrays: FastArrays,
               cfg: EngineConfig) -> tuple[PricingResult, ...]: ...
```
- `FastArrays` is a frozen dataclass of the output arrays.
- `price_fast` is timed without Pydantic construction. `to_results` is timed separately.
- Fast results use `Decimal(repr(float))`, grid `dirty` and `accrued`, then derive `clean`.
- `MATURED` and `YIELD_UNDEFINED` are branched out before the kernels.
- With `tau = 0`, price is the undiscounted sum and yield-dependent fields are `None`.

**`parity.py`** (parity and invariants)
```python
class CheckResult(BaseModel):
    id: int; name: str; passed: bool; checked: int; skipped: int
    max_error: Decimal; worst_isin: str | None
def check_parity(ref: Sequence[PricingResult], fast: Sequence[PricingResult],
                 cfg: EngineConfig) -> CheckResult: ...
def check_invariants(bonds: Sequence[PreparedBond], ref: Sequence[PricingResult],
                     cfg: EngineConfig) -> tuple[CheckResult, ...]: ...
```
- Parity covers dirty, clean and accrued at ≤1e-9. A solved-yield difference is converted to price as `|Δy|·Dmod·P`.
- Above `parity_max_dirty`, raise `PrecisionError`. float64 cannot reliably support an absolute bound there, and the tolerance is never silently relaxed.
- Par check: synthesise `y = coupon` only for bonds meeting K.
- Monotonicity and convexity: check analytic signs plus a ±1bp Decimal bump. Skip bonds with no positive `tau`.
- Determinism: reprice the reference twice and compare strings. Cross-arch comparison needs both platforms in testing.
- A check with `checked == 0` fails the run, so it cannot pass vacuously.
- O(M) for fixed bumps.

**`io.py`**
```python
def generate_sample(cfg: EngineConfig) -> tuple[tuple[BondTermSheet, ...], MarketSnapshot]: ...
def load_inputs(directory: Path) -> tuple[tuple[BondTermSheet, ...], MarketSnapshot]: ...
def canonical_json(obj: object) -> str: ...
def write_json_atomic(path: Path, obj: object) -> None: ...
def sha256_of(obj: object) -> str: ...
```
- Generate with `random.Random(seed)` integer draws converted to Decimals. Use no float transcendentals.
- Canonical JSON uses sorted keys, fixed separators, Decimals as strings and `allow_nan=False`.
- Writes use a temporary file followed by `os.replace`.
- O(total input size).

**`report.py`**
```python
def runtime_metadata() -> dict[str, str | int]: ...
def latency_stats(samples_ns: Sequence[int], n_items: int) -> dict[str, float]: ...
def build_report(run: RunArtifacts, cfg: EngineConfig) -> dict[str, object]: ...
def render_table(report: Mapping[str, object]) -> str: ...
```
`RunArtifacts` is a frozen dataclass defined here, holding results, checks, timings and input hashes. Report cost is O(results + R log R).

## 2. Generalisation guardrails

| Naive assumption | Parameterised handling |
|---|---|
| 365-day year | `day_count` dispatch. Curve time is separately defined. |
| Semi-annual coupons | `freq` drives schedule, compounding and risk. |
| Integer or equal periods | Fractional `tau` built from `pf`, including stubs. |
| Positive yields | Domain is `y > -f`, with signed brackets. |
| Upward-sloping curve, DF ≤ 1 | No monotonicity requirement on rates or DFs. |
| Static holiday calendar | Per-term-sheet holidays. Missing holidays mean weekends only. |
| Iterative month rolling | Offsets from a fixed anchor. |
| Always end-of-month, or never | Explicit `eom`. |
| Bullet at 100 | `amort` and `redemption`. |
| One coupon rate | `steps`. |
| Accrued ≥ 0 | Ex-div accrual can be negative. |
| Short maturities | CSR arrays, log-space discounting, `max_periods`. |
| Duration is enough for shocks | Exact repricing beside first and second order. |
| Fixed linear demand slope | Three parameterised models plus order book. |
| Clearing always exists | `NO_CLEARING` and nullable results. |
| Today is the valuation date | Explicit `value_date`. |
| Currency implies convention | `ccy` is a label only. All conventions are explicit. |

Out of scope: floating, inflation-linked, callable or puttable bonds, negative coupons and defaulted bonds. Reject these; never approximate them.

## 3. Orchestration and CLI

```
PYTHONPATH=src python -m yubi_bond run --seed 20261205 --out artifacts/report.json
```
Optional flags: `--input DIR`, `--batch-size`, `--repeats`, `--value-date`. In Docker, set `PYTHONPATH=/app/src`, so no unpinned build backend is needed.

1. Parse config. Verify `PYTHONHASHSEED` and `NUMBA_CPU_NAME`, which must be set before Python and Numba start.
2. Generate or load the portfolio and snapshot, validate, and hash the inputs.
3. `prepare`: calendar, schedule, cash flows and settlement view.
4. Run the Decimal audit on all sample bonds.
5. Pack, warm up, then run the fast path on the same bonds.
6. Replicate to `batch_size` and benchmark `repeats` times with `perf_counter_ns`.
7. Run Decimal elasticity analysis and the fast shock grid, and compare their prices.
8. Run parity and invariant checks.
9. Write the report, even on check failure. Print the table and return the exit code.

The sample must deliberately include every day count and frequency, a zero, a 100Y bond, a negative yield, a leap/EOM schedule, an odd stub, amortisation, a step-up, ex-div, settlement on issue and on maturity, flat and inverted curve tests, and all three demand models with both elasticity extremes. One snapshot has one curve, so flat and inverted variants are additional in-run scenarios. Malformed inputs belong in tests, not the passing sample.

**Time budget (targets):** import and generation under 5s, JIT under 40s, Decimal audit and elasticity under 20s, benchmark under 20s. Emulated architectures may be much slower, so measure natively and emulated. If over budget, reduce `repeats` before `batch_size`, never audit coverage.

Outside `src/`: the hash-locked requirements must include transitive dependencies with wheel hashes for both architectures, and the image digest placeholder must be filled.

## 4. Reporting

Terminal layout (placeholders, not results):
```
YUBI BOND  seed=…  bonds=64  arch=…
CHECK                 CHECKED  SKIPPED  MAX_ERR   STATUS
1 clean+accrued             …        …        …   PASS/FAIL
… (invariants 2–5, 7)
6 parity                    …        …        …   PASS/FAIL
PATH        BONDS   p50_ms  p95_ms  p99_ms  bonds/s
reference       …
fast            …
elasticity  regimes=…  no_clearing=…
RESULT: PASS|FAIL   report=artifacts/report.json
```

`artifacts/report.json`:
```
schema_version
deterministic:
  config, input_sha256
  reference_results[]        # Decimal strings
  elasticity[]               # curves and shocks
  results_sha256             # hashes the three entries above plus inputs
checks[]                     # includes parity
fast:
  results[]                  # excluded from the bit-exact hash
runtime:
  arch, os, cpu_count, python, numpy, numba, llvmlite, numba_cpu_name
  warmup_ms, total_s
  latency {reference, fast_price, fast_ytm, fast_risk, shock_grid}: p50/p95/p99
  throughput_bonds_per_s, cashflows_per_s
status, errors[]
```
Percentiles are over repeated batch timings; per-bond figures are labelled as amortised. With 30 repeats, p99 is essentially the maximum.

## HANDOFF_SPEC_2

```yaml
HANDOFF_SPEC_2:
  cli: "PYTHONPATH=src python -m yubi_bond run --seed 20261205 --out artifacts/report.json"
  signatures:
    cli: "main(argv)->int"
    config: "EngineConfig(...)"
    enums/exceptions: "StrEnums; YubiPricingError(message,*,isin,context)"
    contracts: "frozen models; floats rejected"
    calendars: "Calendar.adjust(d,bdc)"
    daycount: "year_fraction/period_fraction(d1,d2,convention,*,freq,quasi,eom,maturity)->Decimal"
    schedule: "build_schedule(ts,cal)"
    cashflows: "build_cashflows(ts,periods); settlement_view(ts,flows,periods,settle)"
    curves: "DiscountCurve(spec).df(t)"
    elasticity: "analyze(p,view,base,freq,cfg)"
    engine: "prepare(terms,market,cfg); price_reference(bonds,market,cfg); price_fast(batch,cfg); to_results(batch,arrays,cfg)"
    parity: "check_parity(ref,fast,cfg); check_invariants(bonds,ref,cfg)"
    io: "generate_sample(cfg); load_inputs(dir); write_json_atomic(path,obj)"
    report: "build_report(run,cfg); render_table(report)"
    ref: "make_context(prec); dirty_from_yield(view,y,freq); solve_ytm(view,target,freq,guess,cfg); risk_measures(view,y,freq)"
    fast: "pack(views,terms,quotes,curve,value_date); price_batch_kernel(...); solve_batch(...); curve_price_batch(...); shock_grid_kernel(...); warmup(cfg)"
  tunables:
    run: [seed, value_date, n_sample_bonds=64, batch_size=100000, repeats=30, shocks_bp]
    numeric: [decimal_prec=50, output_grid=1e-16, newton_max_iter=50, brent_max_iter=200, bracket_max_expand=64, ytm_xtol_float=1e-15, ytm_ftol_float=1e-15, ytm_ftol_decimal=1e-40, x_abs_max=50, max_periods=2400]
    gates: [parity_tol=1e-9, parity_max_dirty=1e5, cross_arch_rtol=1e-13]
  attack:
    1: "30/360, Feb/leap/EOM, stubs: w clamp; tau=0 one day before maturity"
    2: "Ex-div boundaries, negative accrued, settlement at issue/maturity"
    3: "50-100Y, zeros, y near -freq: overflow, solver fallback, parity price ceiling"
    4: "Cross-arch and ill-conditioned short-dated yields; Decimal bit-exactness"
    5: "Elasticity 0/huge, no clearing, exponent overflow, tiny arc moves"
    6: "Cold JIT/emulation under 3 minutes; recompilation from dtype/layout mismatch"
  confirm: "lag meaning, demand formulas, curve conventions, relative float tolerance, par-identity scope"
```