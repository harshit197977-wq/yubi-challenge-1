# yubi-bond — High-Precision Bond Pricing Engine

`yubi-bond` is a deterministic, dual-path fixed-income analytics engine pairing a 50-digit `Decimal` reference path with `@njit(cache=True, fastmath=False, nogil=True)` `float64` Numba kernels for bond pricing, YTM solving, zero-curve discounting, risk sensitivities, and demand elasticity.

---

## Quick Start

### Docker (Pinned Multi-Arch Image, Offline Execution)

```bash
# Build pinned image with pre-baked /opt/numba_cache as non-root UID 10001
docker build --no-cache -t yubi-bond .

# Run full offline suite (--network none) under the 120s budget guard
docker run --rm --network none yubi-bond

# Persist JSON/XML artifacts on host (world-readable 0644 files)
mkdir -p artifacts && docker run --rm --network none -v "$PWD/artifacts:/app/artifacts" yubi-bond
```

### Local Python 3.12 Reproduction (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r requirements.txt -r requirements-dev.txt
$env:PYTHONPATH="src"; $env:PYTHONHASHSEED="0"; $env:NUMBA_CPU_NAME="generic"

# 1. Full test suite (CI Hypothesis profile, excluding perf guards)
.\.venv\Scripts\python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=ci -m "not perf" --junitxml=artifacts/junit.xml

# 2. Spec CLI pipeline (64-bond audit + 100k x 30 batch + elasticity + invariants/parity)
.\.venv\Scripts\python -m yubi_bond run --seed 20261205 --out artifacts/report.json

# 3. Extended benchmarks, environment capture, and 10k parity audit
.\.venv\Scripts\python scripts/bench_extended.py --seed 20261205 --out artifacts

# 4. Numba JIT layout & zero-recompilation guard
.\.venv\Scripts\python -m pytest tests/perf -q -p no:cacheprovider -m perf
```

---

## Architecture

```
 JSON inputs / deterministic SeedSequence(20261205) generator (integers -> Decimal)
        |
   Frozen Pydantic v2 contracts (floats/bools/NaN rejected -> DataContractError)
        |
   Calendar -> Schedule -> DayCount -> CashFlows -> SettlementView
        |
        +------------------------------------+
        |                                    |
  REFERENCE PATH                       FAST PATH
  Decimal (prec=50, ROUND_HALF_EVEN)   pack() -> C-contiguous CSR float64/int64
  quantized to 1e-16 grid              Numba @njit (cache=True, fastmath=False, nogil=True)
  price / Newton+Brent YTM / risk      price / YTM / curve / shock_grid + demand_grid
  elasticity & order-book clearing           |
        |                                    |
        +---------> parity + invariants <----+
                    gate: <= 1e-9/100 (dirty <= 1e5), else rel 1e-13
                            |
           Atomic 0644 JSON (report.json, environment.json, bench_extended.json)
```

---

## CLI Commands & Sample Output

Primary public CLI entrypoint:

```bash
PYTHONPATH=src python -m yubi_bond run --seed 20261205 --out artifacts/report.json
```

Optional CLI flags: `--input DIR`, `--batch-size N`, `--repeats R`, `--value-date YYYY-MM-DD`.  
Extended benchmark & 10k parity runner:

```bash
PYTHONPATH=src python scripts/bench_extended.py --seed 20261205 --out artifacts
```

Observed terminal summary from Linux Docker CI (`Docker Verification #2`, commit `a85455c`):

```text
YUBI BOND  seed=20261205  bonds=64  arch=x86_64
CHECK                     CHECKED  SKIPPED        MAX_ERR   STATUS
1 clean+accrued=dirty          64        0              0     PASS
2 par_identity                 30       34              0     PASS
3 monotonicity                 63        1              0     PASS
4 convexity                    63        1              0     PASS
5 daycount_bounds              63        1 0.01666666666... PASS
6 parity                       64        0       9.12E-14     PASS
7 determinism                  64        0              0     PASS
PATH            BONDS     p50_ms     p95_ms     p99_ms      bonds/s
fast           100000    576.890        ...        ...     173342.0
elasticity  analyzed=6  no_clearing=1
RESULT: PASS
```

---

## Supported Conventions & Explicit Non-Goals

- **Day counts:** `ACT/ACT ICMA`, `ACT/ACT ISDA`, `ACT/365F`, `ACT/360`, `30/360 BOND`, `30E/360`, `30/360 US`.
- **Coupons & amortization:** `FIXED`, `ZERO` (`freq=0` or periodic), `STEP` (interior sub-interval splitting), `amort` (`pct_of_face <= 100`), custom `redemption`.
- **Schedules & lags:** Index-anchored `add_months` (no 31st-to-28th drift), `eom`, `NONE`/`SHORT_FIRST`/`LONG_FIRST`/`SHORT_LAST`/`LONG_LAST` stubs, `UNADJUSTED`/`FOLLOWING`/`MODIFIED_FOLLOWING`/`PRECEDING` BDC, `Lag(ex_div_days, payment_lag_days)` in business days, `value_date == settlement == curve.as_of`.
- **Final-day & `30/360 BOND` edge case:** Street compounded convention `(1 + y/f)^(-tau)` with `tau = pf(settle, maturity)` in the final period; under `30/360 BOND` when `settle` is the 30th and `maturity` is the 31st, `tau == 0` prices with discount factor `1` (`D_mod = 0`) and returns `YIELD_UNDEFINED` / typed elasticity regime.
- **Curves & quotes:** Continuously compounded zero rates, `ACT/365F` curve time, `LOG_LINEAR_DF` or `LINEAR_ZERO` interpolation, flat-zero extrapolation; `CLEAN`, `DIRTY`, `YIELD`, `Z_SPREAD` quotes.
- **Demand elasticity:** `LOG_LINEAR`, `LOGISTIC`, `CONST_ELAST` (`Q = q0 * (P/P0)^(-eta)`, `eta >= 0`, `eps_d = -(dlnQ/dy)/D_mod <= 0`, `dQ/dy > 0`), plus ascending-yield order-book clearing (`NO_CLEARING`, `SATURATED`, `PERFECTLY_INELASTIC` regimes).
- **Explicit non-goals (rejected at boundary):** Python/JSON floats or booleans in `Decimal` fields, floating-rate notes, inflation-linked bonds, callable/puttable options, negative coupons, and defaulted bonds.

---

## Invariants & Test Map

| Invariant / Check | Verification Target | Enforcement |
|---|---|---|
| `I1` Clean + Accrued == Dirty | `TestI1`, `parity.py` | Exact `Decimal` equality on `1e-16` grid; float `<= 4e-14` |
| `I2` Par identity (`y == c => Clean == 100`) | `TestI2`, `test_vectors.py` | Fixed bullets on coupon dates with `pf == 1`, `alpha == 1/f`, `redemption == 100` |
| `I3` Strict monotonicity (`dP/dy < 0`) | `TestI3`, `parity.py` | Scoped to `tau > 0` across `[-5%, 60%]` grid and analytic sign |
| `I4` Strict convexity (`d2P/dy2 > 0`) | `TestI4`, `parity.py` | Scoped to `tau > 0`; analytic vs finite difference `rtol <= 1e-6` |
| `I5` Day-count additivity & bounds | `TestI5`, `test_daycount.py` (`TestAttack1`) | Exact ACT additivity (`1e-48`); 400+ date pairs vs `tests/oracle/fraction_oracle.py` |
| `I6` Decimal–Numba parity | `TestI6`, `bench_extended.py` | `<= 1e-9` per 100 for `dirty <= 1e5`; `<= 1e-13` relative above `1e5` |
| `I7` Deterministic reproducibility | `TestI7`, `test_generator.py`, `test_cli_e2e.py` | Bit-exact `Decimal` SHA-256 across `PYTHONHASHSEED in {0,1,2}`; float `rtol <= 1e-13` |
| `E1`–`E4` Demand elasticity & shocks | `TestElasticity`, `test_elasticity.py` (`TestAttack5`) | `dQ/dy > 0`, `eps_d <= 0`, proceeds `1 + eps_d`, clearing, Taylor `O(|dy|^3)`, Numba parity |
| Adversarial & JIT guards | `TestAttack2`, `TestAttack3`, `test_validation.py`, `test_jit.py` | Ex-div, `-freq + 1e-6`, `max_periods=2400/2401`, zero Numba recompilation |

---

## Benchmarks (Linux Docker CI Verification #2)

Measured on commit `a85455cb72f29a38cfac9600b8e8d330b7b70bec` in `python:3.12.7-slim` (`4-vCPU Intel Xeon Platinum 8370C @ 2.80GHz`, `15.98 GB RAM`, `NUMBA_CPU_NAME=generic`):

- **Docker `--no-cache` build:** `29s`; **full offline `--network none` run (`scripts/run_all.sh`):** `111s` (`< 120s` guard, `< 180s` hard limit).
- **Cold JIT compile vs warm `/opt/numba_cache` load:** `2.961s` vs `0.145s`.
- **Single-bond latency (20k calls):** `0.76 us` p50 (`95% CI 0.76–0.76`), `0.80 us` p95, `0.83 us` p99.
- **Batch throughput (30 repeats):** `171,468 bonds/s` (`10k`, IQR `879`); `173,342 bonds/s` (`100k`, IQR `603`).
- **Speedup vs 50-digit Decimal (1,000-bond subsample):** `280.2x` batch, `2,237.4x` single.
- **10k Decimal–Numba parity:** max error `1.698E-13` (worst ISIN `YB0000007606`, `10,000` checked, gate `<= 1e-9` `PASS`).
- **Peak memory & bottleneck:** `1,180.6 MB` RSS (`tracemalloc` `50.7 MB`); measured bottleneck `numba_100k_repeats_s (17.331s)`.

---

## Determinism & Tolerances

- Scoped `localcontext()` with `prec=50`, `ROUND_HALF_EVEN`, traps on `InvalidOperation`, `DivisionByZero`, and `Overflow`; outputs quantized to `Decimal("1e-16")`.
- `PYTHONHASHSEED=0`, `NUMBA_CPU_NAME=generic`, `fastmath=False`, `nogil=True`, `SeedSequence(20261205)` integer draws only, zero `datetime.today()` calls.
- Atomic JSON writes (`write_json_atomic`) apply `os.chmod(..., 0o644)` before `os.replace` so host bind-mount readers never hit `EACCES`.

---

## Repository Layout

- `src/yubi_bond/`: core pricing, schedules, daycount, curves, elasticity, `contracts/`, `ref/` (Decimal oracle), `fast/` (Numba kernels + `warmup.py`), `engine.py`, `parity.py`, `io.py`, `report.py`, `cli.py`.
- `tests/`: `conftest.py`, `tolerances.py`, `strategies.py`, `oracle/fraction_oracle.py`, `golden/`, `unit/`, `property/`, `integration/`, `perf/`.
- `scripts/`: `run_all.sh`, `bench_extended.py`.
- Root build/lock files: `Dockerfile`, `Makefile`, `pyproject.toml`, `requirements.txt`, `requirements-dev.txt`, `.gitattributes`, `.gitignore`, `.dockerignore`.

---

## Submission Defense Summary

See [SUBMISSION.md](SUBMISSION.md) for the concise technical defense and AI assistance audit log.
