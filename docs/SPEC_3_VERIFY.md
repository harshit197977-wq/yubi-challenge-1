# HANDOFF_SPEC_3 Verification & DevOps Plan: yubi-challenge-1

**Scope notes**
- HANDOFF_SPEC_2 was not filled in (the placeholder is still there). I assumed only what HANDOFF_SPEC_1 declares: `elasticity`, `DemandCurveParams` and `ElasticityResult`. Where I add elasticity invariants, they are labelled **E1-E4 (proposed additions)**, not spec invariants.
- Fix two items in HANDOFF_SPEC_1 before submission. The image line still contains `@sha256:<manifest-list-digest>`, a placeholder that breaks the build and counts as an unpinned dependency. The `_main_` entry should be `__main__`.
- Interpretations I made explicit:
  - I5's "≤3/360" is read as `|30/360 yearfrac − actual_days/360| ≤ 3/360`.
  - I2 is exact only for conventions where the accrual fraction per regular period is exactly 1/freq (30/360 family, ACT/ACT ICMA). For ACT/360 and ACT/365F I assert against the oracle-computed deviation instead.

---

## 1. Invariant Proof Suite (`tests/`)

### 1.1 Global test settings (`conftest.py`)
```python
settings.register_profile("ci", max_examples=150, derandomize=True, deadline=None,
                          database=None, suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("deep", max_examples=2000, derandomize=True, deadline=None, database=None)
```
- `make test` runs the `ci` profile. `make test-deep` runs the `deep` profile and is outside the 120s budget.
- `derandomize=True` plus `PYTHONHASHSEED=0` means the same examples are generated on every run and architecture.
- Decimal context: `prec=50`, `ROUND_HALF_EVEN`, set once in `ref/decimal_ctx.py`. A fixture asserts the context is restored after every test.
- Tolerance constants live in one file, `tests/tolerances.py`, so the evaluator can audit them in one place.

### 1.2 Invariant → test mapping

| # | Invariant | File | Tests (pytest + hypothesis) | Exact assertion / tolerance |
|---|---|---|---|---|
| I1 | Clean + Accrued == Dirty, 1e-16 grid | `property/test_invariants.py::TestI1` | `test_i1_decimal_exact` (hypothesis over `bond_strategy × yield × settle`); `test_i1_grid`; `test_i1_float` | Decimal: `clean + accrued == dirty` (exact `==`) and every price field satisfies `x == x.quantize(Decimal('1e-16'))`. Numba: `abs(c+a-d) <= 4e-14` (about 3 ulp at 100). |
| I2 | Par identity | `property/test_invariants.py::TestI2`, `golden/test_vectors.py::test_par_oracle` | `test_par_exact_icma_30360`: strategy forces settle on a coupon date, regular periods, y == c, convention in {30/360 variants, ACT/ACT ICMA}. `test_par_other_conventions`: ACT/360 and ACT/365F. | Decimal clean == `Decimal(100)` exactly on the grid. Numba: `abs(clean-100) <= 1e-11`. ACT/360 and ACT/365F: `abs(clean - oracle_clean) <= 1e-16`, where the oracle is the Fraction price using the actual accrual fractions. |
| I3 | Strict monotonicity dP/dy < 0 | `property/test_invariants.py::TestI3` | `test_i3_strict_decimal`; `test_i3_numba`; `test_i3_analytic_sign` | Decimal: on a 25-point grid y ∈ [−5%, 60%], `P(y_i) > P(y_{i+1})` strictly. Numba: same strictness where P > 1e-6, otherwise on `log(P)`. The analytic first derivative, `-dv01`, and modified duration are all strictly signed. |
| I4 | Strict convexity d²P/dy² > 0 | `property/test_invariants.py::TestI4` | `test_i4_second_difference`; `test_i4_reported_convexity`; `test_i4_fd_matches_analytic` | Decimal: `P(y-h)+P(y+h)-2P(y) > 0` with h = 1e-4. Reported convexity > 0. Analytic vs finite-difference convexity: relative difference ≤ 1e-6. |
| I5 | Day-count additivity and bounds | `unit/test_daycount.py`, `property/test_invariants.py::TestI5` | `test_act_additivity` (ACT/365F, ACT/360, ACT/ACT ISDA); `test_30360_bound`; `test_pf_full_is_one` (every convention × freq, including ICMA regular periods and leap years); `test_act_exact_fraction` | Additivity `yf(a,c) == yf(a,b)+yf(b,c)` is exact for ACT bases (Fraction equality; Decimal at 1e-40). 30/360: `abs(yf - days/360) <= 3/360` and `yf >= 0`. `pf(full period) == 1` exactly. |
| I6 | Decimal–Numba parity | `property/test_invariants.py::TestI6`, `integration/test_cli_e2e.py::test_parity_report` | `test_i6_price_parity`; `test_i6_derivative_parity` (duration, convexity, dv01, scaled per 100 par); `test_i6_ytm_certificate` | `abs(P_dec - P_nb) <= 1e-9` per 100 par on clean, accrued and dirty. Greeks: relative ≤ 1e-9 (absolute 1e-9 when |value| < 1). **YTM certificate:** `abs(P_dec(y_numba) - P_target) <= 1e-9`. This needs no iterative Decimal solve, so it can run on the full 10k batch. |
| I7 | Determinism | `property/test_invariants.py::TestI7`, `golden/test_vectors.py` | `test_i7_bitexact_subprocess` (3 fresh subprocesses with `PYTHONHASHSEED` ∈ {0,1,2}); `test_i7_golden_hash`; `test_i7_float_golden` | The SHA-256 of canonical Decimal output strings equals the committed `golden/decimal_sha256.txt` (bit-exact, arch-independent). Float outputs vs `golden/float_vectors.json` (generated on amd64): relative error ≤ 1e-13. The same test files are run on arm64 (see §4.4). |

The proposed elasticity invariants go in `property/test_invariants.py::TestElasticity`:
- **E1:** demand is monotonically non-increasing in y for every model (LOG_LINEAR, LOGISTIC, CONST_ELAST), checked on a hypothesis-generated grid.
- **E2:** the proceeds-elasticity identity `ε_proceeds == 1 + ε_point`, to 1e-12.
- **E3:** at the clearing yield, `|Q_d(y*) − supply_qty| ≤ 1e-10 · supply_qty`.
- **E4:** the second-order Taylor `dP` approximation vs full repricing satisfies `err ≤ C·|dy|³` with an explicit C bound (checked with |dy| ∈ {1bp, 10bp}), and the Decimal and Numba elasticity outputs match to 1e-9.

### 1.3 Closed-form analytical oracles (`oracle/fraction_oracle.py`, pure `fractions.Fraction`, shares no code with `ref/`)

| Case | Oracle | Test (`golden/test_vectors.py`) |
|---|---|---|
| Par bond (30/360, ACT/ACT ICMA; freq 1, 2, 4, 12) | clean = 100 | `abs(clean - 100) == 0` on the grid |
| Zero-coupon, n periods | P = 100·(1 + y/f)^(−n) (exact Fraction → rounded to the grid) | Decimal ≤ 1e-16; Numba ≤ 1e-11 relative |
| Annuity bond, integer periods | P = c/y·(1 − v^N) + 100·v^N, v = 1/(1 + y/f), exact Fraction | Decimal ≤ 1e-16; Numba ≤ 1e-9 |
| Near-perpetuity (100Y at 1 and 2 coupons per year, and a 1000-period stress case) | The annuity formula, plus the limit check `abs(P - c/y) <= 100·v^N + 1e-12` | Decimal ≤ 1e-16; the limit check is explicit |
| Leap-year ACT/ACT ICMA stub | Accrued = c/f · (days_elapsed / days_in_period). Cases: 15-Feb-2024→15-Aug-2024 with settle 29-Feb-2024 (period 182 days, elapsed 14); 31-Aug-2023→28/29-Feb-2024 EOM; short first stub; long first stub (quasi-coupon notional date) | Fraction equality, then quantize. Assert `pf` for short and long stubs equals the oracle (e.g. 14/182 and 1 + x/y). |
| Settle one day before maturity | clean = (100 + c/f) / (1 + y·pf/f) − accrued | Exact vs oracle |

### 1.4 Round-trip identity (`property/test_invariants.py::TestRoundTrip`)
- **Price → YTM → price.** The hypothesis strategy generates a bond and a yield y₀ ∈ [−2%, 60%], prices it, solves for y₁, and reprices.
  - Decimal: `abs(P(y₁) − P(y₀)) <= 1e-12` and `abs(y₁ − y₀) <= 1e-13 / max(1, |dv01_per_unit|)`.
  - Numba: `abs(P(y₁) − P_target) <= 1e-10`, with the yield tolerance scaled by `1/|dP/dy|` so ultra-long and zero-coupon bonds are not judged by an ill-conditioned y-space.
- **YTM → price → YTM** is also run, with the same bounds and the solver's convergence metadata asserted: `iterations <= 100` and `converged is True`.
- **Solver failure path.** An unreachable target price (P ≤ 0, or P above the zero-yield price) must raise `SolverError` with the bracket recorded. It must never return a silent NaN.

### 1.5 Failure injection (`unit/test_validation.py`)
`pytest.mark.parametrize` over a table of `(mutation, expected_exception, expected_code)`:

| Mutation | Raises |
|---|---|
| `maturity == issue`, `maturity < issue`, `first_coupon > maturity`, `first_coupon < issue` | `ScheduleError` or `DataContractError` |
| `face = 0`, `face < 0`, `face = NaN` / `inf` | `DataContractError` |
| `day_count = "ACT/999"`, `""`, `None` | `DayCountError` (enum parse) |
| `freq ∈ {0, 5, −1}`, negative coupon rate where unsupported | `DataContractError` |
| Curve dates non-monotonic or duplicated; `zero_rates` and `discount_factors` both supplied or both missing | `DataContractError` |
| Settle after maturity; `stub` incompatible with the dates | `ScheduleError` |
| Demand `beta < 0`, `q_max <= 0` | `ElasticityError` |
| Decimal/float precision breach injected via monkeypatch | `PrecisionError` or `ParityError` |

Three assertions per case:
1. `with pytest.raises(ExpectedType) as e` (the type is exact, and all of them subclass `YubiPricingError`).
2. The `e.value.code` and `e.value.field` are the expected strings.
3. A second call returns an identical `(type, code, str(e))` triple, which proves determinism.

Pydantic's `ValidationError` is wrapped into `DataContractError` at the boundary. One test asserts that no raw `pydantic.ValidationError` or `ValueError` escapes the public API.

---

## 2. Synthetic & Adversarial Data Generator (`yubi_bond/io/generate.py`, also importable by `tests/strategies.py`)

**Determinism rules**
- One root `np.random.SeedSequence(20250101)` is spawned per workload (`.spawn(3)`), so changing one workload never perturbs another.
- Each bond's randomness comes from `Generator(PCG64(child))`. All draws are **integers** (`integers()`), which are bit-identical across architectures. Decimal values (coupon, face, yield) are built from integers in bps or 1e-8 units, never via float rounding.
- Dates come from integer ordinal arithmetic, not `dateutil`. There are no static lookup tables: calendars are rule-generated (weekends plus rule-based fixed-date holidays seeded per currency id).
- Each workload emits a canonical JSON and a SHA-256. The digest is asserted in `unit/test_generator.py`, so any drift fails loudly.

**Workload A: baseline (10,000 bonds, ~45% of the time budget is not spent here)**
- Stratified round-robin over day-count (30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA) × frequency (1, 2, 4, 12) × coupon type (fixed, zero, step-up), so every cell has ≥ 100 bonds.
- Tenors 0.25-30Y, coupons 0-12%, yields 0-15%, issue dates over the previous 10Y, settlement offset by 0-5 days of a random weekday lag.
- Roughly 15% of bonds have odd stubs, 10% are EOM-flagged, and 5% are amortizing.
- It also emits 200 elasticity scenarios (all three demand models, shocks ±1/10/50 bp).

**Workload B: regime shifts**

| Bucket (n) | Parameters |
|---|---|
| Deeply inverted curve (500) | Short zero 18%, long 2%; the curve is built from integer bp pillars, with a monotonic-date check |
| Negative-yield sovereigns (500) | y ∈ [−2%, 0%], coupons 0-1%, some zero-coupons, 1-30Y |
| Distressed high yield (500) | Coupons 40-60%, y 30-90%, 1-10Y |
| Ultra-long (200) | 100Y strips, near-zero y (±10 bp), coupons 0-8%, up to 1,200 periods monthly |

**Workload C: adversarial edge cases (about 300 cases, enumerated and generated)**
- Feb-29 issue/maturity/first-coupon/settle, with leap-to-non-leap and non-leap-to-leap periods, and EOM rolling from 28-Feb vs 29-Feb.
- Settlement 1 day before maturity, on the maturity date (which should raise a typed error or return a defined zero-accrual result per the spec), and on a coupon date.
- Short and long first and last stubs, plus a stub shorter than one day of accrual.
- Zero-coupon step-ups: 0%→5% at a single date, and many tiny steps.
- Elasticity cliff shocks: LOGISTIC at the steepness extremes, `q_max` below supply, a shock of ±5000 bp, and a shock that crosses zero yield. These must produce a regime classification or a typed `ElasticityError`, never NaN.
- **Invalid-input fuzz set:** 100 mutated term sheets, all required to raise a typed error (reusing §1.5).

---

## 3. Benchmark Harness (`tests/perf/test_throughput.py` + `yubi_bond/report`, command `python -m yubi_bond.cli benchmark`)

### 3.1 Environment capture, written to `out/environment.json` and rendered as Markdown for SUBMISSION.md §6
`platform.machine()`, `platform.platform()`, `os.cpu_count()` and `len(os.sched_getaffinity(0))`, the cgroup CPU quota (`/sys/fs/cgroup/cpu.max`), the model name from `/proc/cpuinfo` (arm64 falls back to the `lscpu` fields), MemTotal from `/proc/meminfo`, the cgroup memory limit, and the Python, NumPy, Numba, llvmlite, pydantic and Decimal context versions. It also records `NUMBA_CPU_NAME`, `NUMBA_NUM_THREADS`, the image digest, the git commit and the generator digests. No dependency on `psutil`.

### 3.2 Warmup protocol (transparent, reported both ways)
1. **Cold start A, empty cache.** A fresh subprocess runs with `NUMBA_CACHE_DIR=$(mktemp -d)`. It records `import` time, then the **first-call JIT time per kernel** (price, solver, curve, elasticity) via `perf_counter_ns` around the first call. Reported as `jit_cold_compile_s`.
2. **Cold start B, warm disk cache.** A second fresh subprocess with the image's baked cache reports `jit_cache_load_s`. The difference shows the value of the cache.
3. **Steady-state warmup.** 3 calls per kernel signature, then 20 untimed batch runs. Timing begins only after both steps. The first 1,000 single-bond samples are also discarded.
4. `gc.disable()` and `gc.collect()` before each timed section, with CPU affinity left unchanged (documented).
5. Cold and steady numbers are published side by side. Steady-state numbers are never presented as cold-start numbers.

### 3.3 Metrics
| Metric | Method | Output |
|---|---|---|
| Single-bond latency | 20,000 calls of the Numba price kernel on a pre-packed single-element array, timed with `perf_counter_ns`, converted to µs | p50 / p95 / p99 / max, plus a 95% bootstrap CI (1,000 resamples, seed 7) for p50 and p99 |
| Batch throughput | 10k batch (15 repeats) and 100k batch (7 repeats). The 100k batch is generated by the same seeded generator at n = 100,000 | Median and IQR bonds/sec, plus min/max |
| Memory peak | Each phase in a separate subprocess. `resource.getrusage(RUSAGE_SELF).ru_maxrss` (KB on Linux → MB) is the RSS peak. `tracemalloc` peak is also reported for the Python heap. | Both numbers, labelled, because tracemalloc does not see Numba/NRT allocations |
| Speedup vs Decimal | Decimal reference on a fixed stratified 1,000-bond subsample (same bonds, same yields). Speedup = Decimal µs/bond (median over 3 repeats) ÷ Numba batch µs/bond (median). A single-call speedup is also given. | Both speedup factors, with the Decimal subsample size stated |
| Max numerical parity error (10k) | Decimal reference re-pricing of **all 10,000** bonds from the given yields (non-iterative), comparing clean, accrued, dirty, durations, convexity and dv01. The YTM certificate in §1.2/I6 covers the solver across all 10k. | Max abs error, the index and ISIN of the worst bond, and the 99.9th percentile |

The 3 metrics above get a hard-fail gate in the report step: `max_parity_err <= 1e-9` or the run exits non-zero. No throughput threshold is enforced as a gate, because the hardware is unknown. Throughput and latency are reported, not asserted, and `tests/perf/` only asserts sanity (outputs are finite, and batch time scales roughly linearly).

---

## 4. Container & One-Command Runner

### 4.1 `requirements.txt` / `requirements-dev.txt`
Generated once with `pip-compile --generate-hashes --allow-unsafe`. Hashes must cover **both** `manylinux_x86_64` and `manylinux_aarch64` wheels (pip-compile does this by default), because the install uses `--require-hashes` and `--only-binary=:all:`.
```
numpy==2.0.2
numba==0.60.0
llvmlite==0.43.0
pydantic==2.9.2
pydantic_core==2.23.4
annotated-types==0.7.0
typing_extensions==4.12.2
```
`requirements-dev.txt` adds `pytest==8.3.3`, `hypothesis==6.115.3`, `attrs`, `sortedcontainers`, `iniconfig`, `packaging` and `pluggy`, each pinned to an exact version with hashes. Check once that each dev package has a wheel for both architectures. Every transitive dependency must be listed: `--require-hashes` fails on any unlisted one, which is what we want.

### 4.2 Dockerfile
```dockerfile
# syntax=docker/dockerfile:1.7
ARG PY_IMAGE=python:3.12.7-slim@sha256:<RESOLVE-MANIFEST-LIST-DIGEST>
FROM ${PY_IMAGE}

ENV PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NUMBA_CPU_NAME=generic \
    NUMBA_CACHE_DIR=/opt/numba_cache \
    PYTHONPATH=/app/src

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin yubi \
 && mkdir -p /app /opt/numba_cache /app/out \
 && chown -R yubi:yubi /app /opt/numba_cache

WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install --only-binary=:all: --require-hashes -r requirements.txt -r requirements-dev.txt

COPY --chown=yubi:yubi . .
USER yubi

# Bake JIT cache (generic CPU target => portable across hosts of the same arch)
RUN python -m yubi_bond.fast.warmup

CMD ["bash", "scripts/run_all.sh"]
```
Notes:
- `python:slim` has no `make`, so the container runs `scripts/run_all.sh` and the Makefile is for host convenience.
- `NUMBA_CPU_NAME=generic` is mandatory for portability and cross-arch determinism, at the cost of AVX vectorization. This is stated in SUBMISSION.md rather than hidden.
- The cache is baked **after** `COPY`, because Numba's cache index is keyed on source path and mtime.
- A `.dockerignore` excludes `out/`, `.git`, `__pycache__` and `.hypothesis`.
- `RUN pip install` is the only layer with network access, and it uses wheels only. A clean-machine build should take about 40-90 seconds (a wheel download plus the warm-up compile).

### 4.3 `scripts/run_all.sh` (stages with time budgets, enforced by a fail-fast guard)
```bash
#!/usr/bin/env bash
set -euo pipefail
START=$(date +%s); OUT=${OUT_DIR:-/app/out}; mkdir -p "$OUT"
stage(){ local t0=$(date +%s); echo "== $1"; shift; "$@"; echo "   [$(( $(date +%s)-t0 ))s]"; }
stage "env capture"       python -m yubi_bond.cli env --out "$OUT/environment.json"
stage "pytest (unit+property+golden+adversarial+e2e)" \
      python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=ci -m "not perf" \
      --junitxml="$OUT/junit.xml"
stage "generate + price 10k + parity" python -m yubi_bond.cli run --workload A --n 10000 --out "$OUT"
stage "elasticity (A + B + C)"        python -m yubi_bond.cli elasticity --workloads A,B,C --out "$OUT"
stage "benchmark"                     python -m yubi_bond.cli benchmark --out "$OUT"
stage "SUBMISSION s6 render"          python -m yubi_bond.cli report --out "$OUT"
ELAPSED=$(( $(date +%s)-START )); echo "TOTAL ${ELAPSED}s"
[ "$ELAPSED" -le 120 ] || { echo "FAIL: exceeded 120s budget"; exit 3; }
```

**Time budget (target ≤ 120s on a 2-vCPU runner, 180s hard limit)**

| Stage | Budget |
|---|---|
| env capture | 1s |
| pytest, `ci` profile (about 150 examples × ~25 properties, with Numba already cached) | 35s |
| Workload A generate + price 10k + full 10k Decimal parity | 15s |
| Elasticity over A, B, C | 10s |
| Benchmark: cold compile (30s worst case on a slow runner only when the cache is bypassed deliberately; the empty-cache subprocess is capped at 25s), single-bond 20k calls, 10k × 15, 100k × 7, Decimal subsample | 35s |
| Report render | 2s |
| **Total** | **≈ 98s, margin to 120s** |

The harness measures its own total, and the build fails fast with `exit 3` over 120s. If `tests` threatens the budget on a slow runner, reduce `max_examples` via `HYPOTHESIS_MAX_EXAMPLES` rather than skipping tests.

### 4.4 Cross-architecture parity (`make parity-arm64`, optional, outside the 120s budget)
```
docker buildx build --platform linux/arm64 --load -t yubi-bond:arm64 .
docker run --rm --platform linux/arm64 yubi-bond:arm64
```
On an amd64 host this runs under QEMU and is slow, so the arm64 pass runs only `pytest tests/golden tests/property -k "I6 or I7"`. It uses the committed golden files, which were produced on amd64. That gives a real cross-arch check of the 1e-9 parity bound (I6) and the 1e-13 float bound and Decimal bit-exactness (I7) without a second machine. Report the result in SUBMISSION.md only if it was actually run.

### 4.5 Makefile
```make
IMAGE ?= yubi-bond
.PHONY: build run test bench all docker parity-arm64 test-deep
build:  ; docker build -t $(IMAGE) .
run:    ; docker run --rm $(IMAGE)
docker: build run
test:   ; PYTHONPATH=src python -m pytest tests -q --hypothesis-profile=ci -m "not perf"
test-deep: ; PYTHONPATH=src python -m pytest tests -q --hypothesis-profile=deep -m "not perf"
bench:  ; PYTHONPATH=src python -m yubi_bond.cli benchmark --out out
all:    ; bash scripts/run_all.sh
parity-arm64: ; docker buildx build --platform linux/arm64 --load -t $(IMAGE):arm64 . && docker run --rm --platform linux/arm64 $(IMAGE):arm64
```

### 4.6 Residual risks
- The image digest must be resolved (`docker buildx imagetools inspect python:3.12.7-slim`) before submission, or the pin does not protect anything.
- Verify the exact hash list on a truly clean machine, once per architecture.
- Latency and throughput will depend on the evaluator's CPU. Report them with the captured environment and do not claim absolute numbers.

---

```yaml
HANDOFF_SPEC_3:
  pytest_cmd: "python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=ci -m 'not perf' --junitxml=out/junit.xml"
  deep_cmd: "python -m pytest tests --hypothesis-profile=deep -m 'not perf'"
  benchmark_cmd: "python -m yubi_bond.cli benchmark --out out"
  pipeline_cmd: "bash scripts/run_all.sh  # budget guard exits 3 if >120s"
  invariant_to_test:
    I1: "tests/property/test_invariants.py::TestI1"
    I2: "tests/property/test_invariants.py::TestI2 + tests/golden/test_vectors.py"
    I3: "tests/property/test_invariants.py::TestI3"
    I4: "tests/property/test_invariants.py::TestI4"
    I5: "tests/unit/test_daycount.py + tests/property/test_invariants.py::TestI5"
    I6: "tests/property/test_invariants.py::TestI6 + tests/integration/test_cli_e2e.py"
    I7: "tests/property/test_invariants.py::TestI7 + tests/golden/test_vectors.py"
    E1_E4_proposed: "tests/property/test_invariants.py::TestElasticity"
    negative: "tests/unit/test_validation.py"
    generator: "tests/unit/test_generator.py"
    oracle: "tests/oracle/fraction_oracle.py"
  tolerances:
    parity: "1e-9 per 100 par (gate)"
    roundtrip_price: "Decimal 1e-12, Numba 1e-10"
    cross_arch: "Decimal bit-exact, float rel 1e-13"
  benchmark_metrics:
    - single_bond_latency_us_p50_p95_p99_with_bootstrap_CI
    - batch_throughput_bonds_per_sec_10k_and_100k_median_IQR
    - jit_cold_compile_s_vs_jit_cache_load_s_vs_steady_state
    - peak_rss_mb_and_tracemalloc_peak_mb
    - speedup_vs_decimal_batch_and_single
    - max_parity_error_all_10k_with_worst_isin
    - environment_json_for_SUBMISSION_s6
  workloads: "A baseline 10k (seed 20250101), B regime-shift 1.7k, C adversarial ~300 + 100 invalid"
  docker_one_command: "docker build -t yubi-bond . && docker run --rm yubi-bond"
  expected_runtime_s: "~98 (guard fails >120)"
  prerequisite: "resolve image sha256 digest; pip-compile hashes for amd64+arm64"
```# HANDOFF_SPEC_3, revision 2 (reconciled with HANDOFF_SPEC_2)

This is a delta against revision 1. Everything not mentioned there still stands. The final YAML block replaces the old one.

## 0. Corrections forced by SPEC_2

| Revision 1 | Now | Why |
|---|---|---|
| Root seed `20250101` | **`20261205`**, passed through `EngineConfig.seed` | SPEC_2 CLI default. The generator must take its seed and `value_date` from config, never from the wall clock. |
| Output dir `out/` | **`artifacts/`**, main artifact `artifacts/report.json` | SPEC_2 CLI. |
| Subcommands `cli env/benchmark/elasticity/report` | Only **`python -m yubi_bond run`** is specified | I must not assume subcommands SPEC_2 does not define. Extra stages call the public API (`generate_sample`, `prepare`, `price_reference`, `price_fast`, `check_parity`, `build_report`) from `scripts/` or `tests/perf/`. |
| `e.value.code` / `.field` | **`e.value.isin` and `e.value.context[...]`** | The signature is `YubiPricingError(message, *, isin, context)`. |
| Generator emits floats | Generator emits **Decimal/str only** | "floats rejected" in the contracts. |
| Solver `iterations <= 100` | Float Newton ≤ **50**, Brent ≤ **200**, bracket expansions ≤ **64** | `newton_max_iter`, `brent_max_iter`, `bracket_max_expand`. |
| Decimal round-trip tol 1e-12 | **1e-40** residual (`ytm_ftol_decimal`) | Decimal runs at 50 digits. |
| `n_sample_bonds` implied 10k | Default is **64**, so the 10k baseline is an explicit override | `EngineConfig(n_sample_bonds=10_000)` via the API. If `run` has no CLI flag for it, `run_all.sh` uses a thin script. |
| Parity gate flat 1e-9 | 1e-9 **only where dirty ≤ `parity_max_dirty=1e5`**, relative (`cross_arch_rtol=1e-13`-style) above | SPEC_2 gates. |

**Open confirmations from SPEC_2:** the lag meaning, demand formulas, curve conventions, relative float tolerance and par-identity scope. I have not seen resolved values for these. Each is isolated so a change is a one-line edit:
- Tolerances and the par scope live in `tests/tolerances.py`.
- Demand formulas, curve conventions and lag semantics live in `tests/oracle/fraction_oracle.py`.
- Until confirmed, tests marked `@pytest.mark.assumption("lag"|"demand"|"curve"|"par_scope")` are listed in the report under "assumption-dependent", so a spec change is visible.

## 1. Updated invariant suite

**1.1 SPEC_2 attack surface → tests.** Each of the six attacks gets a dedicated named test class, so the evaluator can see every one covered.

| Attack | File::Class | Exact assertions |
|---|---|---|
| 1. 30/360, Feb/leap/EOM, stubs; `w` clamp; τ=0 one day before maturity | `unit/test_daycount.py::TestAttack1`, `golden/test_vectors.py` | Oracle equality on 400 enumerated date pairs covering 28/29/30/31-day month-ends. `0 <= w <= 1` for every stub. At settle = maturity−1, `tau == 0` and price = (100+c/f)/(1+y·pf/f) − accrued, exact on the 1e-16 grid. |
| 2. Ex-div boundaries, negative accrued, settlement at issue/maturity | `unit/test_settlement.py::TestAttack2` | Ex-div boundary: dirty is continuous in the Decimal reference except for the one coupon removed (exact jump = coupon). Negative accrued is allowed only in the ex-div window, and then `clean + accrued == dirty` still holds exactly (I1). Settle at issue gives accrued 0. Settle at maturity gives the spec-defined result or a typed `ScheduleError`, asserted deterministic. |
| 3. 50-100Y, zeros, y → −freq; overflow, solver fallback, parity ceiling | `property/test_extreme.py::TestAttack3` | y ∈ {−freq+1e-6, −freq+1e-3}: either finite and Decimal/Numba-consistent, or a typed `SolverError`/`PrecisionError`. NaN or inf in any output array fails the test. Newton failure triggers the Brent fallback (assert via solver meta). `|y| > x_abs_max=50` raises. `max_periods=2400` accepted, 2401 rejected. Dirty > 1e5 is compared relatively instead of absolutely. |
| 4. Cross-arch, ill-conditioned short-dated yields, Decimal bit-exactness | `property/test_invariants.py::TestI7`, `golden/` | For dirty ≤ 1e5, Decimal output hash equals the golden hash. For floats, `abs(a-b) <= 1e-13*max(1,abs(b))`. For short-dated bonds (τ < 7 days), compare **price residual** (`ytm_ftol_float=1e-15`), not yield. |
| 5. Elasticity 0/huge, no clearing, exponent overflow, tiny arc moves | `unit/test_elasticity.py::TestAttack5` | η=0 and η=1e12: finite result or `ElasticityError`. Supply above the demand maximum: regime = no-clearing flag, never a fabricated clearing price. Logistic exponent > 700: saturates, no overflow warning. Arc move 1e-12 bp: no 0/0, the result falls back to the point elasticity within 1e-6. |
| 6. Cold JIT/emulation < 3 min; recompilation from dtype/layout mismatch | `perf/test_jit.py` | See §3. |

**1.2 Contract negative tests (new).** Floats rejected: `face=100.0`, `rate=0.05`, `zero_rates=[0.01]` and `numpy.float64` each raise `DataContractError`. Frozen: `ts.face = ...` raises. Each error is checked as `(type(e), str(e), e.isin, e.context)` and the triple must match across two calls (determinism).

**1.3 Invariants I1–I7:** unchanged apart from three changes.
- Every tolerance is read from `config` (`parity_tol`, `cross_arch_rtol`, `ytm_*`), not hard-coded, so the tests exercise the real knobs.
- The gate semantics for I6 are the dirty ≤ 1e5 rule in §0.
- `check_parity` and `check_invariants` are themselves tested adversarially: inject a 2e-9 perturbation into the fast arrays, and `check_parity` must raise `ParityError` or return a failing report. Inject a clean+accrued mismatch of 1 grid unit, and `check_invariants` must flag I1.

**1.4 Report tests.**
- `write_json_atomic`: a kill mid-write leaves either the old file or the full new file, never a truncated one. This is tested by monkeypatching `os.replace`.
- `report.json` is split into `deterministic` (prices, parity, hashes, invariants) and `timing`/`environment`. Two runs with the same seed must have a **byte-identical `deterministic` section** (SHA-256 asserted).
- `render_table(report)` is snapshot-tested.

## 2. Generator changes
- Root `SeedSequence(20261205)`; `value_date` is a config value, never `date.today()`.
- Decimal values are built from integer units via `Decimal(int).scaleb(-k)`.
- Workloads A, B and C are unchanged. Workload C adds the cases for attacks 2, 3 and 5:
  - ex-div boundary ± 1 day;
  - settle at issue and at maturity;
  - y at −freq+ε;
  - 2400/2401-period bonds;
  - η ∈ {0, 1e12} and no-clearing supply.
- Each workload's canonical-JSON SHA-256 is committed and asserted in `unit/test_generator.py`.

## 3. Benchmark harness changes
- Run-level tunables come from SPEC_2: `batch_size=100000`, `repeats=30`. The 10k and 100k batches use `repeats=30`; the single-bond latency run stays at 20k calls.
- Because `repeats` went from 15/7 to 30, I report the median, IQR and a bootstrap CI on the median.
- **Cold JIT.** Subprocess A runs with an empty `NUMBA_CACHE_DIR` and times the first `fast.warmup(cfg)`, reported as `jit_cold_compile_s`. Subprocess B uses the baked cache and reports `jit_cache_load_s`. The cold subprocess has a hard 40s timeout and the test fails with a clear message beyond that.
- **Recompilation guard (`perf/test_jit.py`).**
  - After `warmup`, record `len(kernel.signatures)` for `price_batch_kernel`, `solve_batch`, `curve_price_batch` and `shock_grid_kernel`.
  - Run 10k and 100k batches, plus edge workloads (including one-bond, empty-adjacent and non-contiguous inputs routed through `pack`).
  - Assert the signature counts are **unchanged**. A mismatch means dtype or layout drift caused a recompile.
  - `pack` output assertions: all arrays are `float64`/`int64`, C-contiguous, and aligned.
- **Emulation.** The arm64 pass under QEMU runs only the golden/I6/I7 subset against the baked cache, with a documented timeout. Do not report arm64 timings as performance.
- Metrics, memory, speedup and max-parity-error are unchanged. The Decimal speedup reference uses the 1,000-bond stratified subsample. The full-10k Decimal re-pricing for parity is time-boxed at 25s, and if exceeded it falls back to a stratified 2,000-bond sample, with the sample size stated in the report. Decide this by measuring once on a 2-vCPU box.

## 4. Container and runner

The Dockerfile from revision 1 is unchanged except for three points: `PYTHONPATH=/app/src` stays, the output dir becomes `/app/artifacts`, and the bake step calls the real entry point:
```dockerfile
RUN mkdir -p /app/artifacts && python -c "from yubi_bond.config import EngineConfig; from yubi_bond.fast.warmup import warmup; warmup(EngineConfig())"
```
The `warmup(cfg)` call is the SPEC_2 signature. Run it as the final non-root user so the cache files are owned correctly.

**`scripts/run_all.sh`:**
```bash
#!/usr/bin/env bash
set -euo pipefail
START=$(date +%s); OUT=${OUT_DIR:-artifacts}; mkdir -p "$OUT"
stage(){ local t0=$(date +%s); echo "== $1"; shift; "$@"; echo "   [$(( $(date +%s)-t0 ))s]"; }
stage "pytest" python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=ci -m "not perf" --junitxml="$OUT/junit.xml"
stage "pipeline (spec cli)" python -m yubi_bond run --seed 20261205 --out "$OUT/report.json"
stage "extended bench + 10k parity" python scripts/bench_extended.py --seed 20261205 --out "$OUT"
stage "jit/recompile guard" python -m pytest tests/perf -q -p no:cacheprovider -m perf
ELAPSED=$(( $(date +%s)-START )); echo "TOTAL ${ELAPSED}s"
[ "$ELAPSED" -le 120 ] || { echo "FAIL: exceeded 120s"; exit 3; }
```
`scripts/bench_extended.py` writes `artifacts/environment.json`, `artifacts/bench_extended.json` and the SUBMISSION §6 Markdown. It uses only public API functions.

| Stage | Budget |
|---|---|
| pytest (ci profile) | 35s |
| `run` (n=64 sample, 100k × 30 repeats) | 25s |
| extended bench (10k parity, latency, cold JIT subprocess) | 35s |
| jit guard | 5s |
| **Total** | **≈100s, guard at 120s, hard limit 180s** |

If `run`'s 100k × 30 repeats exceeds 25s on a slow runner, lower `repeats` through `EngineConfig` rather than cutting tests. Report the value used.

The Makefile from revision 1 stands. Replace its `bench` and `all` targets with `PYTHONPATH=src python -m yubi_bond run --seed 20261205 --out artifacts/report.json` and `bash scripts/run_all.sh`.

```yaml
HANDOFF_SPEC_3:
  pytest_cmd: "python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=ci -m 'not perf' --junitxml=artifacts/junit.xml"
  pipeline_cmd: "PYTHONPATH=src python -m yubi_bond run --seed 20261205 --out artifacts/report.json"
  benchmark_cmd: "python scripts/bench_extended.py --seed 20261205 --out artifacts"
  jit_guard_cmd: "python -m pytest tests/perf -q -m perf"
  deep_cmd: "python -m pytest tests --hypothesis-profile=deep -m 'not perf'"
  invariant_to_test:
    I1: "tests/property/test_invariants.py::TestI1"
    I2: "tests/property/test_invariants.py::TestI2 + tests/golden/test_vectors.py"
    I3_I4: "tests/property/test_invariants.py::TestI3, ::TestI4"
    I5: "tests/unit/test_daycount.py + ::TestI5"
    I6: "tests/property/test_invariants.py::TestI6 + tests/integration/test_cli_e2e.py"
    I7: "tests/property/test_invariants.py::TestI7 + tests/golden/"
    attack1: "tests/unit/test_daycount.py::TestAttack1"
    attack2: "tests/unit/test_settlement.py::TestAttack2"
    attack3: "tests/property/test_extreme.py::TestAttack3"
    attack5: "tests/unit/test_elasticity.py::TestAttack5"
    attack6: "tests/perf/test_jit.py"
    negative: "tests/unit/test_validation.py (typed errors, floats rejected)"
  tolerances: "parity 1e-9 (dirty<=1e5, relative above); cross_arch_rtol 1e-13; decimal residual 1e-40; Decimal bit-exact"
  benchmark_metrics: [latency_us_p50_p95_p99_CI, throughput_10k_100k_median_IQR, jit_cold_vs_cache_vs_steady, peak_rss_and_tracemalloc, speedup_vs_decimal, max_parity_error_10k_worst_isin, environment_json]
  open_confirmations: [lag, demand_formulas, curve_conventions, float_rel_tol, par_scope]
  docker_one_command: "docker build -t yubi-bond . && docker run --rm yubi-bond"
  expected_runtime_s: "~100 (guard exits 3 over 120)"
  prerequisites: "resolve python image sha256; pip-compile hashes for amd64+arm64"
```