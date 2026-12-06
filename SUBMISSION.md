# Problem 1 — High-Precision Bond Pricing Engine
Candidate: Harshit Sharma
Institution / Roll: VIT Bhopal University — 23BAI10362
Repository: https://github.com/harshit197977-wq/yubi-challenge-1
Benchmarked code commit: a85455cb72f29a38cfac9600b8e8d330b7b70bec

## 1. Problem Definition
Price fixed-income bonds from term sheets and market quotes: clean, accrued, dirty, yield, analytic risk, and demand elasticity. Outputs must be auditable to 50 decimal digits, deterministic across runs, and fast enough for 100k-bond batch workloads.

## 2. Solution Approach with Usecase
Flow: generate or load strict JSON inputs; validate frozen Pydantic v2 contracts (rejecting floats/bools); build calendars, schedules, cash flows, and settlement views; price on both 50-digit Decimal and Numba float64 paths; gate parity and invariants; emit atomic `0644` JSON.
Usecase: an issuance desk evaluates how yield shocks move clearing price, demand, and proceeds.
Trade-offs: Decimal for exact audit, Numba CSR kernels for throughput, explicit rejection of unsupported conventions.

## 3. User Interface Design
Command: `python -m yubi_bond run --seed 20261205 --out artifacts/report.json`
Output: aligned terminal summary table and structured JSON separating `deterministic` (`config`, `input_sha256`, `reference_results`, `elasticity`, `results_sha256`) from `checks`, `fast`, and `runtime` metrics.

## 4. System Architecture and Technical Approach
Street convention, including final period: `dirty = sum CF_i * (1 + y/f)^(-tau_i)` per 100 outstanding notional at settlement; `clean = dirty - accrued`.
Yield: log-space safeguarded Newton-Raphson with bracket expansion and Brent fallback (`y > -f`, `|x| <= 50`).
Curves: continuous zero rates, ACT/365F time, `LINEAR_ZERO` or `LOG_LINEAR_DF`, flat-zero extrapolation.
Elasticity on dirty price: `eps_d = -(dlnQ/dy) / D_mod <= 0`; demand rises strictly with yield (`dQ/dy > 0`). Constant elasticity: `Q = q0 * (P/P0)^(-eta)` with `eta >= 0`, `eps_d = -eta`.
Decimal reference: `prec=50`, `ROUND_HALF_EVEN` via `localcontext()`, `1e-16` output grid. Numba float64: `@njit(cache=True, fastmath=False, nogil=True)` with log-sum-exp, Neumaier summation, and `/opt/numba_cache` pre-warmed at build time.

## 5. Invariants, Concurrency and Edge Conditions
I1: `clean + accrued == dirty` exact on `1e-16` grid. I2: par `clean == 100` at `y == c` on coupon dates for fixed bullets with `pf == 1`, `alpha == 1/f`, `redemption == 100`. I3 `dP/dy < 0` and I4 `d2P/dy2 > 0` scoped to `tau > 0`. I5: day-count additivity and bounds verified against pure-Fraction oracle. I6 parity: `<= 1e-9` per 100 for `dirty <= 1e5`, relative `1e-13` above. I7: bit-exact Decimal SHA-256 across `PYTHONHASHSEED` subprocesses.
Adversarial: leap/EOM/stubs, ex-dividend negative accrued, final day, `30/360 BOND` 30th-to-31st `tau=0` (`D_mod=0`), 100Y bonds, `-freq + 1e-6`, `NO_CLEARING`, logistic saturation.
Concurrency: single-process `nogil=True` CSR kernels; thread-safe `localcontext()`; zero shared mutable global state.

## 6. Empirical Benchmarks and Performance Metrics
Source: `artifacts/` via `scripts/bench_extended.py` (GitHub Actions Docker Verification #2, commit `a85455c`, offline `run_all.sh` 111s, `--no-cache` build 29s, sample SHA-256 `389f0878fb699a4a3710a191e31e509763c9b1eb4d50e76f3f504007a1442bd0`).
Cold JIT s: 2.961; cache load s: 0.145
Latency us p50/p95/p99: 0.76 (95% CI 0.76-0.76)/0.80/0.83
Bonds/sec 10k; 100k: 171,468 (IQR 879); 173,342 (IQR 603)
Speedup vs Decimal (1,000 bonds): 280.2x batch; 2,237.4x single
Max parity error (YB0000007606, 10,000 bonds): 1.698E-13 (gate <= 1e-9 PASS)
Peak RSS MB: 1,180.6 (tracemalloc 50.7 MB)
Environment: x86_64, 4-vCPU Intel Xeon Platinum 8370C @ 2.80GHz, 15.98 GB RAM, Linux-7.0.0-1020-azure-x86_64-with-glibc2.36, Python 3.12.7, NumPy 2.0.2, Numba 0.60.0, llvmlite 0.43.0, Pydantic 2.9.2, NUMBA_CPU_NAME=generic, PYTHONHASHSEED=0, decimal_prec=50

## 7. Trade-Off Analysis and Scalability Limits
Decimal ensures auditability at ~280x–2,237x speed cost; float64 requires runtime parity gates; Numba caching adds ~3s build time for `0.145s` startup loads.
At 10x scale, bottlenecks shift to Python schedule preparation, CSR memory, and full Decimal parity. Measured bottleneck: `numba_100k_repeats_s` (17.331s across 30 repeats).
Remedy: cached schedule layouts, sampled parity beyond 10k, columnar Arrow/Parquet output, process sharding by ISIN, or Rust/C++ SIMD kernels.

## 8. AI Assistance Audit Log
Tools: Antigravity (Gemini 4 Hydrogen) and initial specification handoff drafts (`docs/`).
Spec-stage catches:
A. Demand direction inverted in SPEC_3 rev 1. Fix: `dQ/dy > 0`, `eps_d <= 0`. Test: `TestElasticity::test_e1_e2_e3_e4_properties`.
B. Attack 1 assumed `tau=0` / simple interest at `maturity-1`. Fix: `tau = pf(settle, maturity)`, compounded street convention (`30/360 BOND` 30th->31st `tau=0` exception). Test: `TestAttack1::test_final_day_compounded_and_30360_bond_zero_tau`.
Verified code bug fixes:
1. `dc768f1`: `TestAttack3` caught float64 cancellation in `1 + y/f` near `y = -freq`; fixed via 50-digit Decimal `ln(1 + y/f)` in `pack()` (`src/yubi_bond/fast/packing.py`, `src/yubi_bond/engine.py`).
2. `a85455c`: Docker CI caught `EACCES` on bind-mounted `artifacts/` from `0600` temp files under UID `10001`; fixed via `os.chmod(..., 0o644)` before `os.replace` (`src/yubi_bond/io.py`, `scripts/bench_extended.py`, `scripts/run_all.sh`), verified in CI run #2 (`test_cli_e2e.py`).
