yubi-challenge-1 Delivery and Defense Playbook
Deadline: Sunday 6 December 2026, 5:00 PM IST
As of Sunday 01:30 IST you have 15 hours to the 4:30 PM target and 15.5 hours to the 5:00 PM cutoff. If code already exists, run each gate in order and work only on the first one that fails. Nothing here has been run against your repository.
Locked decisions:
• CLI and output. The only public entry point is python -m yubi_bond run --seed 20261205 --out artifacts/report.json. Extended benchmarks and environment capture use scripts/bench_extended.py.
• Numba. @njit(cache=True, fastmath=False, nogil=True). The Dockerfile sets NUMBA_CACHE_DIR=/opt/numba_cache and NUMBA_CPU_NAME=generic, then runs warmup(EngineConfig()) at build time.
• Decimal. prec=50, ROUND_HALF_EVEN, quantized to 1e-16. Prices are per 100 outstanding notional, with compounded street convention in the final period.
• Dates and curve. Lag(ex_div_days, payment_lag_days) in business days. value_date = settlement = curve.as_of. Continuous zero rates, ACT/365F, LINEAR_ZERO or LOG_LINEAR_DF.
• Par scope. Exact Clean == 100 at y == c on a coupon date only for fixed-rate bullets with remaining pf == 1, alpha == 1/freq, redemption == 100.
• Tolerances. Parity is <= 1e-9 per 100 par for dirty <= 1e5, and relative 1e-13 above. Float comparison: abs(a - b) <= 1e-13 * max(1, abs(b)).
• Elasticity. Demand rises with yield and falls with price; eps_d = -(dlnQ/dy) / D_mod <= 0 on dirty price. CONST_ELAST: Q = q0 * (P/P0)**(-eta), eta >= 0, eps_d = -eta. Strict monotonicity needs eta > 0.
One edge still breaks the Attack 1 lock. Under 30/360 bond basis, settlement on the 30th with maturity on the 31st gives tau = 0. So tau > 0 cannot be assumed for every convention. Price it with discount factor 1; return a typed regime or error for yield and elasticity, since D_mod = 0. Scope strict I3 and I4 to tau > 0.
Still to do before coding:
• A commit cannot contain its own SHA. In SUBMISSION.md, record the code commit that was benchmarked. Send the coordinator the final HEAD SHA, which includes the docs. Confirm they accept this.
• Image digest and hashes. Get the manifest-list digest with docker buildx imagetools inspect python:3.12.7-slim. Compile hashes covering both architectures, including transitive packages.
Build plan
Six phases run in strict dependency order, with sleep from 05:00 to 08:00. A phase is done only when its gate prints PASS. Gates assume WORKDIR /app, PYTHONPATH=src and a Dockerfile that uses CMD, with dev requirements installed.
Phase
Sunday IST
Deliverable
If late, cut
1. Scaffold and Docker
01:30–02:30
Pinned image, hashed wheels, package skeleton
arm64 build
2. Decimal reference
02:30–05:00
Contracts, day count, schedule, cash flows, solver, risk
Extra conventions (reject them explicitly)
3. Numba and elasticity
08:00–10:30
Kernels, elasticity, build-time warmup, parity, perf guard
parallel=True, logistic model
4. Tests
10:30–12:45
Invariants I1–I7, golden, adversarial, negative
Deep Hypothesis profile
5. Benchmarks
12:45–14:00
artifacts/ report, environment and metrics
100k batch (report as not run)
6. Docs, freeze, submit
14:00–16:30
README, SUBMISSION, clean build, SHA sent
Nothing
Phase 1 gate
docker build -t yubi-bond . && docker run --rm yubi-bond python -c "import numpy,numba,llvmlite,pydantic,yubi_bond" && echo PASS || echo FAIL
Phase 2 gate
PYTHONPATH=src python -m pytest tests/golden tests/unit/test_daycount.py tests/unit/test_validation.py -q -p no:cacheprovider && echo PASS || echo FAIL
Phase 3 gate
Write TestI6, TestElasticity and the tests/perf recompilation guard in this phase. The last command checks that the image holds a cache.
PYTHONPATH=src python -m pytest "tests/property/test_invariants.py::TestI6" "tests/property/test_invariants.py::TestElasticity" -q -p no:cacheprovider && PYTHONPATH=src python -m pytest tests/perf -q -p no:cacheprovider -m perf && PYTHONPATH=src python -m yubi_bond run --seed 20261205 --out artifacts/report.json && docker build -t yubi-bond . && docker run --rm --network none yubi-bond sh -c 'test -n "$(ls -A /opt/numba_cache)"' && echo PASS || echo FAIL
Phase 4 gate
PYTHONPATH=src python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=ci -m 'not perf' --junitxml=artifacts/junit.xml && echo PASS || echo FAIL
Phase 5 gate
mkdir -p artifacts && docker build -t yubi-bond . && docker run --rm -v "$PWD/artifacts:/app/artifacts" yubi-bond && ls artifacts/report.json artifacts/environment.json && echo PASS || echo FAIL
Delete old report.json and environment.json first, so stale files cannot pass the gate. The image's default command (scripts/run_all.sh) must produce both, calling python scripts/bench_extended.py --seed 20261205 --out artifacts for the second. Confirm max parity error meets the tolerance across all 10k bonds.
Phase 6 gate and freeze checklist (15:30–16:30)
Finish README and SUBMISSION by 15:30. Commit everything, then work from a fresh clone. Phase 6 passes only when every box is ticked (the optional smoke test aside) and this final command, run in your working repository, prints PASS:
test -z "$(git status --porcelain)" && test "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/<branch> | cut -f1)" && test $(wc -w < SUBMISSION.md) -le 750 && echo PASS || echo FAIL
[ ] 15:30 Fresh clone and clean build: git clone <repo-url> /tmp/verify && cd /tmp/verify && git checkout <branch> && time docker build --no-cache -t yubi-bond .
[ ] 15:40 Offline run under 180 s: s=$(date +%s); docker run --rm --network none yubi-bond; rc=$?; t=$(($(date +%s)-s)); echo "rc=$rc secs=$t"; test $rc -eq 0 && test $t -lt 180 && echo PASS || echo FAIL
[ ] 15:48 Optional smoke test: docker build --platform linux/amd64 -t yubi-bond:amd64 . && docker run --rm --platform linux/amd64 yubi-bond:amd64. Emulated timings are not benchmarks, and the 120 s guard may trip under emulation.
[ ] 15:55 Word cap: test $(wc -w < SUBMISSION.md) -le 750 && echo PASS || echo FAIL
[ ] 16:00 No placeholders left: ! grep -nE '<[A-Z_]+>' SUBMISSION.md README.md && echo PASS || echo FAIL
[ ] 16:05 Last push, then match SHAs: git status --porcelain; git rev-parse HEAD; git ls-remote origin refs/heads/<branch>
[ ] 16:10 Lock the branch in repository settings if available. Otherwise stop pushing.
[ ] 16:20 Send the full 40-character SHA to the campus coordinator and save proof of sending.
[ ] 16:30 Done. No pushes after this, and none under any circumstances after 5:00 PM.
If the offline run exceeds 180 s, reduce sample sizes or Hypothesis examples, never the invariants. Then repeat the checklist from the clean build.
README.md blueprint
Use this outline in order: (1) title and one-line summary, (2) quick start, (3) architecture, (4) CLI commands and sample output, (5) supported conventions and explicit non-goals, (6) invariants and test map, (7) benchmarks and how to reproduce, (8) determinism and tolerances, (9) repository layout, (10) link to SUBMISSION.md.
Architecture block
 JSON inputs / seeded sample generator
                |
   Pydantic frozen contracts (floats rejected)
                |
   Calendar -> Schedule -> Day count -> Cash flows -> Settlement view
                |
        +-------+---------------------------+
        |                                   |
  REFERENCE PATH                      FAST PATH
  Decimal, 50 digits                  pack() to typed NumPy arrays
  price / YTM / risk                  Numba float64: price / YTM / curve
        |                             elasticity + shock grid kernels
  reference elasticity                      |
        |                                   |
        +-------> parity + invariants <-----+
                  gate: <= 1e-9/100 (dirty <= 1e5), else rel 1e-13
                          |
              JSON report (atomic write) + CLI table
Check the reference elasticity box against your code. If elasticity runs on only one path, redraw it and drop any parity claim for it.
Quick start block
# Build, then run the default pipeline
docker build -t yubi-bond . && docker run --rm yubi-bond

# Keep artifacts on the host
mkdir -p artifacts && docker run --rm -v "$PWD/artifacts:/app/artifacts" yubi-bond

# Analytics run only
docker run --rm -v "$PWD/artifacts:/app/artifacts" yubi-bond python -m yubi_bond run --seed 20261205 --out artifacts/report.json

# Extended benchmarks and environment capture
docker run --rm -v "$PWD/artifacts:/app/artifacts" yubi-bond python scripts/bench_extended.py --seed 20261205 --out artifacts
SUBMISSION.md skeleton
The budget totals 750 words, leaving 50 under the cap. wc -w counts table pipes, # marks and diagram tokens as words, so budgets include markup.
Section
Word budget
Header
40
1. Problem Definition
60
2. Solution Approach with Usecase
100
3. User Interface Design
60
4. System Architecture and Technical Approach
150
5. Invariants, Concurrency and Edge Conditions
110
6. Empirical Benchmarks and Performance Metrics
80
7. Trade-Off Analysis and Scalability Limits
85
8. AI Assistance Audit Log
65
Copy the template below. Keep each claim only if a test or output file supports it. The demand formulas are assumed forms, so match them to your code. Section 6 uses compact lines to save words.
# Problem 1 — High-Precision Bond Pricing Engine
Candidate: <NAME>
Institution / Roll: <INSTITUTION_ROLL>
Repository: <REPO_URL>
Benchmarked code commit: <CODE_SHA>

## 1. Problem Definition
Price bonds from term sheets and market quotes: clean, accrued, dirty, yield, risk and demand elasticity. Results must be auditable and fast.

## 2. Solution Approach with Usecase
Flow: load or generate inputs; validate contracts; build cash flows; price on both paths; gate parity and invariants; emit JSON.
Usecase: an issuance desk tests how a yield shock moves price, demand and proceeds.
Trade-offs: Decimal for audit, Numba for throughput; reject unsupported conventions.

## 3. User Interface Design
Command: python -m yubi_bond run --seed 20261205 --out artifacts/report.json
Output: terminal summary and JSON with pricing, risk, elasticity, solver, parity and invariant status.

## 4. System Architecture and Technical Approach
Street convention, including final period: dirty = sum CF_i (1+y/f)^-t_i, per 100 outstanding notional. Clean = dirty - accrued.
Yield: safeguarded Newton, Brent fallback.
Curves: continuous zero rates, ACT/365F; linear-zero or log-linear-DF.
Elasticity on dirty price: eps_d = -(dlnQ/dy) / D_mod <= 0; demand rises with yield. Constant elasticity: Q = q0 (P/P0)^(-eta), eps_d = -eta.
Decimal reference: 50 digits, half-even, 1e-16 grid. Numba float64: cached, fastmath off, nogil.

## 5. Invariants, Concurrency and Edge Conditions
I1 clean + accrued = dirty. I2 par at y=c on coupon dates: bullet fixed, pf=1, alpha=1/f, redemption 100. I3 dP/dy < 0 and I4 d2P/dy2 > 0 for positive time. I5 day-count additivity/bounds. I6 parity: 1e-9 per 100 for dirty <= 1e5; relative 1e-13 above. I7 deterministic reproduction.
Adversarial: leap/EOM/stubs, ex-dividend, final day, zero 30/360 time, long zeros, near -f yields, no clearing, overflow.
Concurrency: <THREADING_MODEL>

## 6. Empirical Benchmarks and Performance Metrics
Source: artifacts/ via scripts/bench_extended.py
Cold JIT s: <COLD>; cache load s: <CACHE>
Latency us p50/p95/p99: <LATENCY>
Bonds/sec 10k; 100k: <THROUGHPUT>
Speedup vs Decimal: <SPEEDUP>
Max parity error (ISIN): <PARITY>
Peak RSS MB: <RSS>
Environment: <ENVIRONMENT>

## 7. Trade-Off Analysis and Scalability Limits
Decimal costs speed; float64 needs parity gates; caching adds build time.
At 10x, expected limits: Python preparation, cash-flow memory, full Decimal parity, JSON output. Measured: <BOTTLENECK>.
Remedy: cached schedules, offset arrays, sampled parity, columnar output, process shards, then Rust/C++ SIMD.

## 8. AI Assistance Audit Log
Tools: <TOOLS>
Spec-stage catches:
A. E1 demand direction inverted. Fix: Q rises with y. Test: <TEST_A>
B. Attack 1 assumed tau=0 / simple interest at maturity-1. Fix: day-count tau, compounded; zero tau handled. Test: <TEST_B>
Code bug (symptom, cause, fix SHA): <CODE_BUG>
AI audit: what to watch for
Two real spec-stage AI bugs are candidate entries if no larger code bug surfaces during the build. Label them as spec-stage, name the tool that produced each, and cite a test you ran. If a code bug does surface, lead with it.
Candidate
Symptom
Root cause
Fix and proof
A. E1 demand direction
Demand moved the wrong way with yield
Investor demand sign inverted in the spec
dQ/dy > 0, eps_d <= 0; assert in TestElasticity
B. Attack 1 final day
Spec claimed tau = 0 at maturity − 1 and contradicted the compounding convention
Simple-interest and day-count assumptions mixed
tau = pf(settle, maturity), (1 + y/f)^(-tau); test ACT and the 30/360 zero case
Log only what you can explain and reproduce. List every tool used, including the one that produced this playbook. Other bugs to watch for:
Likely bug
How to catch it
Typical root cause
ACT/ACT ICMA accrual divides by 365/f
Leap-period and stub golden vectors
Confuses ICMA with a fixed-year basis
30/360 variants mixed
28/29 Feb and day-31 pairs under each convention
End-date rules applied unconditionally
Accrued and discount exponent use different fractions
I1 and I2 near coupon dates, ex-dividend
w and accrual period conflated
Parity drifts or kernel recompiles
I6 on stubs; inspect dispatcher signatures
fastmath=True, or mixed dtype and array layout
Solver diverges below zero yield
y near -f, long zeros
Unbracketed Newton leaves the domain
Live defense grill sheet
These are the ten hardest questions to expect, not a list from Yubi. Say an answer only if your code does it. Otherwise say it is a gap and how you would close it.
1. Why trust float64 if you also need Decimal?
• Float64 carries about 15–17 significant digits; one ulp near 1e5 is about 1.5e-11, below the 1e-9 gate.
• Representation is not the whole error: long summations, near-cancellation and ill-conditioned yields matter, so parity is measured.
• Decimal is the reference, not ground truth; golden vectors and the Fraction oracle check it independently.
2. Will amd64 and arm64 give identical results?
• Decimal output is designed to be bit-exact under a fixed context; float output is only promised to 1e-13 relative.
• FMA contraction and math-library differences in pow or exp can move last bits; keep fastmath off.
• NUMBA_CPU_NAME=generic reduces CPU-specific code generation but cannot equalize architectures; claim cross-arch results only if both were run.
3. How does ACT/ACT ICMA handle stubs?
• Accrual is actual days over (frequency × actual days in the quasi-coupon period).
• A long stub is split across quasi periods and the fractions are summed.
• EOM and first-coupon anchoring define those periods, so golden tests pin them; the par identity is claimed for regular periods only.
4. What happens with negative yields?
• With periodic compounding the domain is y > -f; negative yields inside it are valid.
• With all future cash flows nonnegative and at least one positive, price falls strictly in y, so a root is unique.
• Newton is bracketed with Brent fallback; unattainable prices raise a typed solver error.
5. And cash flows with multiple sign changes?
• Uniqueness and invariants I3 and I4 no longer follow; there can be several roots or none.
• A single bracketed root is not proof of a unique yield.
• Reject such structures at validation; to support them, isolate all roots and report ambiguity, or quote a discount-curve spread under a stated convention.
6. Does Numba remove the GIL, and where is the contention?
• Nopython mode alone does not release it for your threads; use nogil=True, or prange with parallel=True.
• Nested thread pools oversubscribe, and Numba's workqueue layer is unsafe for concurrent calls from multiple threads.
• Each bond should write only its own output slot; schedule building and packing stay serial Python.
7. How would you calibrate elasticity in an illiquid market?
• Current parameters are inputs, not estimates validated on market data; say so first.
• Pool by rating, tenor and sector with shrinkage, using order books or auction bids; treat unfilled demand as censored.
• Report intervals and stress ranges; price and demand are jointly determined, so a naive regression is biased and needs an instrument such as an exogenous supply shock.
8. Explain your elasticity and where it breaks.
• On dirty price, eps_d = -(dlnQ/dy) / D_mod <= 0; log-linear demand with beta > 0 gives -beta / D_mod, constant elasticity gives -eta, and proceeds elasticity is 1 + eps_d.
• Point elasticity is local; large shocks need repricing and arc elasticity, with convexity explaining the price gap.
• With yield-driven demand, very short duration makes eps_d large in magnitude; zero duration, zero demand, no clearing level and overflow must return a regime or typed error.
9. Add callable bonds, or floating-rate bonds, in 10 minutes.
• Callable: truncate cash flows at each call date with its call price, solve each yield, take the minimum with maturity; label it yield-to-worst, not option-adjusted.
• Floater: project forward coupons plus quoted spread, apply caps or floors if specified, then solve discount margin; fixings and reset lag become new inputs.
• Start with a failing test (non-callable equivalence, or a par floater on reset under single-curve, matching-spread assumptions); do the Decimal path first and flag fixed-rate risk measures as invalid until redefined.
10. What breaks at 10x load?
• Name the measured bottleneck from your profile first; likely candidates are Python preparation, memory and parity cost.
• Dense padding to 2,400 periods across 1 million bonds is 2.4 billion float64 values, about 19 GB per array; use offsets plus flat arrays.
• Shard by ISIN across processes with deterministic merge order, cache compiled kernels and schedules, then move proven hot loops to Rust or C++.# Problem 1 — High-Precision Bond Pricing Engine
Candidate: <NAME>
Institution / Roll: <INSTITUTION_ROLL>
Repository: <REPO_URL>
Benchmarked code commit: <CODE_SHA>

## 1. Problem Definition
Price bonds from term sheets and market quotes: clean, accrued, dirty, yield, risk and demand elasticity. Results must be auditable and fast.

## 2. Solution Approach with Usecase
Flow: load or generate inputs; validate contracts; build cash flows; price on both paths; gate parity and invariants; emit JSON.
Usecase: an issuance desk tests how a yield shock moves price, demand and proceeds.
Trade-offs: Decimal for audit, Numba for throughput; reject unsupported conventions.

## 3. User Interface Design
Command: python -m yubi_bond run --seed 20261205 --out artifacts/report.json
Output: terminal summary and JSON with pricing, risk, elasticity, solver, parity and invariant status.

## 4. System Architecture and Technical Approach
Street convention, including final period: dirty = sum CF_i (1+y/f)^-t_i, per 100 outstanding notional. Clean = dirty - accrued.
Yield: safeguarded Newton, Brent fallback.
Curves: continuous zero rates, ACT/365F; linear-zero or log-linear-DF.
Elasticity on dirty price: eps_d = -(dlnQ/dy) / D_mod <= 0; demand rises with yield. Constant elasticity: Q = q0 (P/P0)^(-eta), eps_d = -eta.
Decimal reference: 50 digits, half-even, 1e-16 grid. Numba float64: cached, fastmath off, nogil.

## 5. Invariants, Concurrency and Edge Conditions
I1 clean + accrued = dirty. I2 par at y=c on coupon dates: bullet fixed, pf=1, alpha=1/f, redemption 100. I3 dP/dy < 0 and I4 d2P/dy2 > 0 for positive time. I5 day-count additivity/bounds. I6 parity: 1e-9 per 100 for dirty <= 1e5; relative 1e-13 above. I7 deterministic reproduction.
Adversarial: leap/EOM/stubs, ex-dividend, final day, zero 30/360 time, long zeros, near -f yields, no clearing, overflow.
Concurrency: <THREADING_MODEL>

## 6. Empirical Benchmarks and Performance Metrics
Source: artifacts/ via scripts/bench_extended.py
Cold JIT s: <COLD>; cache load s: <CACHE>
Latency us p50/p95/p99: <LATENCY>
Bonds/sec 10k; 100k: <THROUGHPUT>
Speedup vs Decimal: <SPEEDUP>
Max parity error (ISIN): <PARITY>
Peak RSS MB: <RSS>
Environment: <ENVIRONMENT>

## 7. Trade-Off Analysis and Scalability Limits
Decimal costs speed; float64 needs parity gates; caching adds build time.
At 10x, expected limits: Python preparation, cash-flow memory, full Decimal parity, JSON output. Measured: <BOTTLENECK>.
Remedy: cached schedules, offset arrays, sampled parity, columnar output, process shards, then Rust/C++ SIMD.

## 8. AI Assistance Audit Log
Tools: <TOOLS>
Spec-stage catches:
A. E1 demand direction inverted. Fix: Q rises with y. Test: <TEST_A>
B. Attack 1 assumed tau=0 / simple interest at maturity-1. Fix: day-count tau, compounded; zero tau handled. Test: <TEST_B>
Code bug (symptom, cause, fix SHA): <CODE_BUG>