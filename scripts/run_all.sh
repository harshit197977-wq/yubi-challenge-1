#!/usr/bin/env bash
set -euo pipefail
umask 022
START=$(date +%s)
OUT=${OUT_DIR:-artifacts}
mkdir -p "$OUT"
rm -f "$OUT/report.json" "$OUT/environment.json" "$OUT/bench_extended.json" "$OUT/submission_metrics.md" "$OUT/junit.xml"

stage() {
    local t0
    t0=$(date +%s)
    echo "== $1"
    shift
    "$@"
    echo "   [$(( $(date +%s) - t0 ))s]"
}

stage "pytest" python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=ci -m "not perf" --junitxml="$OUT/junit.xml"
stage "pipeline (spec cli)" python -m yubi_bond run --seed 20261205 --out "$OUT/report.json"
stage "extended bench + 10k parity" python scripts/bench_extended.py --seed 20261205 --out "$OUT"
stage "jit/recompile guard" python -m pytest tests/perf -q -p no:cacheprovider -m perf

chmod 0644 "$OUT/report.json" "$OUT/environment.json" "$OUT/bench_extended.json" "$OUT/submission_metrics.md" "$OUT/junit.xml" 2>/dev/null || true

ELAPSED=$(( $(date +%s) - START ))
echo "TOTAL ${ELAPSED}s"
[ "$ELAPSED" -le 120 ] || { echo "FAIL: exceeded 120s"; exit 3; }
