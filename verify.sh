#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python explicitly with literal exit 2.
if [[ "${PYTHONOPTIMIZE:-0}" != "0" && -n "${PYTHONOPTIMIZE:-}" ]]; then
  echo "ERROR: PYTHONOPTIMIZE=${PYTHONOPTIMIZE} is forbidden; assertions must remain active." >&2
  exit 2
fi
for arg in "$@"; do
  case "$arg" in
    -O|-OO|--optimize)
      echo "ERROR: optimization flag ${arg} is forbidden." >&2
      exit 2
      ;;
  esac
done

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Clean any stray bytecode before checking
find "$ROOT" -name "*.pyc" -delete 2>/dev/null || true
find "$ROOT" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

echo "=== [1/7] Theorem 1 (Lorentz pencil, Taylor, Arb Rouche box, non-perturbative trajectory) ==="
python3 scripts/prove_theorem_1.py

echo "=== [2/7] Theorem 2 (Certified bulk-gap, diffraction evanescence, parity symmetry) ==="
python3 scripts/prove_theorem_2.py

echo "=== [3/7] Theorem 3 (Full 3D coupled-harmonic Maxwell CF4 + Redheffer outgoing solver) ==="
python3 scripts/prove_theorem_3.py

echo "=== [4/7] Theorem 4 (Synthetic (x,t) localizer, NH localizer, Isobe, Tsukerman-Markel) ==="
python3 scripts/prove_theorem_4.py

echo "=== [5/7] Dynamic primary-source audit ==="
python3 scripts/audit_literature.py

echo "=== [6/7] Zero-warning ISO C++17 independent cross-check ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck
./cpp/crosscheck

echo "=== [7/7] Tamper suite + hygiene + manifest ==="
python3 scripts/run_tamper_tests.py
python3 scripts/check_md_hygiene.py
python3 scripts/check_manifest.py verify

echo "=== VERIFY.SH PASS ==="
