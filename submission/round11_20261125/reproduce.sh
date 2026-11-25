#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${1:?Usage: $0 NEW_OUTPUT_DIR}
if [[ -e "$OUT" ]]; then
  echo "Output already exists: $OUT" >&2
  exit 2
fi
cd "$ROOT"
bash scripts/build_training.sh
ctest --test-dir build --output-on-failure
bash experiments/run_assessment.sh "$OUT"
python3 experiments/round11_matrix.py \
  --baseline "$ROOT/submission/round11_20261125/baseline" \
  --final "$OUT" \
  --out "$OUT/matrix.md"
echo "Matrix written to $OUT/matrix.md"
