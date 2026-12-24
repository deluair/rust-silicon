#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[Gate 1/6] Non-circular dataset & pinned manifest integrity"
python3 data/build_dataset.py --check

echo "[Gate 2/6] Committed ARM64 binary reproducibility & matched C baselines (scalar-libm + NEON-SIMD)"
TMP_ARM="$(mktemp /tmp/rust_arm64_repro.XXXXXX)"
trap 'rm -f "$TMP_ARM"' EXIT
python3 silicon/build_rust.py --out "$TMP_ARM" > /dev/null
cmp -s dist/rust_arm64 "$TMP_ARM" || {
  echo "FAIL: rebuilt binary differs from committed dist/rust_arm64" >&2
  exit 1
}
rm -f "$TMP_ARM"
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/rust_c.c -lm -o baselines/c/rust_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/rust_c_simd.c -lm -o baselines/c/rust_c_simd
echo "  PASS: committed dist/rust_arm64 ($(stat -f%z dist/rust_arm64) B) byte-reproducible; rust_c & rust_c_simd compiled"

echo "[Gate 3/6] Binary hygiene, full-disassembly reg-31 check, codesign, NEON opcodes & zero-leak tests"
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo "[Gate 4/6] Numerical Parity Class A, domain accuracy & malformed/singular input tests"
uv run --with pytest --with numpy --with scipy pytest -q tests/test_parity.py

echo "[Gate 5/6] Python lint (ruff)"
uvx ruff check silicon data baselines tests scripts

echo "[Gate 6/6] Local-CI cost guard (zero billable GitHub Actions)"
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
  "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
  test ! -d .github/workflows && echo "BILLABLE: none"
fi

echo "ALL 6 GATES PASSED."
