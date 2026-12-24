#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[Gate 1/6] Dataset & manifest integrity"
python3 data/build_dataset.py > /dev/null
python3 -c "
import hashlib, json, pathlib
m = json.loads(pathlib.Path('data/manifest.json').read_text())
for fname, info in m['files'].items():
    got = hashlib.sha256((pathlib.Path('data') / fname).read_bytes()).hexdigest()
    assert got == info['sha256'], f'SHA mismatch for {fname}'
assert m['summary']['monthly_transitions'] == 8156
assert m['summary']['mileage_bins'] == 90
print('  PASS: manifest SHA-256 & N=8,156 transitions verified')
"

echo "[Gate 2/6] Build raw ARM64 NEON binary (0 libc/libm) & matched clang -O3 C baseline"
python3 silicon/build_rust.py > /dev/null
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/rust_c.c -lm -o baselines/c/rust_c
echo "  PASS: dist/rust_arm64 ($(stat -f%z dist/rust_arm64) B) & baselines/c/rust_c built"

echo "[Gate 3/6] Binary hygiene, codesign, NEON opcodes & zero-leak tests"
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo "[Gate 4/6] Numerical Parity Class A tests (ARM64 NEON vs clang -O3 vs SciPy Dense)"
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
