"""Binary hygiene, NEON verification, codesign, and zero-private-path-leak tests."""

from __future__ import annotations

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "rust_arm64"
MAX_BINARY_BYTES = 65_536

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".csv"}


def test_binary_exists_and_size_budget() -> None:
    assert ARM_BIN.exists(), f"Missing ARM64 binary: {ARM_BIN}"
    size = ARM_BIN.stat().st_size
    assert 4096 <= size <= MAX_BINARY_BYTES, f"Binary size {size} exceeds {MAX_BINARY_BYTES} B budget"


def test_zero_external_symbols_nm_u() -> None:
    proc = subprocess.run(["nm", "-u", str(ARM_BIN)], capture_output=True, text=True, check=False)
    # macOS `nm -u` prints nothing to stdout and "no symbols" to stderr for pure Mach-O binaries
    assert proc.stdout.strip() == "", f"Unexpected undefined external symbols:\n{proc.stdout}"


def test_valid_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(ARM_BIN)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"codesign verification failed:\n{proc.stdout}\n{proc.stderr}"


def test_neon_opcodes_and_no_mov_sp_bug() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True)
    lines = dis.splitlines()

    neon_2d = [ln for ln in lines if ".2d" in ln]
    neon_fma = [ln for ln in lines if re.search(r"\b(fmla|fmls)\.2d\b", ln)]
    svc_lines = [ln for ln in lines if "svc\t#0x80" in ln or "svc #0x80" in ln]
    cntvct_lines = [ln for ln in lines if "CNTVCT_EL0" in ln or "cntvct_el0" in ln]

    assert len(neon_2d) >= 100, f"Expected >= 100 128-bit NEON .2d opcodes, found {len(neon_2d)}"
    assert len(neon_fma) >= 20, f"Expected >= 20 NEON fmla/fmls.2d opcodes, found {len(neon_fma)}"
    assert len(svc_lines) >= 4, f"Expected direct XNU svc #0x80 syscalls, found {len(svc_lines)}"
    assert len(cntvct_lines) >= 4, f"Expected CNTVCT_EL0 timing reads, found {len(cntvct_lines)}"

    # CRITICAL ARM64 BUG GUARD: ensure ZERO `mov x*, sp` in entry prologue (first 40 instructions)
    insn_lines = [ln for ln in lines if re.match(r"^[0-9a-f]{16}\t", ln)]
    prologue = insn_lines[:40]
    bad_sp = [ln for ln in prologue if re.search(r"\bmov\tx\d+,\s*sp\b", ln)]
    assert not bad_sp, f"Detected forbidden `mov x*, sp` in entry prologue:\n{bad_sp}"


def test_zero_private_paths_and_no_github_workflows() -> None:
    assert not (ROOT / ".github" / "workflows").exists(), ".github/workflows must not exist (CI is local)"
    leaks = []
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in PRIVATE_PATH_RE.finditer(txt):
            # Ignore the regex pattern itself in this test file
            if rel == pathlib.Path("tests/test_binary_hygiene.py"):
                continue
            leaks.append(f"{rel}: {m.group(0)}")
    assert not leaks, "Found private host path leaks:\n" + "\n".join(leaks)
