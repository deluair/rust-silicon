"""Binary hygiene, full-disassembly reg-31 safety, NEON verification, codesign, and zero-leak tests."""

from __future__ import annotations

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "rust_arm64"
MAX_BINARY_BYTES = 65_536

# Private host paths, personal emails (excluding GitHub noreply), and local machine usernames
PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PRIVATE_USER_RE = re.compile(r"\b(ratna|mddeluairhossen|dulalm[45]|macmini|agentbox[23]?)\b", re.IGNORECASE)
TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".csv"}

# Register-31 encoding bug patterns (e.g. `sub x2, x14, xzr` when SP=31 was passed to shifted-reg ALU)
FORBIDDEN_REG31_PATTERNS = [
    re.compile(r"\b(add|sub|adds|subs|orr|and|eor)\s+x\d+,\s*x\d+,\s*xzr\b"),
    re.compile(r"\bmov\s+x\d+,\s*xzr\b"),
    re.compile(r"\b(add|adds|orr|and|eor)\s+x\d+,\s*xzr,\s*x\d+\b"),
]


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


def test_neon_opcodes_and_full_disassembly_reg31_hygiene() -> None:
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

    # CRITICAL ARM64 REG-31 BUG GUARD: scan the ENTIRE disassembly (every instruction, not just prologue!)
    insn_lines = [ln for ln in lines if re.match(r"^[0-9a-f]{16}\t", ln)]
    assert len(insn_lines) >= 1000, f"Unexpectedly short disassembly: {len(insn_lines)} instructions"

    bad_reg31 = []
    for ln in insn_lines:
        for pat in FORBIDDEN_REG31_PATTERNS:
            if pat.search(ln):
                bad_reg31.append(ln)
                break
    assert not bad_reg31, "Detected forbidden register-31 (SP/XZR) bug in disassembly:\n" + "\n".join(bad_reg31)


def test_zero_private_leaks_and_no_github_workflows() -> None:
    assert not (ROOT / ".github" / "workflows").exists(), ".github/workflows must not exist (CI is local)"
    leaks = []
    self_rel = pathlib.Path("tests/test_binary_hygiene.py")
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if rel == self_rel:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in (
            ("private-path", PRIVATE_PATH_RE),
            ("email", EMAIL_RE),
            ("private-user", PRIVATE_USER_RE),
        ):
            for m in pat.finditer(txt):
                leaks.append(f"{rel} [{label}]: {m.group(0)}")
    assert not leaks, "Found private leaks:\n" + "\n".join(leaks)
