"""Pure raw ARM64 + 128-bit NEON machine-code builder for Rust (1987) NFXP & Hotz-Miller CCP.

Emits a standalone signed macOS ARM64 Mach-O executable (`dist/rust_arm64`, <= 65,536 bytes)
with ZERO compiler, ZERO assembler, ZERO linker, ZERO libc, and ZERO libm:
  - Direct XNU syscalls (`svc #0x80`): open, lseek, mmap, write, close, exit
  - Pure 128-bit NEON FP64 SIMD (`v*.2d`) `exp_2d` (valid `(-708, 708]`, `< 5e-16` rel err)
    and `log_2d` (valid positive normal FP64 `[2^-1022, 1e307]`, `< 5e-16` rel err)
  - Vectorized Centered Bellman Contraction `T(e)` (Rust 1987 / Iskhakov et al. 2016)
  - O(S) Banded Sherman-Morrison Newton-Kantorovich linear solver solving U[y, h] = [F, 1]
    simultaneously in 128-bit NEON 2D lanes
  - Full NFXP MLE via Analytical Implicit-Function-Theorem Fisher Scoring (+ conditional expected Fisher SEs)
  - Hotz-Miller (1993) 2-step finite-dependence CCP inversion (2nd stage) + 2x2 Newton-Raphson pseudo-MLE
  - 500-point cold-start joint likelihood grid sweep in a single native call
  - Hardware monotonic compute-only timing (`cntvct_el0` / `cntfrq_el0`) + 17-digit FP64 output
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# Magic constants
MAGIC_IN = 0x5255535453494C31  # "RUSTSIL1"
MAGIC_OUT = 0x525553544F555431  # "RUSTOUT1"

# Input binary header offsets (relative to x20 = in_ptr)
IN_MAGIC = 0x00
IN_S = 0x08
IN_K = 0x10
IN_N_OBS = 0x18
IN_BETA = 0x20
IN_COST_SCALE = 0x28
IN_P0 = 0x30
IN_P1 = 0x38
IN_P2 = 0x40
IN_INIT_RC = 0x48
IN_INIT_TH1 = 0x50
IN_TOL = 0x58
IN_MAX_CONTR = 0x60
IN_MAX_NK = 0x68
IN_MAX_OUTER = 0x70
IN_DATA_OFF = 0x80

# Input bounds
MIN_S = 4
MAX_S = 96
MAX_K = 1_000_000

# Output binary header offsets (relative to x19 = ws_base; placed after scratchpad so
# output arrays grow dynamically without colliding with pointer cache or scratchpads)
OUT_BASE = 0x6000
OUT_MAGIC = OUT_BASE + 0x00
OUT_S = OUT_BASE + 0x08
OUT_K = OUT_BASE + 0x10
OUT_MLE_OUTER = OUT_BASE + 0x18
OUT_MLE_NK = OUT_BASE + 0x20
OUT_SWEEP_NK = OUT_BASE + 0x28
OUT_TICKS_MLE = OUT_BASE + 0x30
OUT_TICKS_HM = OUT_BASE + 0x38
OUT_TICKS_SWEEP = OUT_BASE + 0x40
OUT_CNTFRQ = OUT_BASE + 0x48
OUT_MLE_RC = OUT_BASE + 0x50
OUT_MLE_TH1 = OUT_BASE + 0x58
OUT_MLE_SE_RC = OUT_BASE + 0x60
OUT_MLE_SE_TH1 = OUT_BASE + 0x68
OUT_MLE_LL = OUT_BASE + 0x70
OUT_HM_RC = OUT_BASE + 0x78
OUT_HM_TH1 = OUT_BASE + 0x80
OUT_HM_LL = OUT_BASE + 0x88
OUT_BELLMAN_RES = OUT_BASE + 0x90
OUT_HM_FD_ERR = OUT_BASE + 0x98
OUT_HEADER_BYTES = 0xA0
OUT_ARRAYS_OFF = OUT_BASE + OUT_HEADER_BYTES

# Workspace pointer cache (relative to x19 = ws_base, fits directly in ldr/str imm)
PTR_IN_N0 = 0x2E00
PTR_IN_N1 = 0x2E08
PTR_IN_P1RF = 0x2E10
PTR_IN_SWEEP_RC = 0x2E18
PTR_IN_SWEEP_TH1 = 0x2E20
PTR_OUT_EV = 0x2E28
PTR_OUT_PREP = 0x2E30
PTR_OUT_DEV_HM = 0x2E38
PTR_OUT_SWEEP_LL = 0x2E40
PTR_OUT_SWEEP_EV0 = 0x2E48
VAL_OUT_TOTAL_BYTES = 0x2E50
VAL_S_BYTES = 0x2E58

# Scratchpad arrays (relative to x19 = ws_base, 16-byte aligned, supports even S <= 96)
WS_E = 0x3000
WS_W = 0x3300
WS_Q0 = 0x3600
WS_Q1 = 0x3900
WS_F = 0x3C00
WS_YH = 0x4000  # 1536 bytes: S pairs of [y_i, h_i]
WS_Z = 0x4600
WS_C = 0x4900
WS_X = 0x4C00
WS_DERC = 0x5000
WS_DETH = 0x5300
WS_TMP = 0x5600
WS_TMP2 = 0x5900


def emit_check_f64_finite(asm: Arm64Asm, d_reg: int, tmp_x: int, exit_code: int) -> None:
    """Exit with `exit_code` if d_reg is NaN or +/-Inf (IEEE-754 exponent == 0x7FF)."""
    ok_lbl = f"_fin_ok_{asm.pc_offset}"
    asm.fmov_x_d(tmp_x, d_reg)
    asm.ubfx(tmp_x, tmp_x, 52, 11)
    asm.cmp_imm(tmp_x, 2047)
    asm.b_cond("ne", ok_lbl)
    emit_exit(asm, exit_code)
    asm.label(ok_lbl)


def emit_ws_addr(asm: Arm64Asm, rd: int, offset: int) -> None:
    """Compute rd = x19 + offset using at most 2 ADD immediates."""
    hi = (offset >> 12) & 0xFFF
    lo = offset & 0xFFF
    if hi and lo:
        asm.add_imm(rd, 19, hi, shift12=True)
        asm.add_imm(rd, rd, lo)
    elif hi:
        asm.add_imm(rd, 19, hi, shift12=True)
    else:
        asm.add_imm(rd, 19, lo)


def emit_rodata_constants(asm: Arm64Asm) -> None:
    """Emit all FP64 and 128-bit NEON vector constants into rodata."""
    # Core scalar & vector FP64 constants
    asm.add_f64_const("k_zero", 0.0)
    asm.add_f64_const("k_one", 1.0)
    asm.add_f64_const("k_neg_one", -1.0)
    asm.add_f64_const("k_tol_grad", 1e-11)
    asm.add_f64_const("k_tol_step", 1e-13)
    asm.add_f64_const("k_det_eps", 1e-30)
    asm.add_f64_const("k_1000", 1000.0)
    asm.add_f64x2_const("v_zero", 0.0, 0.0)
    asm.add_f64x2_const("v_one", 1.0, 1.0)
    asm.add_f64x2_const("v_two", 2.0, 2.0)

    # exp_2d constants (Cody-Waite ln(2) split + degree-12 Taylor polynomial)
    asm.add_f64x2_const("v_exp_lo", -708.0)
    asm.add_f64x2_const("v_exp_hi", 708.0)
    asm.add_f64x2_const("v_inv_ln2", 1.44269504088896340736)
    asm.add_f64x2_const("v_ln2_hi", 0.693147180369123816490)
    asm.add_f64x2_const("v_ln2_lo", 1.90821492927058770002e-10)
    asm.add_u64x2_const("v_exp_bias", 1023)
    exp_coeffs = [
        ("v_ec12", 1.0 / 479001600.0),
        ("v_ec11", 1.0 / 39916800.0),
        ("v_ec10", 1.0 / 3628800.0),
        ("v_ec9", 1.0 / 362880.0),
        ("v_ec8", 1.0 / 40320.0),
        ("v_ec7", 1.0 / 5040.0),
        ("v_ec6", 1.0 / 720.0),
        ("v_ec5", 1.0 / 120.0),
        ("v_ec4", 1.0 / 24.0),
        ("v_ec3", 1.0 / 6.0),
        ("v_ec2", 0.5),
    ]
    for name, val in exp_coeffs:
        asm.add_f64x2_const(name, val)

    # log_2d constants (sqrt(2) centered mantissa shift + odd-power series 1/(2k+1))
    asm.add_u64x2_const("v_log_magic", 0x00095F619980C433)
    for d in (19, 17, 15, 13, 11, 9, 7, 5, 3):
        asm.add_f64x2_const(f"v_lc{d}", 1.0 / float(d))

    # 17-digit scientific printer constants
    asm.add_f64_const("p_1e16", 1e16)
    asm.add_f64_const("p_1em16", 1e-16)
    asm.add_f64_const("p_1em15", 1e-15)
    asm.add_f64_const("p_1e8", 1e8)
    asm.add_f64_const("p_1em8", 1e-8)
    asm.add_f64_const("p_1em7", 1e-7)
    asm.add_f64_const("p_1e4", 1e4)
    asm.add_f64_const("p_1em4", 1e-4)
    asm.add_f64_const("p_1em3", 1e-3)
    asm.add_f64_const("p_1e2", 1e2)
    asm.add_f64_const("p_1em2", 1e-2)
    asm.add_f64_const("p_1em1", 1e-1)
    asm.add_f64_const("p_10", 10.0)


def emit_exp_2d_subroutine(asm: Arm64Asm) -> None:
    """Vectorized 128-bit NEON FP64 exp(V0.2D) -> V0.2D (< 5e-16 rel err, zero libm).

    Preserves V8..V15 and all GP registers. Clobbers V0..V7, V16..V20.
    """
    asm.label("_exp_2d")
    asm.ldr_q_lit(16, "v_exp_lo")
    asm.fcmgt_2d(17, 0, 16)  # mask = (x > -708.0)
    asm.fmax_2d(0, 0, 16)
    asm.ldr_q_lit(18, "v_exp_hi")
    asm.fmin_2d(0, 0, 18)

    # k_f = rint(x / ln2)
    asm.ldr_q_lit(19, "v_inv_ln2")
    asm.fmul_2d(1, 0, 19)
    asm.frintn_2d(1, 1)

    # r = (x - k_f * LN2_HI) - k_f * LN2_LO
    asm.orr_v16b(2, 0, 0)
    asm.ldr_q_lit(19, "v_ln2_hi")
    asm.fmls_2d(2, 1, 19)
    asm.ldr_q_lit(19, "v_ln2_lo")
    asm.fmls_2d(2, 1, 19)

    # Degree-12 alternating Horner: 1 + r*(1 + r*(1/2 + ... + r/12!))
    asm.ldr_q_lit(3, "v_ec12")
    coeffs = ["v_ec11", "v_ec10", "v_ec9", "v_ec8", "v_ec7", "v_ec6", "v_ec5", "v_ec4", "v_ec3", "v_ec2", "v_one", "v_one"]
    cur = 3
    for cname in coeffs:
        nxt = 4 if cur == 3 else 3
        asm.ldr_q_lit(nxt, cname)
        asm.fmla_2d(nxt, 2, cur)
        cur = nxt
    # cur holds poly(r)

    # 2^k via IEEE-754 exponent bit-shift
    asm.fcvtns_2d(5, 1)
    asm.ldr_q_lit(6, "v_exp_bias")
    asm.add_2d(5, 5, 6)
    asm.shl_2d(5, 5, 52)
    asm.fmul_2d(0, cur, 5)
    asm.and_v16b(0, 0, 17)
    asm.ret()


def emit_log_2d_subroutine(asm: Arm64Asm) -> None:
    """Vectorized 128-bit NEON FP64 log(V0.2D) -> V0.2D (< 3e-16 rel err, zero libm).

    Input lanes must be positive normal FP64. Preserves V8..V15 and all GP registers.
    Clobbers V0..V7, V16..V20.
    """
    asm.label("_log_2d")
    asm.ldr_q_lit(1, "v_log_magic")
    asm.add_2d(2, 0, 1)
    asm.sshr_2d(2, 2, 52)
    asm.ldr_q_lit(3, "v_exp_bias")
    asm.sub_2d(2, 2, 3)  # k_i
    asm.shl_2d(4, 2, 52)
    asm.sub_2d(5, 0, 4)  # m in [sqrt(2)/2, sqrt(2))

    asm.ldr_q_lit(6, "v_one")
    asm.fsub_2d(16, 5, 6)  # m - 1
    asm.fadd_2d(17, 5, 6)  # m + 1
    asm.fdiv_2d(16, 16, 17)  # t = (m - 1)/(m + 1)
    asm.fmul_2d(17, 16, 16)  # s = t^2

    asm.ldr_q_lit(3, "v_lc19")
    cur = 3
    for cname in ("v_lc17", "v_lc15", "v_lc13", "v_lc11", "v_lc9", "v_lc7", "v_lc5", "v_lc3", "v_one"):
        nxt = 4 if cur == 3 else 3
        asm.ldr_q_lit(nxt, cname)
        asm.fmla_2d(nxt, 17, cur)
        cur = nxt

    asm.ldr_q_lit(18, "v_two")
    asm.fmul_2d(16, 16, 18)
    asm.fmul_2d(16, 16, cur)  # ln(m)

    asm.scvtf_2d(2, 2)  # k_f
    asm.ldr_q_lit(19, "v_ln2_lo")
    asm.fmla_2d(16, 2, 19)
    asm.ldr_q_lit(20, "v_ln2_hi")
    asm.fmla_2d(16, 2, 20)
    asm.orr_v16b(0, 16, 16)
    asm.ret()


def emit_pmul_neon_subroutine(asm: Arm64Asm) -> None:
    """Compute dst = P @ src across S (even, >= 4) states using 128-bit NEON 2D.

    Input: x0 = src_ptr, x1 = dst_ptr (globals: x20 = in_ptr, x21 = S).
    Preserves x19..x28, v8..v15. Clobbers x2..x6, v0..v7.
    """
    asm.label("_pmul_neon")
    # Broadcast p0, p1, p2 into v4, v5, v6
    asm.ldr_d(4, 20, IN_P0)
    asm.ldr_d(5, 20, IN_P1)
    asm.ldr_d(6, 20, IN_P2)
    asm.dup_2d_elem0(4, 4)
    asm.dup_2d_elem0(5, 5)
    asm.dup_2d_elem0(6, 6)

    # Vector loop: i = 0, 2, ..., S - 4 (count = (S - 2) / 2 pairs)
    asm.sub_imm(2, 21, 2)
    asm.lsr_imm(2, 2, 1)  # pair count
    asm.mov(3, 0)  # src cursor
    asm.mov(4, 1)  # dst cursor

    loop_lbl = "_pmul_loop"
    asm.label(loop_lbl)
    asm.ldr_q(0, 3, 0)  # [src[i], src[i+1]]
    asm.ldur_q(1, 3, 8)  # [src[i+1], src[i+2]]
    asm.ldr_q(2, 3, 16)  # [src[i+2], src[i+3]]
    asm.fmul_2d(3, 4, 0)  # p0 * src[i..i+1]
    asm.fmla_2d(3, 5, 1)  # + p1 * src[i+1..i+2]
    asm.fmla_2d(3, 6, 2)  # + p2 * src[i+2..i+3]
    asm.str_q_post(3, 4, 16)
    asm.add_imm(3, 3, 16)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", loop_lbl)

    # Boundary states S-2 and S-1 (3 points at src[S-2], src[S-1]):
    # At loop end, x3 = src + (S-2)*8, x4 = dst + (S-2)*8
    asm.ldr_d(0, 3, 0)  # src[S-2]
    asm.ldr_d(1, 3, 8)  # src[S-1]
    asm.fadd_d(2, 5, 6)  # p1 + p2 (lane 0 of v5, v6)
    asm.fmul_d(3, 4, 0)  # p0 * src[S-2]
    asm.fmadd_d(3, 2, 1, 3)  # + (p1 + p2) * src[S-1]
    asm.str_d(3, 4, 0)  # dst[S-2]
    asm.str_d(1, 4, 8)  # dst[S-1] = src[S-1]
    asm.ret()


def _emit_inline_exp_2x2d(
    asm: Arm64Asm,
    xa: int,
    xb: int,
    r_lo: int,
    r_inv_ln2: int,
    r_ln2_hi: int,
    r_ln2_lo: int,
    r_one: int,
    r_bias: int,
    t0: int,
    t1: int,
    t2: int,
    t3: int,
    t4: int,
    t5: int,
    t6: int,
    t7: int,
) -> None:
    """Inlined 4-wide (2x 128-bit NEON 2D) exp(xa), exp(xb) for inputs <= 0.

    Uses hoisted loop-invariant constants (r_lo..r_bias) and two interleaved FMA chains
    to saturate Apple Silicon's 4-wide NEON FP64 pipelines. Results returned in xa, xb.
    Clobbers t0..t7.
    """
    # Clamp below at -708.0 and save > -708 masks in t6, t7
    asm.fcmgt_2d(t6, xa, r_lo)
    asm.fcmgt_2d(t7, xb, r_lo)
    asm.fmax_2d(xa, xa, r_lo)
    asm.fmax_2d(xb, xb, r_lo)

    # k_f = rint(x * inv_ln2)
    asm.fmul_2d(t0, xa, r_inv_ln2)
    asm.fmul_2d(t1, xb, r_inv_ln2)
    asm.frintn_2d(t0, t0)
    asm.frintn_2d(t1, t1)

    # r = (x - k_f * LN2_HI) - k_f * LN2_LO (in xa, xb)
    asm.fmls_2d(xa, t0, r_ln2_hi)
    asm.fmls_2d(xb, t1, r_ln2_hi)
    asm.fmls_2d(xa, t0, r_ln2_lo)
    asm.fmls_2d(xb, t1, r_ln2_lo)

    # Interleaved degree-12 Horner polynomial across both NEON chains (alternating pairs, zero copy-back)
    asm.ldr_q_lit(t2, "v_ec12")
    asm.orr_v16b(t3, t2, t2)
    cur_a, cur_b, nxt_a, nxt_b = t2, t3, t4, t5
    for cname in (
        "v_ec11",
        "v_ec10",
        "v_ec9",
        "v_ec8",
        "v_ec7",
        "v_ec6",
        "v_ec5",
        "v_ec4",
        "v_ec3",
        "v_ec2",
    ):
        asm.ldr_q_lit(nxt_a, cname)
        asm.orr_v16b(nxt_b, nxt_a, nxt_a)
        asm.fmla_2d(nxt_a, xa, cur_a)
        asm.fmla_2d(nxt_b, xb, cur_b)
        cur_a, cur_b, nxt_a, nxt_b = nxt_a, nxt_b, cur_a, cur_b
    # Final two Horner steps with hoisted r_one (no literal load!)
    asm.orr_v16b(nxt_a, r_one, r_one)
    asm.orr_v16b(nxt_b, r_one, r_one)
    asm.fmla_2d(nxt_a, xa, cur_a)
    asm.fmla_2d(nxt_b, xb, cur_b)
    cur_a, cur_b, nxt_a, nxt_b = nxt_a, nxt_b, cur_a, cur_b
    asm.orr_v16b(nxt_a, r_one, r_one)
    asm.orr_v16b(nxt_b, r_one, r_one)
    asm.fmla_2d(nxt_a, xa, cur_a)
    asm.fmla_2d(nxt_b, xb, cur_b)
    cur_a, cur_b = nxt_a, nxt_b

    # Scale by 2^k and zero underflows
    asm.fcvtns_2d(t0, t0)
    asm.fcvtns_2d(t1, t1)
    asm.add_2d(t0, t0, r_bias)
    asm.add_2d(t1, t1, r_bias)
    asm.shl_2d(t0, t0, 52)
    asm.shl_2d(t1, t1, 52)
    asm.fmul_2d(xa, cur_a, t0)
    asm.fmul_2d(xb, cur_b, t1)
    asm.and_v16b(xa, xa, t6)
    asm.and_v16b(xb, xb, t7)


def _emit_inline_log_2x2d(
    asm: Arm64Asm,
    xa: int,
    xb: int,
    r_magic: int,
    r_bias: int,
    r_one: int,
    r_two: int,
    r_ln2_hi: int,
    r_ln2_lo: int,
    t0: int,
    t1: int,
    t2: int,
    t3: int,
    t4: int,
    t5: int,
    t6: int,
    t7: int,
) -> None:
    """Inlined 4-wide (2x 128-bit NEON 2D) log(xa), log(xb) for positive normal FP64.

    Results returned in xa, xb. Clobbers t0..t7.
    """
    asm.add_2d(t0, xa, r_magic)
    asm.add_2d(t1, xb, r_magic)
    asm.sshr_2d(t0, t0, 52)
    asm.sshr_2d(t1, t1, 52)
    asm.sub_2d(t0, t0, r_bias)  # k_ia
    asm.sub_2d(t1, t1, r_bias)  # k_ib
    asm.shl_2d(t2, t0, 52)
    asm.shl_2d(t3, t1, 52)
    asm.sub_2d(t2, xa, t2)  # m_a
    asm.sub_2d(t3, xb, t3)  # m_b

    asm.fsub_2d(t4, t2, r_one)
    asm.fsub_2d(t5, t3, r_one)
    asm.fadd_2d(t2, t2, r_one)
    asm.fadd_2d(t3, t3, r_one)
    asm.fdiv_2d(xa, t4, t2)  # t_a
    asm.fdiv_2d(xb, t5, t3)  # t_b
    asm.fmul_2d(t6, xa, xa)  # s_a
    asm.fmul_2d(t7, xb, xb)  # s_b

    asm.ldr_q_lit(t2, "v_lc19")
    asm.orr_v16b(t3, t2, t2)
    cur_a, cur_b, nxt_a, nxt_b = t2, t3, t4, t5
    for cname in ("v_lc17", "v_lc15", "v_lc13", "v_lc11", "v_lc9", "v_lc7", "v_lc5", "v_lc3"):
        asm.ldr_q_lit(nxt_a, cname)
        asm.orr_v16b(nxt_b, nxt_a, nxt_a)
        asm.fmla_2d(nxt_a, t6, cur_a)
        asm.fmla_2d(nxt_b, t7, cur_b)
        cur_a, cur_b, nxt_a, nxt_b = nxt_a, nxt_b, cur_a, cur_b
    asm.orr_v16b(nxt_a, r_one, r_one)
    asm.orr_v16b(nxt_b, r_one, r_one)
    asm.fmla_2d(nxt_a, t6, cur_a)
    asm.fmla_2d(nxt_b, t7, cur_b)

    asm.fmul_2d(xa, xa, r_two)
    asm.fmul_2d(xb, xb, r_two)
    asm.fmul_2d(xa, xa, nxt_a)  # lnm_a
    asm.fmul_2d(xb, xb, nxt_b)  # lnm_b

    asm.scvtf_2d(t0, t0)
    asm.scvtf_2d(t1, t1)
    asm.fmla_2d(xa, t0, r_ln2_lo)
    asm.fmla_2d(xb, t1, r_ln2_lo)
    asm.fmla_2d(xa, t0, r_ln2_hi)
    asm.fmla_2d(xb, t1, r_ln2_hi)


def emit_bellman_step_subroutine(asm: Arm64Asm) -> None:
    """Evaluate one centered Bellman operator T(e) using 4-wide (2x128-bit) NEON 2D SIMD.

    Uses the exact single-exp log-sum-exp identity:
      W(x) = max(v0, v1) + log(1 + exp(-|v0 - v1|))
    - When update_e_flag == 1 (contraction phase): skips q0/q1 divisions completely!
    - When update_e_flag == 0 (NK / eval phase): computes q0, q1 via 1 fdiv + fcmge/bsl.
    - 2x unrolled (4 FP64 states/iter) with hoisted loop-invariant NEON constants.

    Inputs: d0 = RC, x0 = update_e_flag.
    Outputs: d0 = pw0, d1 = max_abs_F.
    Preserves x19..x28, v8..v15.
    """
    asm.label("_bellman_step")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)
    asm.sub_imm(SP, SP, 128)
    asm.stp_q(8, 9, SP, 0)
    asm.stp_q(10, 11, SP, 32)
    asm.stp_q(12, 13, SP, 64)
    asm.stp_q(14, 15, SP, 96)

    asm.mov(28, 0)  # x28 = update_e_flag

    # Hoisted loop-invariant constants across ALL 4-state iterations:
    # v8  = [beta, beta]
    # v9  = [-RC, -RC]
    # v16 = v_exp_lo (-708.0)
    # v17 = v_inv_ln2
    # v18 = v_ln2_hi
    # v19 = v_ln2_lo
    # v20 = v_one (1.0)
    # v21 = v_exp_bias (1023)
    # v22 = v_log_magic
    # v23 = v_two (2.0)
    asm.ldr_d(8, 20, IN_BETA)
    asm.dup_2d_elem0(8, 8)
    asm.fneg_d(9, 0)
    asm.dup_2d_elem0(9, 9)
    asm.ldr_q_lit(16, "v_exp_lo")
    asm.ldr_q_lit(17, "v_inv_ln2")
    asm.ldr_q_lit(18, "v_ln2_hi")
    asm.ldr_q_lit(19, "v_ln2_lo")
    asm.ldr_q_lit(20, "v_one")
    asm.ldr_q_lit(21, "v_exp_bias")
    asm.ldr_q_lit(22, "v_log_magic")
    asm.ldr_q_lit(23, "v_two")

    emit_ws_addr(asm, 24, WS_C)
    emit_ws_addr(asm, 25, WS_E)
    emit_ws_addr(asm, 26, WS_W)
    emit_ws_addr(asm, 27, WS_Q0)
    emit_ws_addr(asm, 12, WS_Q1)

    # Branch between fast contraction pass (update_e != 0, NO q0/q1) and full NK pass (update_e == 0)
    full_pass = "_bstep_full"
    after_p1 = "_bstep_after_p1"
    asm.cbz(28, full_pass)

    # ---- FAST CONTRACTION PASS (4 states/iter, ZERO fdiv for q0/q1!) ----
    asm.lsr_imm(13, 21, 2)  # S // 4 quads
    c4_lp = "_bstep_c4"
    c4_tail = "_bstep_c4_tail"
    asm.cbz(13, c4_tail)
    asm.label(c4_lp)
    asm.ldp_q_post(10, 11, 24, 32)  # c_a, c_b
    asm.ldp_q_post(12, 13, 25, 32)  # e_a, e_b
    asm.fmul_2d(12, 8, 12)
    asm.fmul_2d(13, 8, 13)
    asm.fsub_2d(10, 12, 10)  # v0_a
    asm.fsub_2d(11, 13, 11)  # v0_b
    asm.fmax_2d(14, 10, 9)  # m_a
    asm.fmax_2d(15, 11, 9)  # m_b
    asm.fabd_2d(0, 10, 9)  # |v0_a - v1|
    asm.fabd_2d(1, 11, 9)  # |v0_b - v1|
    asm.fneg_2d(0, 0)  # -|v0_a - v1|
    asm.fneg_2d(1, 1)  # -|v0_b - v1|
    _emit_inline_exp_2x2d(asm, 0, 1, 16, 17, 18, 19, 20, 21, 2, 3, 4, 5, 6, 7, 24, 25)
    asm.fadd_2d(0, 0, 20)  # 1 + em_a
    asm.fadd_2d(1, 1, 20)  # 1 + em_b
    _emit_inline_log_2x2d(asm, 0, 1, 22, 21, 20, 23, 18, 19, 2, 3, 4, 5, 6, 7, 24, 25)
    asm.fadd_2d(0, 0, 14)  # W_a
    asm.fadd_2d(1, 1, 15)  # W_b
    asm.stp_q_post(0, 1, 26, 32)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", c4_lp)

    # Tail pair if (S & 2) != 0 (e.g., S = 90 = 22*4 + 2)
    asm.label(c4_tail)
    asm.tbz(21, 1, after_p1)
    asm.ldr_q(10, 24, 0)
    asm.ldr_q(12, 25, 0)
    asm.fmul_2d(12, 8, 12)
    asm.fsub_2d(10, 12, 10)  # v0
    asm.fmax_2d(14, 10, 9)  # m
    asm.fabd_2d(0, 10, 9)
    asm.fneg_2d(0, 0)
    asm.bl("_exp_2d")
    asm.fadd_2d(0, 0, 20)
    asm.bl("_log_2d")
    asm.fadd_2d(0, 0, 14)
    asm.str_q(0, 26, 0)
    asm.b(after_p1)

    # ---- FULL NK / EVAL PASS (4 states/iter, single exp + single fdiv for q0/q1!) ----
    asm.label(full_pass)
    asm.lsr_imm(13, 21, 2)  # S // 4 quads
    f4_lp = "_bstep_f4"
    f4_tail = "_bstep_f4_tail"
    asm.cbz(13, f4_tail)
    asm.label(f4_lp)
    asm.ldp_q_post(10, 11, 24, 32)  # c_a, c_b
    asm.ldp_q_post(12, 13, 25, 32)  # e_a, e_b
    asm.fmul_2d(12, 8, 12)
    asm.fmul_2d(13, 8, 13)
    asm.fsub_2d(10, 12, 10)  # v0_a
    asm.fsub_2d(11, 13, 11)  # v0_b
    asm.fcmge_2d(26, 10, 9)  # mask_a: v0_a >= v1
    asm.fcmge_2d(27, 11, 9)  # mask_b: v0_b >= v1
    asm.fmax_2d(14, 10, 9)  # m_a
    asm.fmax_2d(15, 11, 9)  # m_b
    asm.fabd_2d(0, 10, 9)
    asm.fabd_2d(1, 11, 9)
    asm.fneg_2d(0, 0)
    asm.fneg_2d(1, 1)
    _emit_inline_exp_2x2d(asm, 0, 1, 16, 17, 18, 19, 20, 21, 2, 3, 4, 5, 6, 7, 24, 25)
    # Save em_a, em_b in v28, v29; den = 1 + em in v0, v1
    asm.orr_v16b(28, 0, 0)
    asm.orr_v16b(29, 1, 1)
    asm.fadd_2d(0, 0, 20)  # den_a
    asm.fadd_2d(1, 1, 20)  # den_b
    # Compute q_hi = 1 / den, q_lo = em * q_hi
    asm.fdiv_2d(30, 20, 0)  # q_hi_a
    asm.fdiv_2d(31, 20, 1)  # q_hi_b
    asm.fmul_2d(28, 28, 30)  # q_lo_a
    asm.fmul_2d(29, 29, 31)  # q_lo_b
    # q0 = mask ? q_hi : q_lo ; q1 = mask ? q_lo : q_hi
    asm.orr_v16b(10, 26, 26)
    asm.orr_v16b(11, 27, 27)
    asm.bsl_16b(10, 30, 28)  # q0_a
    asm.bsl_16b(11, 31, 29)  # q0_b
    asm.stp_q_post(10, 11, 27, 32)
    asm.bsl_16b(26, 28, 30)  # q1_a
    asm.bsl_16b(27, 29, 31)  # q1_b
    asm.stp_q_post(26, 27, 12, 32)

    # W = m + log(den)
    _emit_inline_log_2x2d(asm, 0, 1, 22, 21, 20, 23, 18, 19, 2, 3, 4, 5, 6, 7, 24, 25)
    asm.fadd_2d(0, 0, 14)
    asm.fadd_2d(1, 1, 15)
    asm.stp_q_post(0, 1, 26, 32)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", f4_lp)

    # Tail pair if (S & 2) != 0
    asm.label(f4_tail)
    asm.tbz(21, 1, after_p1)
    asm.ldr_q(10, 24, 0)
    asm.ldr_q(12, 25, 0)
    asm.fmul_2d(12, 8, 12)
    asm.fsub_2d(10, 12, 10)  # v0
    asm.fcmge_2d(26, 10, 9)  # mask: v0 >= v1
    asm.fmax_2d(14, 10, 9)  # m
    asm.fabd_2d(0, 10, 9)
    asm.fneg_2d(0, 0)
    asm.bl("_exp_2d")
    asm.orr_v16b(28, 0, 0)  # em
    asm.fadd_2d(0, 0, 20)  # den
    asm.fdiv_2d(30, 20, 0)  # q_hi
    asm.fmul_2d(28, 28, 30)  # q_lo
    asm.orr_v16b(10, 26, 26)
    asm.bsl_16b(10, 30, 28)  # q0
    asm.str_q(10, 27, 0)
    asm.bsl_16b(26, 28, 30)  # q1
    asm.str_q(26, 12, 0)
    asm.bl("_log_2d")
    asm.fadd_2d(0, 0, 14)
    asm.str_q(0, 26, 0)

    asm.label(after_p1)
    # tmp = P @ W
    emit_ws_addr(asm, 0, WS_W)
    emit_ws_addr(asm, 1, WS_TMP)
    asm.bl("_pmul_neon")

    # Pass 2: Te = tmp - pw0; F = e - Te; track max|F|; optionally update e = Te (hoisted branch!)
    emit_ws_addr(asm, 24, WS_TMP)
    emit_ws_addr(asm, 25, WS_E)
    emit_ws_addr(asm, 26, WS_F)
    asm.ldr_d(10, 24, 0)  # d10 = pw0
    asm.dup_2d_elem0(11, 10)  # v11 = [pw0, pw0]
    asm.movi_2d_zero(12)  # v12 = max|F| accumulator [0.0, 0.0]
    asm.lsr_imm(13, 21, 1)

    pass2_noupd = "_bstep_p2_noupd"
    pass2_upd = "_bstep_p2_upd"
    done_upd = "_bstep_done_upd"
    asm.cbz(28, pass2_noupd)

    asm.label(pass2_upd)
    asm.ldr_q_post(0, 24, 16)  # PW[i..i+1]
    asm.ldr_q(1, 25, 0)  # e[i..i+1]
    asm.fsub_2d(2, 0, 11)  # Te = PW - pw0
    asm.fsub_2d(3, 1, 2)  # F = e - Te
    asm.str_q_post(3, 26, 16)
    asm.fabs_2d(4, 3)
    asm.fmax_2d(12, 12, 4)
    asm.str_q_post(2, 25, 16)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", pass2_upd)
    # Enforce exact e[0] = 0.0
    emit_ws_addr(asm, 25, WS_E)
    asm.movi_2d_zero(0)
    asm.str_d(0, 25, 0)
    asm.b(done_upd)

    asm.label(pass2_noupd)
    asm.ldr_q_post(0, 24, 16)  # PW[i..i+1]
    asm.ldr_q_post(1, 25, 16)  # e[i..i+1]
    asm.fsub_2d(2, 0, 11)  # Te = PW - pw0
    asm.fsub_2d(3, 1, 2)  # F = e - Te
    asm.str_q_post(3, 26, 16)
    asm.fabs_2d(4, 3)
    asm.fmax_2d(12, 12, 4)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", pass2_noupd)
    asm.label(done_upd)

    # Return d0 = pw0, d1 = max_abs_F
    asm.fmov_d(0, 10)
    asm.fmaxp_d(1, 12)

    asm.ldp_q(8, 9, SP, 0)
    asm.ldp_q(10, 11, SP, 32)
    asm.ldp_q(12, 13, SP, 64)
    asm.ldp_q(14, 15, SP, 96)
    asm.add_imm(SP, SP, 128)
    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_solve_j_sm_subroutine(asm: Arm64Asm) -> None:
    """Exact O(S) Banded Sherman-Morrison linear solver (U + 1 r^T) z = rhs in 128-bit NEON 2D.

    Solves U y = rhs and U h = 1 simultaneously in interleaved 128-bit NEON pairs [y_i, h_i],
    then applies rank-1 Sherman-Morrison z = y - (r^T y / (1 + r^T h)) h.

    Inputs: x0 = rhs_ptr, x1 = out_z_ptr (uses q0[] in workspace, beta/p0/p1/p2 in x20).
    Preserves x19..x28, v8..v15. Clobbers x2..x9, v0..v7, v16..v23.
    """
    asm.label("_solve_j_sm")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    asm.mov(24, 0)  # x24 = rhs_ptr
    asm.mov(25, 1)  # x25 = out_z_ptr
    emit_ws_addr(asm, 2, WS_Q0)  # x2 = q0_ptr
    emit_ws_addr(asm, 3, WS_YH)  # x3 = yh_ptr

    # Load constants into v16..v20:
    # d16 = beta, d17 = beta*p0, d18 = beta*p1, d19 = beta*p2, d20 = 1.0
    asm.ldr_d(16, 20, IN_BETA)
    asm.ldr_d(0, 20, IN_P0)
    asm.ldr_d(1, 20, IN_P1)
    asm.ldr_d(2, 20, IN_P2)
    asm.fmul_d(17, 16, 0)  # bp0
    asm.fmul_d(18, 16, 1)  # bp1
    asm.fmul_d(19, 16, 2)  # bp2
    asm.ldr_d_lit(20, "k_one")

    # Index i = S - 1
    asm.sub_imm(4, 21, 1)  # x4 = S - 1
    asm.ldr_d_reg_lsl3(0, 2, 4)  # q0[S-1]
    asm.fmsub_d(3, 16, 0, 20)  # d = 1 - beta * q0[S-1]
    asm.dup_2d_elem0(3, 3)  # [d, d]
    asm.ldr_d_reg_lsl3(4, 24, 4)  # rhs[S-1]
    asm.ins_d_from_d0(4, 1, 20)  # [rhs[S-1], 1.0]
    asm.fdiv_2d(21, 4, 3)  # v21 = yh[S-1] = [y_{S-1}, h_{S-1}]
    # Store yh[S-1] at x3 + (S-1)*16
    asm.lsl_imm(5, 4, 4)  # (S-1)*16
    asm.add(6, 3, 5)  # x6 = &yh[S-1]
    asm.str_q(21, 6, 0)

    # Index i = S - 2
    asm.sub_imm(4, 21, 2)  # x4 = S - 2
    asm.ldr_d_reg_lsl3(5, 2, 4)  # q0[S-2]
    asm.fmsub_d(3, 17, 5, 20)  # d = 1 - bp0 * q0[S-2]
    asm.dup_2d_elem0(3, 3)
    asm.fadd_d(6, 18, 19)  # bp1 + bp2
    asm.fmul_d(6, 6, 0)  # a1 = (bp1 + bp2) * q0[S-1]  (d0 still = q0[S-1]!)
    asm.ldr_d_reg_lsl3(4, 24, 4)  # rhs[S-2]
    asm.ins_d_from_d0(4, 1, 20)  # [rhs[S-2], 1.0]
    asm.fmla_2d_elem0(4, 21, 6)  # [rhs[S-2], 1] + a1 * yh[S-1]
    asm.fdiv_2d(22, 4, 3)  # v22 = yh[S-2]
    asm.sub_imm(6, 6, 16)
    asm.str_q(22, 6, 0)

    # Now v22 = yh[i+1], v21 = yh[i+2]; d5 = q0[i+1], d0 = q0[i+2]
    # Main backward loop: i = S - 3 down to 0
    asm.sub_imm(4, 21, 3)  # x4 = S - 3
    asm.fmov_d(7, 0)  # d7 = q0[i+2]
    asm.fmov_d(0, 5)  # d0 = q0[i+1]
    bwd_lbl = "_solve_j_bwd"
    asm.label(bwd_lbl)
    asm.ldr_d_reg_lsl3(5, 2, 4)  # d5 = q0[i]
    asm.fmsub_d(3, 17, 5, 20)  # d = 1 - bp0 * q0[i]
    asm.dup_2d_elem0(3, 3)
    asm.fmul_d(6, 18, 0)  # a1 = bp1 * q0[i+1]
    asm.fmul_d(23, 19, 7)  # a2 = bp2 * q0[i+2]

    asm.ldr_d_reg_lsl3(4, 24, 4)  # rhs[i]
    asm.ins_d_from_d0(4, 1, 20)  # [rhs[i], 1.0]
    asm.fmla_2d_elem0(4, 21, 23)  # + a2 * yh[i+2] (already ready; off critical path!)
    asm.fmla_2d_elem0(4, 22, 6)  # + a1 * yh[i+1] (critical path from previous fdiv)
    asm.fdiv_2d(4, 4, 3)  # yh[i]

    asm.sub_imm(6, 6, 16)
    asm.str_q(4, 6, 0)

    # Shift state registers for next iteration
    asm.orr_v16b(21, 22, 22)  # yh[i+2] <- yh[i+1]
    asm.orr_v16b(22, 4, 4)  # yh[i+1] <- yh[i]
    asm.fmov_d(7, 0)  # q0[i+2] <- q0[i+1]
    asm.fmov_d(0, 5)  # q0[i+1] <- q0[i]

    asm.subs_imm(4, 4, 1)
    asm.b_cond("ge", bwd_lbl)

    # Sherman-Morrison 3-state NEON 2D dot product:
    # [ry, rh] = bp0*q0[0]*yh[0] + bp1*q0[1]*yh[1] + bp2*q0[2]*yh[2]
    asm.ldr_d(0, 2, 0)  # q0[0]
    asm.ldr_d(1, 2, 8)  # q0[1]
    asm.ldr_d(4, 2, 16)  # q0[2]
    asm.fmul_d(0, 17, 0)
    asm.fmul_d(1, 18, 1)
    asm.fmul_d(4, 19, 4)

    asm.ldr_q(5, 3, 0)  # yh[0]
    asm.ldr_q(6, 3, 16)  # yh[1]
    asm.ldr_q(7, 3, 32)  # yh[2]
    asm.fmul_2d_elem0(5, 5, 0)
    asm.fmla_2d_elem0(5, 6, 1)
    asm.fmla_2d_elem0(5, 7, 4)  # v5 = [ry, rh]

    # alpha = ry / (1.0 + rh) with singularity/finiteness guard
    asm.dup_2d_elem1(6, 5)  # d6 = rh
    asm.fadd_d(6, 20, 6)  # 1.0 + rh
    asm.fabs_d(7, 6)
    emit_check_f64_finite(asm, 7, 9, 8)
    asm.ldr_d_lit(4, "k_det_eps")
    asm.fcmp_d(7, 4)
    sm_ok = "_solve_j_sm_ok"
    asm.b_cond("gt", sm_ok)
    emit_exit(asm, 8)
    asm.label(sm_ok)
    asm.fdiv_d(6, 5, 6)  # alpha = ry / (1.0 + rh)
    emit_check_f64_finite(asm, 6, 9, 8)
    asm.dup_2d_elem0(6, 6)  # v6 = [alpha, alpha]

    # Final vectorized update: z[i..i+1] = y[i..i+1] - alpha * h[i..i+1]
    asm.mov(7, 3)  # yh cursor
    asm.mov(8, 25)  # out_z cursor
    asm.lsr_imm(9, 21, 1)  # S / 2 pairs
    upd_lbl = "_solve_j_upd"
    asm.label(upd_lbl)
    asm.ldp_q_post(0, 1, 7, 32)  # v0 = [y_i, h_i], v1 = [y_{i+1}, h_{i+1}]
    asm.trn1_2d(2, 0, 1)  # [y_i, y_{i+1}]
    asm.trn2_2d(3, 0, 1)  # [h_i, h_{i+1}]
    asm.fmls_2d(2, 6, 3)  # y - alpha * h
    asm.str_q_post(2, 8, 16)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", upd_lbl)

    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_solve_nfxp_inner_subroutine(asm: Arm64Asm) -> None:
    """Full Rust (1987) polyalgorithm: Contraction + Banded Sherman-Morrison NK + LL.

    Inputs:
      d0 = RC, d1 = th1
      x0 = n_contr, x1 = cold_start_flag (1 -> zero e[], 0 -> keep e[])
    Outputs:
      d0 = LL, d1 = EV[0], d2 = pw0, x0 = nk_used
    Preserves x19..x28, v8..v15.
    """
    asm.label("_solve_nfxp_inner")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.sub_imm(SP, SP, 64)
    asm.stp_q(8, 9, SP, 0)
    asm.stp_q(10, 11, SP, 32)

    asm.fmov_d(8, 0)  # d8 = RC
    asm.fmov_d(9, 1)  # d9 = th1
    asm.mov(24, 0)  # x24 = n_contr
    asm.mov(25, 1)  # x25 = cold_start_flag
    asm.ldr_d(10, 20, IN_TOL)  # d10 = tol

    # 1. Build c_vec[i..i+1] = (cost_scale * th1) * x_vec[i..i+1]
    asm.ldr_d(0, 20, IN_COST_SCALE)
    asm.fmul_d(0, 0, 9)
    asm.dup_2d_elem0(0, 0)
    emit_ws_addr(asm, 2, WS_X)
    emit_ws_addr(asm, 3, WS_C)
    asm.lsr_imm(4, 21, 1)
    c_loop = "_inner_c_loop"
    asm.label(c_loop)
    asm.ldr_q_post(1, 2, 16)
    asm.fmul_2d(1, 1, 0)
    asm.str_q_post(1, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", c_loop)

    # 2. If cold_start_flag != 0, zero e[0..S-1]
    skip_zero = "_inner_no_zero"
    asm.cbz(25, skip_zero)
    emit_ws_addr(asm, 2, WS_E)
    asm.movi_2d_zero(0)
    asm.lsr_imm(4, 21, 1)
    z_loop = "_inner_z_loop"
    asm.label(z_loop)
    asm.str_q_post(0, 2, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", z_loop)
    asm.label(skip_zero)

    # 3. Contraction phase (up to x24 iterations)
    contr_done = "_inner_contr_done"
    asm.cbz(24, contr_done)
    contr_loop = "_inner_contr_loop"
    asm.label(contr_loop)
    asm.fmov_d(0, 8)
    asm.movz(0, 1)  # update_e = 1
    asm.bl("_bellman_step")
    asm.fcmp_d(1, 10)  # ordered max|F| < tol ? (b.mi is FALSE on NaN)
    asm.b_cond("mi", contr_done)
    asm.subs_imm(24, 24, 1)
    asm.b_cond("ne", contr_loop)
    asm.label(contr_done)

    # 4. Banded Sherman-Morrison Newton-Kantorovich phase (single-branch bottom-tested loop)
    asm.movz(26, 0)  # x26 = nk_used
    asm.ldr(27, 20, IN_MAX_NK)  # x27 = max_nk
    nk_loop = "_inner_nk_loop"
    nk_done = "_inner_nk_done"
    asm.cbz(27, nk_done)
    asm.label(nk_loop)
    asm.fmov_d(0, 8)
    asm.movz(0, 0)  # update_e = 0 (compute F, q0)
    asm.bl("_bellman_step")
    asm.fcmp_d(1, 10)  # ordered max|F| < tol ? (b.mi is FALSE on NaN)
    asm.b_cond("mi", nk_done)

    emit_ws_addr(asm, 0, WS_F)
    emit_ws_addr(asm, 1, WS_Z)
    asm.bl("_solve_j_sm")

    # e[i..i+1] -= z[i..i+1]
    emit_ws_addr(asm, 2, WS_E)
    emit_ws_addr(asm, 3, WS_Z)
    asm.lsr_imm(4, 21, 1)
    e_upd = "_inner_e_upd"
    asm.label(e_upd)
    asm.ldr_q(0, 2, 0)
    asm.ldr_q_post(1, 3, 16)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_post(0, 2, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", e_upd)
    # Enforce e[0] = 0.0
    emit_ws_addr(asm, 2, WS_E)
    asm.movi_2d_zero(0)
    asm.str_d(0, 2, 0)

    asm.add_imm(26, 26, 1)
    asm.cmp(26, 27)
    asm.b_cond("lo", nk_loop)
    asm.label(nk_done)

    # 5. Final exact Bellman evaluation for consistent W[], q0[], q1[], pw0
    asm.fmov_d(0, 8)
    asm.movz(0, 0)
    asm.bl("_bellman_step")
    # Enforce Bellman convergence (ordered max|F| < tol; rejects NaN & exhausted max_nk)
    asm.fcmp_d(1, 10)
    inner_conv_ok = "_inner_conv_ok"
    asm.b_cond("mi", inner_conv_ok)
    emit_exit(asm, 9)
    asm.label(inner_conv_ok)
    asm.fmov_d(11, 0)  # d11 = pw0

    # Compute LL = sum(n0 * (v0 - W) + n1 * (v1 - W)) in 128-bit NEON 2D
    asm.ldr_d(4, 20, IN_BETA)
    asm.dup_2d_elem0(4, 4)  # v4 = beta
    asm.fneg_d(5, 8)
    asm.dup_2d_elem0(5, 5)  # v5 = v1 = -RC
    asm.movi_2d_zero(6)  # v6 = LL accumulator

    asm.ldr(2, 19, PTR_IN_N0)
    asm.ldr(3, 19, PTR_IN_N1)
    emit_ws_addr(asm, 4, WS_C)
    emit_ws_addr(asm, 5, WS_E)
    emit_ws_addr(asm, 6, WS_W)
    asm.lsr_imm(7, 21, 1)

    ll_loop = "_inner_ll_loop"
    asm.label(ll_loop)
    asm.ldr_q_post(0, 4, 16)  # c
    asm.ldr_q_post(1, 5, 16)  # e
    asm.ldr_q_post(2, 6, 16)  # W
    asm.fmul_2d(1, 4, 1)  # beta * e
    asm.fsub_2d(0, 1, 0)  # v0 = beta * e - c
    asm.fsub_2d(0, 0, 2)  # v0 - W
    asm.fsub_2d(1, 5, 2)  # v1 - W
    asm.ldr_q_post(2, 2, 16)  # n0
    asm.ldr_q_post(3, 3, 16)  # n1
    asm.fmla_2d(6, 2, 0)
    asm.fmla_2d(6, 3, 1)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", ll_loop)

    asm.faddp_d(0, 6)  # d0 = LL
    # d1 = EV[0] = pw0 / (1.0 - beta)
    asm.ldr_d_lit(3, "k_one")
    asm.ldr_d(4, 20, IN_BETA)
    asm.fsub_d(3, 3, 4)
    asm.fdiv_d(1, 11, 3)  # d1 = EV[0]
    emit_check_f64_finite(asm, 0, 7, 8)
    emit_check_f64_finite(asm, 1, 7, 8)
    asm.fmov_d(2, 11)  # d2 = pw0
    asm.mov(0, 26)  # x0 = nk_used

    asm.ldp_q(8, 9, SP, 0)
    asm.ldp_q(10, 11, SP, 32)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_f64_17_subroutine(asm: Arm64Asm) -> None:
    """Print D0 in 17-significant-digit scientific format `[-]d.dddddddddddddddd e±dd` (zero libc).

    Guards NaN and +/-Inf so non-finite values print cleanly without looping.
    Preserves x19..x28, v8..v15. Clobbers x0..x16, d0..d3.
    """
    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Guard NaN and +/-Inf (IEEE-754 exponent bits [62:52] == 0x7FF)
    asm.fmov_x_d(6, 0)
    asm.ubfx(7, 6, 52, 11)
    asm.cmp_imm(7, 2047)
    finite_lbl = "_pf17_finite"
    asm.b_cond("ne", finite_lbl)
    asm.ubfx(8, 6, 0, 52)
    inf_lbl = "_pf17_inf"
    asm.cbz(8, inf_lbl)
    asm.movz(0, 1)
    asm.adr(1, "_pf17_nan_str")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(inf_lbl)
    pos_inf_lbl = "_pf17_pos_inf"
    asm.tbz(6, 63, pos_inf_lbl)
    asm.movz(0, 1)
    asm.adr(1, "_pf17_ninf_str")
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label(pos_inf_lbl)
    asm.movz(0, 1)
    asm.adr(1, "_pf17_pinf_str")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.add_rodata("_pf17_nan_str", b"nan", align=4)
    asm.add_rodata("_pf17_ninf_str", b"-inf", align=4)
    asm.add_rodata("_pf17_pinf_str", b"inf", align=4)

    asm.label(finite_lbl)

    # Handle sign
    asm.movz(9, 0)  # x9 = is_neg
    asm.fcmp_d_zero(0)
    pos_lbl = "_pf17_pos"
    asm.b_cond("ge", pos_lbl)
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(pos_lbl)

    # Check exact zero
    asm.fcmp_d_zero(0)
    nz_lbl = "_pf17_nz"
    asm.b_cond("ne", nz_lbl)
    # Emit "0.0000000000000000e+00" (with optional '-')
    asm.add_imm(14, SP, 0)
    z_no_neg = "_pf17_z_noneg"
    asm.cbz(9, z_no_neg)
    asm.movz(7, 45)
    asm.strb_post(7, 14, 1)
    asm.label(z_no_neg)
    # Write optional '-' first if needed, then literal (move SP via ADD #0, never SUB XZR)
    asm.add_imm(15, SP, 0)
    asm.sub(2, 14, 15)
    z_no_dash = "_pf17_z_nodash"
    asm.cbz(2, z_no_dash)
    asm.movz(0, 1)
    asm.add_imm(1, SP, 0)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.label(z_no_dash)
    asm.movz(0, 1)
    asm.adr(1, "_pf17_zero_str")
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.add_rodata("_pf17_zero_str", b"0.0000000000000000e+00", align=4)

    asm.label(nz_lbl)
    asm.movz(10, 0)  # x10 = signed base-10 exponent

    # Scale down if >= 10
    lp_hi16 = "_pf17_hi16"
    done_hi16 = "_pf17_dhi16"
    asm.label(lp_hi16)
    asm.ldr_d_lit(1, "p_1e16")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", done_hi16)
    asm.ldr_d_lit(2, "p_1em16")
    asm.fmul_d(0, 0, 2)
    asm.add_imm(10, 10, 16)
    asm.b(lp_hi16)
    asm.label(done_hi16)

    for thresh, mul_c, delta, tag in (
        ("p_1e8", "p_1em8", 8, "hi8"),
        ("p_1e4", "p_1em4", 4, "hi4"),
        ("p_1e2", "p_1em2", 2, "hi2"),
    ):
        skip = f"_pf17_s_{tag}"
        asm.ldr_d_lit(1, thresh)
        asm.fcmp_d(0, 1)
        asm.b_cond("mi", skip)
        asm.ldr_d_lit(2, mul_c)
        asm.fmul_d(0, 0, 2)
        asm.add_imm(10, 10, delta)
        asm.label(skip)

    skip_hi1 = "_pf17_s_hi1"
    asm.ldr_d_lit(1, "p_10")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", skip_hi1)
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 1)
    asm.label(skip_hi1)

    # Scale up if < 1
    lp_lo16 = "_pf17_lo16"
    done_lo16 = "_pf17_dlo16"
    asm.label(lp_lo16)
    asm.ldr_d_lit(1, "p_1em15")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", done_lo16)
    asm.ldr_d_lit(2, "p_1e16")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 16)
    asm.b(lp_lo16)
    asm.label(done_lo16)

    for thresh, mul_c, delta, tag in (
        ("p_1em7", "p_1e8", 8, "lo8"),
        ("p_1em3", "p_1e4", 4, "lo4"),
        ("p_1em1", "p_1e2", 2, "lo2"),
        ("k_one", "p_10", 1, "lo1"),
    ):
        skip = f"_pf17_s_{tag}"
        asm.ldr_d_lit(1, thresh)
        asm.fcmp_d(0, 1)
        asm.b_cond("ge", skip)
        asm.ldr_d_lit(2, mul_c)
        asm.fmul_d(0, 0, 2)
        asm.sub_imm(10, 10, delta)
        asm.label(skip)

    # Convert scaled mantissa d0 * 1e16 -> x11 (17 digits: 10^16 .. 10^17-1)
    asm.ldr_d_lit(1, "p_1e16")
    asm.fmul_d(0, 0, 1)
    asm.fcvtns_x_d(11, 0)
    asm.mov_imm64(12, 100_000_000_000_000_000)
    no_carry = "_pf17_nocarry"
    asm.cmp(11, 12)
    asm.b_cond("lt", no_carry)
    asm.movz(13, 10)
    asm.udiv(11, 11, 13)
    asm.add_imm(10, 10, 1)
    asm.label(no_carry)

    # Write string into SP..SP+48; first lay out optional '-' and mantissa backward from SP+20
    asm.movz(15, 10)
    asm.add_imm(14, SP, 24)  # end of mantissa
    # 16 fractional digits
    asm.movz(8, 16)
    floop = "_pf17_floop"
    asm.label(floop)
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", floop)

    # '.'
    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # 1 integer digit
    asm.add_imm(7, 11, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    # Optional '-'
    no_m = "_pf17_nom"
    asm.cbz(9, no_m)
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(no_m)

    # Append 'e', sign, and 2-3 exponent digits starting at SP+24
    asm.add_imm(13, SP, 24)
    asm.movz(7, 101)  # 'e'
    asm.strb_post(7, 13, 1)
    asm.cmp_imm(10, 0)
    exp_pos = "_pf17_epos"
    asm.b_cond("ge", exp_pos)
    asm.movz(7, 45)  # '-'
    asm.neg(10, 10)
    asm.b("_pf17_esign_done")
    asm.label(exp_pos)
    asm.movz(7, 43)  # '+'
    asm.label("_pf17_esign_done")
    asm.strb_post(7, 13, 1)

    # Check if exp >= 100
    exp_lt100 = "_pf17_elt100"
    asm.cmp_imm(10, 100)
    asm.b_cond("lt", exp_lt100)
    asm.movz(12, 100)
    asm.udiv(6, 10, 12)
    asm.msub(10, 6, 12, 10)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 13, 1)
    asm.label(exp_lt100)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 13, 1)
    asm.strb_post(7, 13, 1)

    # SYS_write(1, x14, x13 - x14)
    asm.sub(2, 13, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def build_rust_arm64(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    emit_rodata_constants(asm)

    # ============================================================
    # ENTRY POINT: main(argc=x0, argv=x1)
    # ============================================================
    asm.label("_start")
    asm.stp_pre(FP, LR, SP, -16)

    # Require argc >= 3: rust_arm64 <input.bin> <output.bin>
    asm.cmp_imm(0, 3)
    args_ok = "_args_ok"
    asm.b_cond("ge", args_ok)
    emit_write_literal(asm, "str_usage", b"usage: rust_arm64 <input.bin> <output.bin>\n")
    emit_exit(asm, 1)
    asm.label(args_ok)

    asm.ldr(24, 1, 8)  # x24 = argv[1] (input path)
    asm.ldr(23, 1, 16)  # x23 = argv[2] (output path)

    # Open & mmap input binary (min size 128 bytes)
    asm.mov(0, 24)
    asm.movz(1, 128)
    asm.bl("_open_mmap_ro")
    asm.mov(20, 0)  # x20 = in_ptr
    asm.mov(25, 1)  # x25 = file_size

    # Verify magic == MAGIC_IN
    asm.ldr(2, 20, IN_MAGIC)
    asm.mov_imm64(3, MAGIC_IN)
    asm.cmp(2, 3)
    magic_ok = "_magic_ok"
    asm.b_cond("eq", magic_ok)
    emit_exit(asm, 6)
    asm.label(magic_ok)

    # Load S (x21) and K (x22); strictly enforce even S in [4, 96], K <= MAX_K, max_outer >= 1
    asm.ldr(21, 20, IN_S)
    asm.ldr(22, 20, IN_K)

    asm.cmp_imm(21, MIN_S)
    s_min_ok = "_s_min_ok"
    asm.b_cond("hs", s_min_ok)
    emit_exit(asm, 6)
    asm.label(s_min_ok)

    asm.cmp_imm(21, MAX_S)
    s_max_ok = "_s_max_ok"
    asm.b_cond("ls", s_max_ok)
    emit_exit(asm, 6)
    asm.label(s_max_ok)

    s_even_ok = "_s_even_ok"
    asm.tbz(21, 0, s_even_ok)
    emit_exit(asm, 6)
    asm.label(s_even_ok)

    asm.mov_imm64(2, MAX_K)
    asm.cmp(22, 2)
    k_max_ok = "_k_max_ok"
    asm.b_cond("ls", k_max_ok)
    emit_exit(asm, 6)
    asm.label(k_max_ok)

    asm.ldr(2, 20, IN_MAX_OUTER)
    mo_ok = "_mo_ok"
    asm.cbnz(2, mo_ok)
    emit_exit(asm, 6)
    asm.label(mo_ok)

    # Enforce full input file size >= 128 + 8 * (3*S + 2*K) (no overflow: S <= 96, K <= 1e6)
    asm.add(2, 21, 21, shift_lsl=1)  # x2 = 3*S
    asm.add(2, 2, 22, shift_lsl=1)  # x2 = 3*S + 2*K
    asm.lsl_imm(2, 2, 3)  # x2 = 8 * (3*S + 2*K) = payload_bytes
    asm.add_imm(3, 2, IN_DATA_OFF)  # x3 = 128 + payload_bytes
    asm.cmp(25, 3)
    fsize_ok = "_fsize_ok"
    asm.b_cond("hs", fsize_ok)
    emit_exit(asm, 7)
    asm.label(fsize_ok)

    # Validate header floats: beta in [0, 1), tol > 0, p0/p1/p2 >= 0, all finite
    asm.ldr_d(0, 20, IN_BETA)
    emit_check_f64_finite(asm, 0, 4, 6)
    asm.fcmp_d_zero(0)
    beta_lo_ok = "_beta_lo_ok"
    asm.b_cond("ge", beta_lo_ok)
    emit_exit(asm, 6)
    asm.label(beta_lo_ok)
    asm.ldr_d_lit(1, "k_one")
    asm.fcmp_d(0, 1)
    beta_hi_ok = "_beta_hi_ok"
    asm.b_cond("mi", beta_hi_ok)
    emit_exit(asm, 6)
    asm.label(beta_hi_ok)

    asm.ldr_d(0, 20, IN_TOL)
    emit_check_f64_finite(asm, 0, 4, 6)
    asm.fcmp_d_zero(0)
    tol_ok = "_tol_ok"
    asm.b_cond("gt", tol_ok)
    emit_exit(asm, 6)
    asm.label(tol_ok)

    for off in (IN_COST_SCALE, IN_INIT_RC, IN_INIT_TH1):
        asm.ldr_d(0, 20, off)
        emit_check_f64_finite(asm, 0, 4, 6)

    for off, tag in ((IN_P0, "p0"), (IN_P1, "p1"), (IN_P2, "p2")):
        asm.ldr_d(0, 20, off)
        emit_check_f64_finite(asm, 0, 4, 6)
        asm.fcmp_d_zero(0)
        lbl = f"_{tag}_ok"
        asm.b_cond("ge", lbl)
        emit_exit(asm, 6)
        asm.label(lbl)

    # Dynamically size RW workspace + output buffer: OUT_ARRAYS_OFF + 8*(3*S + 2*K)
    asm.add_imm(1, 2, OUT_BASE >> 12, shift12=True)
    asm.add_imm(1, 1, OUT_HEADER_BYTES)
    emit_mmap_anon(asm, 1, 19)

    # Compute dynamic input/output array pointers and store in workspace cache
    asm.lsl_imm(2, 21, 3)  # x2 = S * 8
    asm.str(2, 19, VAL_S_BYTES)
    asm.lsl_imm(3, 22, 3)  # x3 = K * 8

    # Input pointers
    asm.add_imm(4, 20, IN_DATA_OFF)
    asm.str(4, 19, PTR_IN_N0)
    asm.add(4, 4, 2)
    asm.str(4, 19, PTR_IN_N1)
    asm.add(4, 4, 2)
    asm.str(4, 19, PTR_IN_P1RF)
    asm.add(4, 4, 2)
    asm.str(4, 19, PTR_IN_SWEEP_RC)
    asm.add(4, 4, 3)
    asm.str(4, 19, PTR_IN_SWEEP_TH1)

    # Validate p1_rf[0..S-1] in (0, 1] and finite before Stage 2 log()
    asm.ldr(4, 19, PTR_IN_P1RF)
    asm.mov(5, 21)
    asm.ldr_d_lit(1, "k_one")
    p1rf_chk_lp = "_p1rf_chk_lp"
    asm.label(p1rf_chk_lp)
    asm.ldr_d_post(0, 4, 8)
    emit_check_f64_finite(asm, 0, 6, 6)
    asm.fcmp_d_zero(0)
    p1rf_pos = "_p1rf_pos"
    asm.b_cond("gt", p1rf_pos)
    emit_exit(asm, 6)
    asm.label(p1rf_pos)
    asm.fcmp_d(0, 1)
    p1rf_le1 = "_p1rf_le1"
    asm.b_cond("ls", p1rf_le1)
    emit_exit(asm, 6)
    asm.label(p1rf_le1)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", p1rf_chk_lp)

    # Output pointers (inside x19 starting at OUT_ARRAYS_OFF = 0x60A0)
    emit_ws_addr(asm, 4, OUT_ARRAYS_OFF)
    asm.str(4, 19, PTR_OUT_EV)
    asm.add(4, 4, 2)
    asm.str(4, 19, PTR_OUT_PREP)
    asm.add(4, 4, 2)
    asm.str(4, 19, PTR_OUT_DEV_HM)
    asm.add(4, 4, 2)
    asm.str(4, 19, PTR_OUT_SWEEP_LL)
    asm.add(4, 4, 3)
    asm.str(4, 19, PTR_OUT_SWEEP_EV0)
    asm.add(4, 4, 3)
    emit_ws_addr(asm, 5, OUT_BASE)
    asm.sub(4, 4, 5)  # total output bytes = OUT_HEADER_BYTES + 8*(3*S + 2*K)
    asm.str(4, 19, VAL_OUT_TOTAL_BYTES)

    # Initialize output header magic, S, K, cntfrq_el0
    asm.mov_imm64(2, MAGIC_OUT)
    asm.str(2, 19, OUT_MAGIC)
    asm.str(21, 19, OUT_S)
    asm.str(22, 19, OUT_K)
    asm.mrs_cntfrq(2)
    asm.str(2, 19, OUT_CNTFRQ)

    # Populate x_vec[s] = double(s) for s = 0..S-1
    emit_ws_addr(asm, 2, WS_X)
    asm.movz(3, 0)
    x_init_loop = "_x_init_loop"
    asm.label(x_init_loop)
    asm.scvtf_d_x(0, 3)
    asm.str_d_post(0, 2, 8)
    asm.add_imm(3, 3, 1)
    asm.cmp(3, 21)
    asm.b_cond("lt", x_init_loop)

    # ============================================================
    # STAGE 1: FULL NFXP MLE VIA ANALYTICAL IFT FISHER SCORING
    # ============================================================
    asm.isb()
    asm.mrs_cntvct(28)  # x28 = start ticks (MLE)

    asm.ldr_d(8, 20, IN_INIT_RC)  # d8 = RC
    asm.ldr_d(9, 20, IN_INIT_TH1)  # d9 = th1
    asm.movz(24, 0)  # x24 = outer_iter
    asm.movz(25, 0)  # x25 = mle_nk_total
    asm.ldr(26, 20, IN_MAX_OUTER)  # x26 = max_outer

    mle_loop = "_mle_loop"
    mle_done = "_mle_done"
    asm.label(mle_loop)
    # First outer iteration: cold start with max_contr; subsequent: warm start with 4 contractions
    asm.movz(0, 4)
    asm.movz(1, 0)
    not_first = "_mle_not_first"
    asm.cbnz(24, not_first)
    asm.ldr(0, 20, IN_MAX_CONTR)
    asm.movz(1, 1)
    asm.label(not_first)

    asm.fmov_d(0, 8)
    asm.fmov_d(1, 9)
    asm.bl("_solve_nfxp_inner")
    # Returns: d0 = LL, d1 = EV[0], d2 = pw0, x0 = nk_used
    asm.add(25, 25, 0)
    asm.fmov_d(10, 0)  # d10 = LL
    asm.fmov_d(11, 1)  # d11 = EV[0]

    # --- Analytical IFT derivatives: de/dRC and de/dth1 ---
    # 1) tmp2 = -q1; tmp = P @ tmp2; F = tmp - tmp[0]; de_rc = solve_J(F)
    emit_ws_addr(asm, 2, WS_Q1)
    emit_ws_addr(asm, 3, WS_TMP2)
    asm.lsr_imm(4, 21, 1)
    neg_q1_lp = "_mle_neg_q1"
    asm.label(neg_q1_lp)
    asm.ldr_q_post(0, 2, 16)
    asm.fneg_2d(0, 0)
    asm.str_q_post(0, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", neg_q1_lp)

    emit_ws_addr(asm, 0, WS_TMP2)
    emit_ws_addr(asm, 1, WS_TMP)
    asm.bl("_pmul_neon")

    emit_ws_addr(asm, 2, WS_TMP)
    emit_ws_addr(asm, 3, WS_F)
    asm.ldr_d(0, 2, 0)
    asm.dup_2d_elem0(0, 0)
    asm.lsr_imm(4, 21, 1)
    c_brc_lp = "_mle_center_brc"
    asm.label(c_brc_lp)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(1, 1, 0)
    asm.str_q_post(1, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", c_brc_lp)

    emit_ws_addr(asm, 0, WS_F)
    emit_ws_addr(asm, 1, WS_DERC)
    asm.bl("_solve_j_sm")

    # 2) tmp2 = -cost_scale * x * q0; tmp = P @ tmp2; F = tmp - tmp[0]; de_th = solve_J(F)
    asm.ldr_d(0, 20, IN_COST_SCALE)
    asm.fneg_d(0, 0)
    asm.dup_2d_elem0(0, 0)  # [-cost_scale, -cost_scale]
    emit_ws_addr(asm, 2, WS_X)
    emit_ws_addr(asm, 3, WS_Q0)
    emit_ws_addr(asm, 4, WS_TMP2)
    asm.lsr_imm(5, 21, 1)
    bth_lp = "_mle_bth"
    asm.label(bth_lp)
    asm.ldr_q_post(1, 2, 16)
    asm.ldr_q_post(2, 3, 16)
    asm.fmul_2d(1, 1, 2)
    asm.fmul_2d(1, 1, 0)
    asm.str_q_post(1, 4, 16)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", bth_lp)

    emit_ws_addr(asm, 0, WS_TMP2)
    emit_ws_addr(asm, 1, WS_TMP)
    asm.bl("_pmul_neon")

    emit_ws_addr(asm, 2, WS_TMP)
    emit_ws_addr(asm, 3, WS_F)
    asm.ldr_d(0, 2, 0)
    asm.dup_2d_elem0(0, 0)
    asm.lsr_imm(4, 21, 1)
    c_bth_lp = "_mle_center_bth"
    asm.label(c_bth_lp)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(1, 1, 0)
    asm.str_q_post(1, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", c_bth_lp)

    emit_ws_addr(asm, 0, WS_F)
    emit_ws_addr(asm, 1, WS_DETH)
    asm.bl("_solve_j_sm")

    # --- NEON 2D Score (g1, g2) and Expected Fisher Info (H11, H12, H22) ---
    # v16 = g1, v17 = g2, v18 = H11, v19 = H12, v20 = H22
    asm.movi_2d_zero(16)
    asm.movi_2d_zero(17)
    asm.movi_2d_zero(18)
    asm.movi_2d_zero(19)
    asm.movi_2d_zero(20)
    asm.ldr_d(21, 20, IN_BETA)
    asm.dup_2d_elem0(21, 21)  # v21 = beta
    asm.ldr_d(22, 20, IN_COST_SCALE)
    asm.dup_2d_elem0(22, 22)  # v22 = cost_scale
    asm.ldr_q_lit(23, "v_one")
    asm.fneg_2d(23, 23)  # v23 = -1.0

    asm.ldr(2, 19, PTR_IN_N0)
    asm.ldr(3, 19, PTR_IN_N1)
    emit_ws_addr(asm, 4, WS_Q0)
    emit_ws_addr(asm, 5, WS_Q1)
    emit_ws_addr(asm, 6, WS_DERC)
    emit_ws_addr(asm, 7, WS_DETH)
    emit_ws_addr(asm, 8, WS_X)
    asm.lsr_imm(9, 21, 1)

    score_lp = "_mle_score_lp"
    asm.label(score_lp)
    asm.ldr_q_post(0, 2, 16)  # n0
    asm.ldr_q_post(1, 3, 16)  # n1
    asm.ldr_q_post(2, 4, 16)  # q0
    asm.ldr_q_post(3, 5, 16)  # q1
    asm.ldr_q_post(4, 6, 16)  # de_rc
    asm.ldr_q_post(5, 7, 16)  # de_th
    asm.ldr_q_post(6, 8, 16)  # x

    # d_rc = -1 - beta * de_rc
    asm.orr_v16b(7, 23, 23)
    asm.fmls_2d(7, 21, 4)  # v7 = d_rc
    # d_th = cost_scale * x - beta * de_th
    asm.fmul_2d(6, 22, 6)
    asm.fmls_2d(6, 21, 5)  # v6 = d_th

    # score_w = n1 * q0 - n0 * q1
    asm.fmul_2d(4, 1, 2)
    asm.fmls_2d(4, 0, 3)  # v4 = score_w
    asm.fmla_2d(16, 4, 7)  # g1 += score_w * d_rc
    asm.fmla_2d(17, 4, 6)  # g2 += score_w * d_th

    # info_w = (n0 + n1) * q0 * q1
    asm.fadd_2d(5, 0, 1)
    asm.fmul_2d(5, 5, 2)
    asm.fmul_2d(5, 5, 3)  # v5 = info_w
    asm.fmul_2d(0, 5, 7)  # info_w * d_rc
    asm.fmla_2d(18, 0, 7)  # H11 += info_w * d_rc^2
    asm.fmla_2d(19, 0, 6)  # H12 += info_w * d_rc * d_th
    asm.fmul_2d(1, 5, 6)  # info_w * d_th
    asm.fmla_2d(20, 1, 6)  # H22 += info_w * d_th^2

    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", score_lp)

    # Horizontal sums
    asm.faddp_d(0, 16)  # d0 = g1
    asm.faddp_d(1, 17)  # d1 = g2
    asm.faddp_d(2, 18)  # d2 = H11
    asm.faddp_d(3, 19)  # d3 = H12
    asm.faddp_d(4, 20)  # d4 = H22

    # 2x2 solve: det = H11*H22 - H12*H12 with positive-definiteness & finiteness guard
    asm.fmul_d(5, 2, 4)
    asm.fmsub_d(5, 3, 3, 5)  # d5 = det
    emit_check_f64_finite(asm, 5, 10, 8)
    emit_check_f64_finite(asm, 2, 10, 8)
    emit_check_f64_finite(asm, 4, 10, 8)
    asm.ldr_d_lit(6, "k_det_eps")
    asm.fcmp_d(5, 6)
    mle_det_ok = "_mle_det_ok"
    asm.b_cond("gt", mle_det_ok)
    emit_exit(asm, 8)
    asm.label(mle_det_ok)
    asm.fcmp_d_zero(2)
    mle_h11_ok = "_mle_h11_ok"
    asm.b_cond("gt", mle_h11_ok)
    emit_exit(asm, 8)
    asm.label(mle_h11_ok)
    asm.fcmp_d_zero(4)
    mle_h22_ok = "_mle_h22_ok"
    asm.b_cond("gt", mle_h22_ok)
    emit_exit(asm, 8)
    asm.label(mle_h22_ok)

    # dRC = (H22*g1 - H12*g2) / det
    asm.fmul_d(6, 4, 0)
    asm.fmsub_d(6, 3, 1, 6)
    asm.fdiv_d(6, 6, 5)  # d6 = dRC
    # dth = (H11*g2 - H12*g1) / det
    asm.fmul_d(7, 2, 1)
    asm.fmsub_d(7, 3, 0, 7)
    asm.fdiv_d(7, 7, 5)  # d7 = dth
    emit_check_f64_finite(asm, 6, 10, 8)
    emit_check_f64_finite(asm, 7, 10, 8)

    # Save conditional expected Fisher SEs: d12 = sqrt(H22/det), d13 = sqrt(H11/det)
    asm.fdiv_d(12, 4, 5)
    asm.fsqrt_d(12, 12)
    asm.fdiv_d(13, 2, 5)
    asm.fsqrt_d(13, 13)

    # Convergence check: max(|dRC|, |dth|) < 1e-13 AND max(|g1|, |g2|) < 1e-11
    asm.fabs_d(14, 6)
    asm.fabs_d(15, 7)
    asm.fmax_d(14, 14, 15)  # max_step
    asm.fabs_d(15, 0)
    asm.fabs_d(0, 1)
    asm.fmax_d(15, 15, 0)  # max_grad
    asm.ldr_d_lit(0, "k_tol_step")
    asm.fcmp_d(14, 0)
    not_conv = "_mle_not_conv"
    asm.b_cond("pl", not_conv)  # >= tol_step OR NaN
    asm.ldr_d_lit(0, "k_tol_grad")
    asm.fcmp_d(15, 0)
    asm.b_cond("mi", mle_done)  # ordered < tol_grad (FALSE on NaN)

    asm.label(not_conv)
    asm.add_imm(24, 24, 1)
    asm.cmp(24, 26)
    mle_has_more = "_mle_has_more"
    asm.b_cond("lo", mle_has_more)
    emit_exit(asm, 9)  # MLE non-convergence
    asm.label(mle_has_more)
    asm.fadd_d(8, 8, 6)  # RC += dRC
    asm.fadd_d(9, 9, 7)  # th1 += dth
    asm.b(mle_loop)

    asm.label(mle_done)
    asm.isb()
    asm.mrs_cntvct(0)
    asm.sub(0, 0, 28)  # ticks_mle
    asm.str(0, 19, OUT_TICKS_MLE)
    asm.str(24, 19, OUT_MLE_OUTER)
    asm.str(25, 19, OUT_MLE_NK)
    asm.str_d(8, 19, OUT_MLE_RC)
    asm.str_d(9, 19, OUT_MLE_TH1)
    asm.str_d(12, 19, OUT_MLE_SE_RC)
    asm.str_d(13, 19, OUT_MLE_SE_TH1)
    asm.str_d(10, 19, OUT_MLE_LL)

    # Write EV[x] = EV[0] + e[x] and P_rep[x] = q1[x] to output arrays (NEON 2D)
    asm.dup_2d_elem0(0, 11)  # [EV[0], EV[0]]
    emit_ws_addr(asm, 2, WS_E)
    asm.ldr(3, 19, PTR_OUT_EV)
    emit_ws_addr(asm, 4, WS_Q1)
    asm.ldr(5, 19, PTR_OUT_PREP)
    asm.lsr_imm(6, 21, 1)
    ev_out_lp = "_mle_ev_out"
    asm.label(ev_out_lp)
    asm.ldr_q_post(1, 2, 16)
    asm.fadd_2d(1, 1, 0)
    asm.str_q_post(1, 3, 16)
    asm.ldr_q_post(2, 4, 16)
    asm.str_q_post(2, 5, 16)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", ev_out_lp)

    # Verify exact uncentered Bellman residual max|EV - T(EV)| at MLE
    asm.ldr_d(14, 20, IN_BETA)
    asm.dup_2d_elem0(14, 14)  # v14 = beta
    asm.ldr(3, 19, PTR_OUT_EV)
    asm.ldr_d(15, 3, 0)  # EV[0]
    asm.fmul_d(15, 14, 15)  # beta * EV[0]
    asm.fsub_d(15, 15, 8)  # v1_u = -RC + beta * EV[0]
    asm.dup_2d_elem0(15, 15)

    emit_ws_addr(asm, 24, WS_C)
    asm.ldr(25, 19, PTR_OUT_EV)
    emit_ws_addr(asm, 26, WS_TMP2)
    asm.lsr_imm(13, 21, 1)
    bres_p1 = "_bres_p1"
    asm.label(bres_p1)
    asm.ldr_q_post(10, 24, 16)  # c
    asm.ldr_q_post(11, 25, 16)  # EV
    asm.fmul_2d(11, 14, 11)
    asm.fsub_2d(10, 11, 10)  # v0_u = -c + beta * EV
    asm.fmax_2d(11, 10, 15)  # m_u
    asm.fsub_2d(0, 10, 11)
    asm.bl("_exp_2d")
    asm.orr_v16b(12, 0, 0)
    asm.fsub_2d(0, 15, 11)
    asm.bl("_exp_2d")
    asm.fadd_2d(0, 0, 12)
    asm.bl("_log_2d")
    asm.fadd_2d(0, 0, 11)
    asm.str_q_post(0, 26, 16)  # W_u
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", bres_p1)

    emit_ws_addr(asm, 0, WS_TMP2)
    emit_ws_addr(asm, 1, WS_TMP)
    asm.bl("_pmul_neon")

    asm.ldr(2, 19, PTR_OUT_EV)
    emit_ws_addr(asm, 3, WS_TMP)
    asm.movi_2d_zero(4)
    asm.lsr_imm(5, 21, 1)
    bres_p2 = "_bres_p2"
    asm.label(bres_p2)
    asm.ldr_q_post(0, 2, 16)
    asm.ldr_q_post(1, 3, 16)
    asm.fsub_2d(0, 0, 1)
    asm.fabs_2d(0, 0)
    asm.fmax_2d(4, 4, 0)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", bres_p2)
    asm.fmaxp_d(0, 4)
    asm.str_d(0, 19, OUT_BELLMAN_RES)

    # ============================================================
    # STAGE 2: HOTZ-MILLER (1993) 1-STEP FINITE-DEPENDENCE CCP
    # ============================================================
    asm.isb()
    asm.mrs_cntvct(28)  # x28 = start ticks (HM)

    # 1) dEV_hm = (P @ (-log(p1_rf))) - (P @ (-log(p1_rf)))[0]
    asm.ldr(24, 19, PTR_IN_P1RF)
    emit_ws_addr(asm, 25, WS_TMP2)
    asm.lsr_imm(13, 21, 1)
    hm_log_lp = "_hm_log_lp"
    asm.label(hm_log_lp)
    asm.ldr_q_post(0, 24, 16)
    asm.bl("_log_2d")
    asm.fneg_2d(0, 0)
    asm.str_q_post(0, 25, 16)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", hm_log_lp)

    emit_ws_addr(asm, 0, WS_TMP2)
    emit_ws_addr(asm, 1, WS_TMP)
    asm.bl("_pmul_neon")

    emit_ws_addr(asm, 2, WS_TMP)
    asm.ldr(3, 19, PTR_OUT_DEV_HM)
    asm.ldr_d(0, 2, 0)
    asm.dup_2d_elem0(0, 0)
    asm.lsr_imm(4, 21, 1)
    hm_cent_lp = "_hm_cent_lp"
    asm.label(hm_cent_lp)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(1, 1, 0)
    asm.str_q_post(1, 3, 16)
    asm.subs_imm(4, 4, 1)
    asm.b_cond("ne", hm_cent_lp)

    # 2) 2-parameter Hotz-Miller CCP pseudo-MLE via exact 2x2 Newton-Raphson
    # diff(x) = -RC + cost_scale * th1 * x - beta * dEV_hm(x)
    asm.ldr_d(8, 20, IN_INIT_RC)  # d8 = hm_rc
    asm.ldr_d(9, 20, IN_INIT_TH1)  # d9 = hm_th1
    asm.movz(24, 25)  # max 25 Newton steps

    hm_nr_lp = "_hm_nr_lp"
    hm_nr_done = "_hm_nr_done"
    asm.label(hm_nr_lp)
    # Accumulators: v10 = LL, v11 = g1, v12 = g2, v13 = H11, v14 = H12, v15 = H22
    asm.movi_2d_zero(10)
    asm.movi_2d_zero(11)
    asm.movi_2d_zero(12)
    asm.movi_2d_zero(13)
    asm.movi_2d_zero(14)
    asm.movi_2d_zero(15)

    # Hoist loop-invariant vectors into v21..v23, v26 (all untouched by _exp_2d/_log_2d)
    asm.ldr_d(0, 20, IN_COST_SCALE)
    asm.fmul_d(1, 0, 9)
    asm.dup_2d_elem0(21, 1)  # v21 = cost_scale * th1
    asm.dup_2d_elem0(22, 0)  # v22 = cost_scale
    asm.fneg_d(4, 8)
    asm.dup_2d_elem0(23, 4)  # v23 = -RC
    asm.movi_2d_zero(26)  # v26 = 0.0

    asm.ldr(25, 19, PTR_IN_N0)
    asm.ldr(26, 19, PTR_IN_N1)
    asm.ldr(27, 19, PTR_OUT_DEV_HM)
    emit_ws_addr(asm, 12, WS_X)
    asm.lsr_imm(13, 21, 1)

    hm_s_lp = "_hm_s_lp"
    asm.label(hm_s_lp)
    # diff = -RC + (cost_scale * th1) * x - beta * dEV_hm
    asm.ldr_d(5, 20, IN_BETA)
    asm.dup_2d_elem0(5, 5)  # beta
    asm.ldr_q_post(6, 12, 16)  # x
    asm.ldr_q_post(7, 27, 16)  # dEV_hm
    asm.orr_v16b(25, 23, 23)  # v25 = -RC
    asm.fmla_2d(25, 21, 6)  # -RC + cost_scale * th1 * x
    asm.fmls_2d(25, 5, 7)  # v25 = diff
    asm.fmul_2d(24, 22, 6)  # v24 = z2 = cost_scale * x
    # Note: _exp_2d/_log_2d ONLY touch v0..v6, v16..v20; v21..v31 are COMPLETELY UNTOUCHED!
    asm.fmax_2d(27, 25, 26)  # v27 = md = max(0, diff)

    # e0 = exp(-md)
    asm.fneg_2d(0, 27)
    asm.bl("_exp_2d")
    asm.orr_v16b(28, 0, 0)  # v28 = exp(-md)

    # e1 = exp(diff - md)
    asm.fsub_2d(0, 25, 27)
    asm.bl("_exp_2d")
    asm.orr_v16b(29, 0, 0)  # v29 = exp(diff - md)

    asm.fadd_2d(30, 28, 29)  # v30 = e0 + e1
    asm.orr_v16b(0, 30, 30)
    asm.bl("_log_2d")
    asm.fadd_2d(31, 0, 27)  # v31 = lse

    # q1_h = e1 / (e0 + e1), q0_h = e0 / (e0 + e1)
    asm.fdiv_2d(29, 29, 30)  # v29 = q1_h
    asm.fdiv_2d(28, 28, 30)  # v28 = q0_h

    # Load n0, n1
    asm.ldr_q_post(0, 25, 16)  # n0
    asm.ldr_q_post(1, 26, 16)  # n1

    # LL += n1*(diff - lse) + n0*(-lse)
    asm.fsub_2d(2, 25, 31)
    asm.fneg_2d(3, 31)
    asm.fmla_2d(10, 1, 2)
    asm.fmla_2d(10, 0, 3)

    # sw = n1 - (n0 + n1)*q1_h = n1*q0_h - n0*q1_h
    asm.fmul_2d(2, 1, 28)
    asm.fmls_2d(2, 0, 29)  # v2 = sw
    # g1 += -sw (since d(diff)/dRC = -1), g2 += sw * (cost_scale * x)
    asm.fsub_2d(11, 11, 2)
    asm.fmla_2d(12, 2, 24)

    # iw = (n0 + n1) * q0_h * q1_h
    asm.fadd_2d(3, 0, 1)
    asm.fmul_2d(3, 3, 28)
    asm.fmul_2d(3, 3, 29)  # v3 = iw
    # H11 += iw, H12 += -iw * z2, H22 += iw * z2^2
    asm.fadd_2d(13, 13, 3)
    asm.fmls_2d(14, 3, 24)
    asm.fmul_2d(4, 3, 24)
    asm.fmla_2d(15, 4, 24)

    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", hm_s_lp)

    # 2x2 Newton update with determinant/finiteness & convergence guards
    asm.faddp_d(10, 10)  # d10 = hm_ll
    asm.faddp_d(0, 11)  # g1
    asm.faddp_d(1, 12)  # g2
    asm.faddp_d(2, 13)  # H11
    asm.faddp_d(3, 14)  # H12
    asm.faddp_d(4, 15)  # H22
    emit_check_f64_finite(asm, 10, 11, 8)
    asm.fmul_d(5, 2, 4)
    asm.fmsub_d(5, 3, 3, 5)  # det
    emit_check_f64_finite(asm, 5, 11, 8)
    asm.ldr_d_lit(6, "k_det_eps")
    asm.fcmp_d(5, 6)
    hm_det_ok = "_hm_det_ok"
    asm.b_cond("gt", hm_det_ok)
    emit_exit(asm, 8)
    asm.label(hm_det_ok)
    asm.fmul_d(6, 4, 0)
    asm.fmsub_d(6, 3, 1, 6)
    asm.fdiv_d(6, 6, 5)  # dRC
    asm.fmul_d(7, 2, 1)
    asm.fmsub_d(7, 3, 0, 7)
    asm.fdiv_d(7, 7, 5)  # dth
    emit_check_f64_finite(asm, 6, 11, 8)
    emit_check_f64_finite(asm, 7, 11, 8)

    asm.fadd_d(8, 8, 6)
    asm.fadd_d(9, 9, 7)
    asm.fabs_d(6, 6)
    asm.fabs_d(7, 7)
    asm.fmax_d(6, 6, 7)
    asm.ldr_d_lit(0, "k_tol_step")
    asm.fcmp_d(6, 0)  # ordered max_step < 1e-13 (FALSE on NaN)
    asm.b_cond("mi", hm_nr_done)
    asm.subs_imm(24, 24, 1)
    asm.b_cond("ne", hm_nr_lp)
    emit_exit(asm, 9)  # HM non-convergence

    asm.label(hm_nr_done)
    asm.str_d(8, 19, OUT_HM_RC)
    asm.str_d(9, 19, OUT_HM_TH1)
    asm.str_d(10, 19, OUT_HM_LL)

    # Guard out_prep[0..S-1] > 0 and finite before finite-dependence log() check
    asm.ldr(24, 19, PTR_OUT_PREP)
    asm.mov(25, 21)
    prep_chk_lp = "_prep_chk_lp"
    asm.label(prep_chk_lp)
    asm.ldr_d_post(0, 24, 8)
    emit_check_f64_finite(asm, 0, 6, 8)
    asm.fcmp_d_zero(0)
    prep_pos = "_prep_pos"
    asm.b_cond("gt", prep_pos)
    emit_exit(asm, 8)
    asm.label(prep_pos)
    asm.subs_imm(25, 25, 1)
    asm.b_cond("ne", prep_chk_lp)

    # 3) Exact Hotz-Miller finite-dependence identity check at MLE CCPs:
    #    max|(EV_mle - EV_mle[0]) - (P @ (-log(P_rep_mle)) - ...[0])|
    asm.ldr(24, 19, PTR_OUT_PREP)
    emit_ws_addr(asm, 25, WS_TMP2)
    asm.lsr_imm(13, 21, 1)
    hm_fd_log = "_hm_fd_log"
    asm.label(hm_fd_log)
    asm.ldr_q_post(0, 24, 16)
    asm.bl("_log_2d")
    asm.fneg_2d(0, 0)
    asm.str_q_post(0, 25, 16)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", hm_fd_log)

    emit_ws_addr(asm, 0, WS_TMP2)
    emit_ws_addr(asm, 1, WS_TMP)
    asm.bl("_pmul_neon")

    emit_ws_addr(asm, 2, WS_TMP)
    emit_ws_addr(asm, 3, WS_E)  # e[] still holds EV_mle - EV_mle[0]!
    asm.ldr_d(0, 2, 0)
    asm.dup_2d_elem0(0, 0)
    asm.movi_2d_zero(4)
    asm.lsr_imm(5, 21, 1)
    hm_fd_cmp = "_hm_fd_cmp"
    asm.label(hm_fd_cmp)
    asm.ldr_q_post(1, 2, 16)
    asm.fsub_2d(1, 1, 0)
    asm.ldr_q_post(2, 3, 16)
    asm.fsub_2d(1, 2, 1)
    asm.fabs_2d(1, 1)
    asm.fmax_2d(4, 4, 1)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", hm_fd_cmp)
    asm.fmaxp_d(0, 4)
    asm.str_d(0, 19, OUT_HM_FD_ERR)

    asm.isb()
    asm.mrs_cntvct(0)
    asm.sub(0, 0, 28)
    asm.str(0, 19, OUT_TICKS_HM)

    # ============================================================
    # STAGE 3: 500-POINT COLD-START JOINT LIKELIHOOD GRID SWEEP
    # ============================================================
    asm.isb()
    asm.mrs_cntvct(28)  # x28 = start ticks (Sweep)

    asm.movz(24, 0)  # x24 = k index
    asm.movz(25, 0)  # x25 = sweep_nk_total
    sweep_lp = "_sweep_lp"
    sweep_done = "_sweep_done"
    asm.cbz(22, sweep_done)
    asm.label(sweep_lp)

    asm.ldr(2, 19, PTR_IN_SWEEP_RC)
    asm.ldr(3, 19, PTR_IN_SWEEP_TH1)
    asm.ldr_d_reg_lsl3(0, 2, 24)  # d0 = RC_k
    asm.ldr_d_reg_lsl3(1, 3, 24)  # d1 = th1_k
    asm.movz(0, 12)  # 12 initial contractions
    asm.movz(1, 1)  # cold start (zero e[])
    asm.bl("_solve_nfxp_inner")
    asm.add(25, 25, 0)

    asm.ldr(2, 19, PTR_OUT_SWEEP_LL)
    asm.ldr(3, 19, PTR_OUT_SWEEP_EV0)
    asm.str_d_reg_lsl3(0, 2, 24)  # sweep_ll[k]
    asm.str_d_reg_lsl3(1, 3, 24)  # sweep_ev0[k]

    asm.add_imm(24, 24, 1)
    asm.cmp(24, 22)
    asm.b_cond("lo", sweep_lp)
    asm.label(sweep_done)

    asm.isb()
    asm.mrs_cntvct(0)
    asm.sub(0, 0, 28)
    asm.str(0, 19, OUT_TICKS_SWEEP)
    asm.str(25, 19, OUT_SWEEP_NK)

    # ============================================================
    # WRITE OUTPUT BINARY & PRINT 17-DIGIT FP64 SUMMARY TO STDOUT
    # ============================================================
    asm.mov(0, 23)  # out_path
    emit_ws_addr(asm, 1, OUT_BASE)  # out_buf = ws_base + OUT_BASE
    asm.ldr(2, 19, VAL_OUT_TOTAL_BYTES)
    asm.bl("_write_file")

    # Stdout summary with 17-digit FP64 precision + monotonic timings
    emit_write_literal(asm, "s_hdr", b"rust_arm64_neon:\n")
    for lbl_k, txt, off in (
        ("s_rc", b"  mle_rc=", OUT_MLE_RC),
        ("s_th", b"\n  mle_th1=", OUT_MLE_TH1),
        ("s_serc", b"\n  mle_se_rc=", OUT_MLE_SE_RC),
        ("s_seth", b"\n  mle_se_th1=", OUT_MLE_SE_TH1),
        ("s_ll", b"\n  mle_ll=", OUT_MLE_LL),
        ("s_hmrc", b"\n  hm_rc=", OUT_HM_RC),
        ("s_hmth", b"\n  hm_th1=", OUT_HM_TH1),
        ("s_hmll", b"\n  hm_ll=", OUT_HM_LL),
        ("s_bres", b"\n  bellman_max_res=", OUT_BELLMAN_RES),
        ("s_hmfd", b"\n  hm_fd_max_err=", OUT_HM_FD_ERR),
    ):
        emit_write_literal(asm, lbl_k, txt)
        asm.ldr_d(0, 19, off)
        asm.bl("_print_f64_17")

    # Compute ms = ticks * 1000.0 / cntfrq_hz
    asm.ldr(2, 19, OUT_CNTFRQ)
    asm.ucvtf_d_x(8, 2)  # d8 = cntfrq_hz
    asm.ldr_d_lit(9, "k_1000")
    for lbl_k, txt, off in (
        ("s_tmle", b"\n  compute_ms_mle=", OUT_TICKS_MLE),
        ("s_thm", b"\n  compute_ms_hm=", OUT_TICKS_HM),
        ("s_tswp", b"\n  compute_ms_sweep=", OUT_TICKS_SWEEP),
    ):
        emit_write_literal(asm, lbl_k, txt)
        asm.ldr(2, 19, off)
        asm.ucvtf_d_x(0, 2)
        asm.fmul_d(0, 0, 9)
        asm.fdiv_d(0, 0, 8)
        asm.bl("_print_f64_17")

    emit_write_literal(asm, "s_snk", b"\n  sweep_nk_total=")
    asm.ldr(0, 19, OUT_SWEEP_NK)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_frq", b"\n  cntfrq_hz=")
    asm.ldr(0, 19, OUT_CNTFRQ)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_nl", b"\n")

    emit_exit(asm, 0)

    # ============================================================
    # SUBROUTINES
    # ============================================================
    emit_exp_2d_subroutine(asm)
    emit_log_2d_subroutine(asm)
    emit_pmul_neon_subroutine(asm)
    emit_bellman_step_subroutine(asm)
    emit_solve_j_sm_subroutine(asm)
    emit_solve_nfxp_inner_subroutine(asm)
    emit_print_f64_17_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="rust_arm64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build raw ARM64 NEON Rust (1987) Mach-O executable.")
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "dist" / "rust_arm64",
        help="Destination path for emitted Mach-O binary.",
    )
    args = parser.parse_args()
    meta = build_rust_arm64(args.out)
    print(json.dumps(meta, indent=2))
