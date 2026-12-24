"""Parity Class A verification, transcendental domain tests, and malformed/singular input guards."""

from __future__ import annotations

import math
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.rust_oracle import load_input_bin, load_output_bin, run_oracle

BIN_IN = ROOT / "data" / "rust_zurcher.bin"
ARM_BIN = ROOT / "dist" / "rust_arm64"
C_BIN = ROOT / "baselines" / "c" / "rust_c"
C_SIMD_BIN = ROOT / "baselines" / "c" / "rust_c_simd"
MAGIC_IN = 0x5255535453494C31


def _run_bin(exe: pathlib.Path, in_path: pathlib.Path = BIN_IN, timeout: float = 10.0) -> tuple[dict, str]:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_p = pathlib.Path(tf.name)
    try:
        proc = subprocess.run(
            [str(exe), str(in_path), str(out_p)],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return load_output_bin(out_p), proc.stdout
    finally:
        out_p.unlink(missing_ok=True)


def _run_expect_fail(exe: pathlib.Path, raw_bytes: bytes, timeout: float = 5.0) -> int:
    with (
        tempfile.NamedTemporaryFile(suffix=".in.bin", delete=False) as fin,
        tempfile.NamedTemporaryFile(suffix=".out.bin", delete=False) as fout,
    ):
        in_p = pathlib.Path(fin.name)
        out_p = pathlib.Path(fout.name)
    try:
        in_p.write_bytes(raw_bytes)
        proc = subprocess.run(
            [str(exe), str(in_p), str(out_p)],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode
    finally:
        in_p.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)


def _pack_custom_input(
    *,
    magic: int = MAGIC_IN,
    S: int = 4,
    K: int = 2,
    n_obs: int = 100,
    beta: float = 0.99,
    cost_scale: float = 0.001,
    p0: float = 0.4,
    p1: float = 0.5,
    p2: float = 0.1,
    init_rc: float = 5.0,
    init_th1: float = 2.0,
    tol: float = 1e-13,
    max_contr: int = 20,
    max_nk: int = 25,
    max_outer: int = 20,
    n0: list[float] | None = None,
    n1: list[float] | None = None,
    p1_rf: list[float] | None = None,
    sweep_rc: list[float] | None = None,
    sweep_th1: list[float] | None = None,
) -> bytes:
    header = struct.pack(
        "<QQQQddddddddQQQQ",
        magic,
        S,
        K,
        n_obs,
        beta,
        cost_scale,
        p0,
        p1,
        p2,
        init_rc,
        init_th1,
        tol,
        max_contr,
        max_nk,
        max_outer,
        0,
    )
    arr_n0 = n0 if n0 is not None else [20.0] * S
    arr_n1 = n1 if n1 is not None else [float(i + 1) for i in range(S)]
    arr_p1rf = p1_rf if p1_rf is not None else [0.05 + 0.02 * i for i in range(S)]
    arr_src = sweep_rc if sweep_rc is not None else [5.0] * K
    arr_sth = sweep_th1 if sweep_th1 is not None else [2.0] * K
    return (
        header
        + struct.pack(f"<{len(arr_n0)}d", *arr_n0)
        + struct.pack(f"<{len(arr_n1)}d", *arr_n1)
        + struct.pack(f"<{len(arr_p1rf)}d", *arr_p1rf)
        + struct.pack(f"<{len(arr_src)}d", *arr_src)
        + struct.pack(f"<{len(arr_sth)}d", *arr_sth)
    )


def _assert_full_parity(got: dict, ref: dict, label: str) -> None:
    """Assert Class A numerical parity on ALL scalar & vector outputs (using `and`, never `or`)."""
    assert abs(got["mle_rc"] - ref["mle_rc"]) < 1e-11, f"{label} mle_rc drift"
    assert abs(got["mle_th1"] - ref["mle_th1"]) < 1e-11, f"{label} mle_th1 drift"
    assert abs(got["mle_se_rc"] - ref["mle_se_rc"]) < 1e-11, f"{label} mle_se_rc drift"
    assert abs(got["mle_se_th1"] - ref["mle_se_th1"]) < 1e-11, f"{label} mle_se_th1 drift"
    assert abs(got["mle_ll"] - ref["mle_ll"]) < 1e-11, f"{label} mle_ll drift"
    assert abs(got["hm_rc"] - ref["hm_rc"]) < 1e-11, f"{label} hm_rc drift"
    assert abs(got["hm_th1"] - ref["hm_th1"]) < 1e-11, f"{label} hm_th1 drift"
    assert abs(got["hm_ll"] - ref["hm_ll"]) < 1e-11, f"{label} hm_ll drift"

    ev_abs = float(np.max(np.abs(got["EV"] - ref["EV"])))
    ev_rel = float(np.max(np.abs(got["EV"] - ref["EV"]) / np.abs(ref["EV"])))
    prep_abs = float(np.max(np.abs(got["P_rep"] - ref["P_rep"])))
    dev_hm_abs = float(np.max(np.abs(got["dEV_hm"] - ref["dEV_hm"])))
    sweep_ll_abs = float(np.max(np.abs(got["sweep_ll"] - ref["sweep_ll"])))
    sweep_ev0_rel = float(np.max(np.abs(got["sweep_ev0"] - ref["sweep_ev0"]) / np.abs(ref["sweep_ev0"])))

    assert ev_abs < 1e-11 and ev_rel < 1e-13, f"{label} EV drift: abs={ev_abs}, rel={ev_rel}"
    assert prep_abs < 1e-13 and dev_hm_abs < 1e-13, f"{label} P_rep/dEV_hm drift"
    assert sweep_ll_abs < 1e-11 and sweep_ev0_rel < 1e-13, f"{label} sweep drift"
    # Allow tiny rounding-floor solve-count delta (<= 10 across 500 grid points at tol=1e-14)
    assert abs(got["sweep_nk_total"] - ref["sweep_nk_total"]) <= 10, (
        f"{label} sweep_nk_total {got['sweep_nk_total']} vs {ref['sweep_nk_total']}"
    )


def test_parity_class_a_across_all_four_implementations() -> None:
    inp = load_input_bin(BIN_IN)
    ref = run_oracle(inp)
    arm, arm_stdout = _run_bin(ARM_BIN)
    c_out, _ = _run_bin(C_BIN)
    c_simd, _ = _run_bin(C_SIMD_BIN)

    assert "mle_rc=" in arm_stdout and "mle_ll=" in arm_stdout and "compute_ms_sweep=" in arm_stdout

    # Value-based Class A parity across ARM64 NEON, NEON-C, Scalar-libm C, and SciPy Dense
    _assert_full_parity(arm, ref, "ARM64 vs SciPy")
    _assert_full_parity(arm, c_out, "ARM64 vs Scalar-C")
    _assert_full_parity(arm, c_simd, "ARM64 vs NEON-C")
    _assert_full_parity(c_simd, ref, "NEON-C vs SciPy")

    # Fixed-point Bellman residual and Hotz-Miller finite-dependence identity at MLE
    for name, res in (("ARM64", arm), ("Scalar-C", c_out), ("NEON-C", c_simd)):
        assert res["bellman_max_res"] < 1e-11 and res["hm_fd_max_err"] < 1e-13, f"{name} residual fail"
        assert res["ticks_mle"] > 0 and res["ticks_hm"] > 0 and res["ticks_sweep"] > 0 and res["cntfrq_hz"] > 0


@pytest.mark.parametrize("exe", [ARM_BIN, C_BIN, C_SIMD_BIN], ids=["arm64", "c_scalar", "c_simd"])
def test_malformed_truncated_oversized_and_singular_inputs(exe: pathlib.Path) -> None:
    # 1. Bad magic
    assert _run_expect_fail(exe, _pack_custom_input(magic=0xDEADBEEF)) != 0
    # 2. Odd S (must be even in [4, 96])
    assert _run_expect_fail(exe, _pack_custom_input(S=5)) != 0
    # 3. S < 4 and S > 96
    assert _run_expect_fail(exe, _pack_custom_input(S=2)) != 0
    assert _run_expect_fail(exe, _pack_custom_input(S=98)) != 0
    # 4. Oversized K (> 1_000_000) with minimal bytes (rejected before OOM)
    oversized_hdr = struct.pack(
        "<QQQQddddddddQQQQ",
        MAGIC_IN,
        90,
        2_000_000,
        8156,
        0.9999,
        0.001,
        0.35,
        0.64,
        0.01,
        10.0,
        2.5,
        1e-14,
        20,
        25,
        20,
        0,
    )
    assert _run_expect_fail(exe, oversized_hdr) != 0
    # 5. Truncated payload (valid header claiming S=90, K=500, but only 256 bytes total)
    raw_valid = BIN_IN.read_bytes()
    assert _run_expect_fail(exe, raw_valid[:256]) != 0
    assert _run_expect_fail(exe, raw_valid[:-8]) != 0
    # 6. Invalid beta (>= 1.0, < 0.0, NaN) and invalid tol (<= 0.0, NaN)
    assert _run_expect_fail(exe, _pack_custom_input(beta=1.0)) != 0
    assert _run_expect_fail(exe, _pack_custom_input(beta=-0.1)) != 0
    assert _run_expect_fail(exe, _pack_custom_input(beta=float("nan"))) != 0
    assert _run_expect_fail(exe, _pack_custom_input(tol=0.0)) != 0
    assert _run_expect_fail(exe, _pack_custom_input(tol=float("nan"))) != 0
    # 7. Non-positive or NaN p1_rf (guards log_2d domain)
    assert _run_expect_fail(exe, _pack_custom_input(S=4, p1_rf=[0.0, 0.1, 0.2, 0.3])) != 0
    assert _run_expect_fail(exe, _pack_custom_input(S=4, p1_rf=[float("nan"), 0.1, 0.2, 0.3])) != 0
    # 8. Singular Fisher information matrix: all-zero counts (det == 0)
    assert _run_expect_fail(exe, _pack_custom_input(S=4, n0=[0.0] * 4, n1=[0.0] * 4)) != 0
    # 9. Rank-1 singular Fisher matrix: all observations concentrated in a single state s=0
    assert _run_expect_fail(exe, _pack_custom_input(S=4, n0=[100.0, 0.0, 0.0, 0.0], n1=[5.0, 0.0, 0.0, 0.0])) != 0
    # 10. NaN in observation counts (must NOT pass as converged or hang printer!)
    assert _run_expect_fail(exe, _pack_custom_input(S=4, n0=[float("nan"), 10.0, 10.0, 10.0])) != 0
    # 11. NaN in sweep parameter (must NOT pass b.mi convergence check!)
    assert _run_expect_fail(exe, _pack_custom_input(S=4, K=2, sweep_rc=[5.0, float("nan")])) != 0
    # 12. Non-convergence: max_outer=1 starting far from MLE
    assert _run_expect_fail(exe, _pack_custom_input(S=4, max_outer=1, init_rc=0.1, init_th1=0.1)) != 0
    # 13. Non-convergence: max_contr=0, max_nk=0 (inner Bellman cannot converge)
    assert _run_expect_fail(exe, _pack_custom_input(S=4, max_contr=0, max_nk=0)) != 0


@pytest.mark.parametrize("exe", [ARM_BIN, C_BIN, C_SIMD_BIN], ids=["arm64", "c_scalar", "c_simd"])
def test_dynamic_large_k_beyond_old_591_boundary_and_zero_k_print(exe: pathlib.Path) -> None:
    """Verify K > 591 works without corrupting workspace (fixes K=592 overlap bug) and K=0 prints 0.0 cleanly."""
    # Large K = 700 (previously overwrote pointer cache at 0x2E00 for S=90, K>591!)
    inp = load_input_bin(BIN_IN)
    S = inp["S"]
    K = 700
    sweep_rc = [9.5 + 0.001 * k for k in range(K)]
    sweep_th1 = [2.5 + 0.0005 * k for k in range(K)]
    raw_large_k = _pack_custom_input(
        S=S,
        K=K,
        n_obs=inp["n_obs"],
        beta=inp["beta"],
        cost_scale=inp["cost_scale"],
        p0=inp["p0"],
        p1=inp["p1"],
        p2=inp["p2"],
        init_rc=inp["init_rc"],
        init_th1=inp["init_th1"],
        tol=inp["tol"],
        max_contr=inp["max_contr"],
        max_nk=inp["max_nk"],
        max_outer=inp["max_outer"],
        n0=inp["n0"].tolist(),
        n1=inp["n1"].tolist(),
        p1_rf=inp["p1_rf"].tolist(),
        sweep_rc=sweep_rc,
        sweep_th1=sweep_th1,
    )
    with tempfile.NamedTemporaryFile(suffix=".in.bin", delete=False) as tf:
        in_p = pathlib.Path(tf.name)
    try:
        in_p.write_bytes(raw_large_k)
        out, _ = _run_bin(exe, in_p, timeout=10.0)
        assert out["K"] == 700 and len(out["sweep_ll"]) == 700
        assert np.all(np.isfinite(out["sweep_ll"])) and np.all(np.isfinite(out["sweep_ev0"]))
        assert abs(out["mle_rc"] - 9.989225187833) < 1e-9
    finally:
        in_p.unlink(missing_ok=True)

    # K = 0 exercises the exact-zero float printing path (`compute_ms_sweep=0` when 0 ticks, plus `sweep_nk_total=0`)
    raw_zero_k = _pack_custom_input(
        S=S,
        K=0,
        n_obs=inp["n_obs"],
        beta=inp["beta"],
        cost_scale=inp["cost_scale"],
        p0=inp["p0"],
        p1=inp["p1"],
        p2=inp["p2"],
        init_rc=inp["init_rc"],
        init_th1=inp["init_th1"],
        tol=inp["tol"],
        max_contr=inp["max_contr"],
        max_nk=inp["max_nk"],
        max_outer=inp["max_outer"],
        n0=inp["n0"].tolist(),
        n1=inp["n1"].tolist(),
        p1_rf=inp["p1_rf"].tolist(),
        sweep_rc=[],
        sweep_th1=[],
    )
    with tempfile.NamedTemporaryFile(suffix=".in.bin", delete=False) as tf:
        in_p = pathlib.Path(tf.name)
    try:
        in_p.write_bytes(raw_zero_k)
        out0, stdout0 = _run_bin(exe, in_p, timeout=5.0)
        assert out0["K"] == 0 and out0["sweep_nk_total"] == 0
        assert "sweep_nk_total=0" in stdout0
    finally:
        in_p.unlink(missing_ok=True)


def test_inline_exp_and_log_polynomial_accuracy_domains() -> None:
    """Verify exact documented accuracy domains of inline NEON exp_2d and log_2d polynomials."""
    inv_ln2 = 1.44269504088896340736
    ln2_hi = 0.693147180369123816490
    ln2_lo = 1.90821492927058770002e-10
    exp_c = [
        1.0 / 479001600.0,
        1.0 / 39916800.0,
        1.0 / 3628800.0,
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ]

    # exp_2d valid domain: (-708.0, 708.0], flushes <= -708.0 to 0.0
    xs = np.concatenate([np.linspace(-707.99, 708.0, 5000), np.linspace(-30.0, 0.0, 5000)])
    max_exp_rel = 0.0
    for x in xs:
        xf = float(x)
        kf = round(xf * inv_ln2)
        r = (xf - kf * ln2_hi) - kf * ln2_lo
        p = exp_c[0]
        for c in exp_c[1:]:
            p = c + r * p
        scale = struct.unpack("<d", struct.pack("<Q", (int(kf) + 1023) << 52))[0]
        got = p * scale
        ref = math.exp(xf)
        max_exp_rel = max(max_exp_rel, abs(got - ref) / ref)
    assert max_exp_rel < 5e-16, f"exp_2d max rel err {max_exp_rel}"

    # log_2d valid domain: positive normal FP64 [2^-1022, 1e307]
    magic = 0x00095F619980C433
    ls = np.concatenate([np.geomspace(2.2250738585072014e-308, 1e307, 5000), np.linspace(1e-6, 2.0, 5000)])
    max_log_rel = 0.0
    for x in ls:
        xf = float(x)
        if xf == 1.0:
            continue
        xb = struct.unpack("<Q", struct.pack("<d", xf))[0]
        ki = ((xb + magic) >> 52) - 1023
        mb = (xb - ((ki & 0xFFFFFFFFFFFFFFFF) << 52)) & 0xFFFFFFFFFFFFFFFF
        m = struct.unpack("<d", struct.pack("<Q", mb))[0]
        t = (m - 1.0) / (m + 1.0)
        s = t * t
        p = 1.0 / 19.0
        for d in (17, 15, 13, 11, 9, 7, 5, 3, 1):
            p = (1.0 / float(d)) + s * p
        got = (2.0 * t * p + ki * ln2_lo) + ki * ln2_hi
        ref = math.log(xf)
        max_log_rel = max(max_log_rel, abs(got - ref) / abs(ref))
    assert max_log_rel < 5e-16, f"log_2d max rel err {max_log_rel}"
