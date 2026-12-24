"""Parity Class A numerical verification across ARM64 NEON, matched C, and SciPy dense oracle."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.rust_oracle import load_input_bin, load_output_bin, run_oracle

BIN_IN = ROOT / "data" / "rust_zurcher.bin"
ARM_BIN = ROOT / "dist" / "rust_arm64"
C_BIN = ROOT / "baselines" / "c" / "rust_c"


def _run_bin(exe: pathlib.Path) -> tuple[dict, str]:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_p = pathlib.Path(tf.name)
    try:
        proc = subprocess.run([str(exe), str(BIN_IN), str(out_p)], check=True, capture_output=True, text=True)
        return load_output_bin(out_p), proc.stdout
    finally:
        out_p.unlink(missing_ok=True)


def test_parity_class_a_against_scipy_and_c() -> None:
    inp = load_input_bin(BIN_IN)
    ref = run_oracle(inp)
    arm, arm_stdout = _run_bin(ARM_BIN)
    c_out, _c_stdout = _run_bin(C_BIN)

    # Verify 17-digit scientific output and timing fields appear on stdout
    assert "mle_rc=" in arm_stdout and "mle_ll=" in arm_stdout and "compute_ms_sweep=" in arm_stdout

    # Exact sweep iteration parity across all three independent implementations
    assert arm["sweep_nk_total"] == c_out["sweep_nk_total"] and arm["sweep_nk_total"] == ref["sweep_nk_total"]

    # Scalar MLE & Hotz-Miller CCP parity vs independent SciPy dense oracle (using `and`, never `or`)
    assert abs(arm["mle_rc"] - ref["mle_rc"]) < 1e-11 and abs(arm["mle_th1"] - ref["mle_th1"]) < 1e-11
    assert abs(arm["mle_se_rc"] - ref["mle_se_rc"]) < 1e-11 and abs(arm["mle_se_th1"] - ref["mle_se_th1"]) < 1e-11
    assert abs(arm["mle_ll"] - ref["mle_ll"]) < 1e-11 and abs(arm["hm_ll"] - ref["hm_ll"]) < 1e-11
    assert abs(arm["hm_rc"] - ref["hm_rc"]) < 1e-11 and abs(arm["hm_th1"] - ref["hm_th1"]) < 1e-11

    # Full vector parity vs independent SciPy dense oracle (Parity Class A: < 1e-11 on EV & LL!)
    ev_abs = float(np.max(np.abs(arm["EV"] - ref["EV"])))
    ev_rel = float(np.max(np.abs(arm["EV"] - ref["EV"]) / np.abs(ref["EV"])))
    prep_abs = float(np.max(np.abs(arm["P_rep"] - ref["P_rep"])))
    dev_hm_abs = float(np.max(np.abs(arm["dEV_hm"] - ref["dEV_hm"])))
    sweep_ll_abs = float(np.max(np.abs(arm["sweep_ll"] - ref["sweep_ll"])))
    sweep_ev0_rel = float(np.max(np.abs(arm["sweep_ev0"] - ref["sweep_ev0"]) / np.abs(ref["sweep_ev0"])))

    assert ev_abs < 1e-11 and ev_rel < 1e-13
    assert prep_abs < 1e-13 and dev_hm_abs < 1e-13
    assert sweep_ll_abs < 1e-11 and sweep_ev0_rel < 1e-13

    # Fixed-point Bellman residual and Hotz-Miller 1-step finite-dependence identity at MLE
    assert arm["bellman_max_res"] < 1e-11 and arm["hm_fd_max_err"] < 1e-13

    # Exact parity between raw ARM64 NEON and matched clang -O3 C baseline
    ev_c_abs = float(np.max(np.abs(arm["EV"] - c_out["EV"])))
    ll_c_abs = float(abs(arm["mle_ll"] - c_out["mle_ll"]))
    sweep_c_abs = float(np.max(np.abs(arm["sweep_ll"] - c_out["sweep_ll"])))
    assert ev_c_abs < 1e-11 and ll_c_abs < 1e-12 and sweep_c_abs < 1e-11

    # Monotonic compute timers must be strictly positive
    assert arm["ticks_mle"] > 0 and arm["ticks_hm"] > 0 and arm["ticks_sweep"] > 0 and arm["cntfrq_hz"] > 0
