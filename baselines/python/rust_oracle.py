"""Independent Python/SciPy NFXP & Hotz-Miller CCP oracle for Rust (1987).

Uses independent dense NumPy/SciPy algorithms:
  - Dense 90x90 transition matrix P and dense `np.linalg.solve(I - T'(EV), F)`
    for Newton-Kantorovich iterations (no Sherman-Morrison algebra).
  - Independent `scipy.optimize.minimize` (BFGS with exact dense-IFT gradient)
    for MLE verification.
  - Independent Hotz-Miller (1993) 2-step finite-dependence CCP inversion (2nd stage) and
    `scipy.optimize.minimize` pseudo-MLE.
  - Full 500-point cold-start joint likelihood grid sweep.
"""

from __future__ import annotations

import json
import pathlib
import struct
import sys
import time

import numpy as np
from scipy.optimize import minimize, root

MAGIC_IN = 0x5255535453494C31
MAGIC_OUT = 0x525553544F555431


def load_input_bin(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    hdr = struct.unpack_from("<QQQQddddddddQQQQ", raw, 0)
    magic, S, K, n_obs = hdr[0:4]
    assert magic == MAGIC_IN, f"Bad input magic: {hex(magic)}"
    beta, cost_scale, p0, p1, p2, init_rc, init_th1, tol = hdr[4:12]
    max_contr, max_nk, max_outer, _ = hdr[12:16]
    off = 128
    n0 = np.frombuffer(raw, dtype="<f8", count=S, offset=off).copy()
    off += S * 8
    n1 = np.frombuffer(raw, dtype="<f8", count=S, offset=off).copy()
    off += S * 8
    p1_rf = np.frombuffer(raw, dtype="<f8", count=S, offset=off).copy()
    off += S * 8
    sweep_rc = np.frombuffer(raw, dtype="<f8", count=K, offset=off).copy()
    off += K * 8
    sweep_th1 = np.frombuffer(raw, dtype="<f8", count=K, offset=off).copy()
    return {
        "S": S,
        "K": K,
        "n_obs": n_obs,
        "beta": beta,
        "cost_scale": cost_scale,
        "p0": p0,
        "p1": p1,
        "p2": p2,
        "init_rc": init_rc,
        "init_th1": init_th1,
        "tol": tol,
        "max_contr": max_contr,
        "max_nk": max_nk,
        "max_outer": max_outer,
        "n0": n0,
        "n1": n1,
        "p1_rf": p1_rf,
        "sweep_rc": sweep_rc,
        "sweep_th1": sweep_th1,
    }


def load_output_bin(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    hdr = struct.unpack_from("<QQQQQQQQQQdddddddddd", raw, 0)
    magic, S, K = hdr[0:3]
    assert magic == MAGIC_OUT, f"Bad output magic: {hex(magic)}"
    off = 160
    ev = np.frombuffer(raw, dtype="<f8", count=S, offset=off).copy()
    off += S * 8
    p_rep = np.frombuffer(raw, dtype="<f8", count=S, offset=off).copy()
    off += S * 8
    dev_hm = np.frombuffer(raw, dtype="<f8", count=S, offset=off).copy()
    off += S * 8
    sweep_ll = np.frombuffer(raw, dtype="<f8", count=K, offset=off).copy()
    off += K * 8
    sweep_ev0 = np.frombuffer(raw, dtype="<f8", count=K, offset=off).copy()
    cntfrq = hdr[9]
    return {
        "S": S,
        "K": K,
        "mle_outer_iters": hdr[3],
        "mle_nk_total": hdr[4],
        "sweep_nk_total": hdr[5],
        "ticks_mle": hdr[6],
        "ticks_hm": hdr[7],
        "ticks_sweep": hdr[8],
        "cntfrq_hz": cntfrq,
        "ms_mle": (hdr[6] * 1000.0 / cntfrq) if cntfrq else 0.0,
        "ms_hm": (hdr[7] * 1000.0 / cntfrq) if cntfrq else 0.0,
        "ms_sweep": (hdr[8] * 1000.0 / cntfrq) if cntfrq else 0.0,
        "mle_rc": hdr[10],
        "mle_th1": hdr[11],
        "mle_se_rc": hdr[12],
        "mle_se_th1": hdr[13],
        "mle_ll": hdr[14],
        "hm_rc": hdr[15],
        "hm_th1": hdr[16],
        "hm_ll": hdr[17],
        "bellman_max_res": hdr[18],
        "hm_fd_max_err": hdr[19],
        "EV": ev,
        "P_rep": p_rep,
        "dEV_hm": dev_hm,
        "sweep_ll": sweep_ll,
        "sweep_ev0": sweep_ev0,
    }


def build_transition_matrix(S: int, p0: float, p1: float, p2: float) -> np.ndarray:
    P = np.zeros((S, S), dtype=np.float64)
    for i in range(S):
        if i <= S - 3:
            P[i, i] = p0
            P[i, i + 1] = p1
            P[i, i + 2] = p2
        elif i == S - 2:
            P[i, i] = p0
            P[i, i + 1] = p1 + p2
        else:
            P[i, i] = 1.0
    return P


def solve_bellman_dense(
    rc: float,
    th1: float,
    P: np.ndarray,
    x: np.ndarray,
    beta: float,
    cost_scale: float,
    n_contr: int = 20,
    max_nk: int = 25,
    tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Independent dense SciPy/NumPy centered Bellman + dense Newton-Kantorovich."""
    S = len(x)
    c = cost_scale * th1 * x
    e = np.zeros(S, dtype=np.float64)
    I = np.eye(S, dtype=np.float64)
    P_centered = P - P[0:1, :]

    for _ in range(n_contr):
        v0 = -c + beta * e
        v1 = -rc
        m = np.maximum(v0, v1)
        W = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
        PW = P @ W
        e_new = PW - PW[0]
        if np.max(np.abs(e_new - e)) < tol:
            e = e_new
            break
        e = e_new

    nk_used = 0
    for nk in range(max_nk):
        v0 = -c + beta * e
        v1 = -rc
        m = np.maximum(v0, v1)
        e0 = np.exp(v0 - m)
        e1 = np.exp(v1 - m)
        W = m + np.log(e0 + e1)
        PW = P @ W
        F = e - (PW - PW[0])
        q0 = e0 / (e0 + e1)
        if np.max(np.abs(F)) < tol:
            break
        J = I - beta * (P_centered * q0[None, :])
        step = np.linalg.solve(J, F)
        e = e - step
        e[0] = 0.0
        nk_used = nk + 1

    v0 = -c + beta * e
    v1 = -rc
    m = np.maximum(v0, v1)
    e0 = np.exp(v0 - m)
    e1 = np.exp(v1 - m)
    W = m + np.log(e0 + e1)
    PW = P @ W
    ev = PW[0] / (1.0 - beta) + e
    q0 = e0 / (e0 + e1)
    q1 = e1 / (e0 + e1)
    return e, ev, q0, q1, nk_used


def run_oracle(inp: dict) -> dict:
    S = inp["S"]
    K = inp["K"]
    beta = inp["beta"]
    cost_scale = inp["cost_scale"]
    n0 = inp["n0"]
    n1 = inp["n1"]
    N_tot = n0 + n1
    p1_rf = inp["p1_rf"]
    x = np.arange(S, dtype=np.float64)
    P = build_transition_matrix(S, inp["p0"], inp["p1"], inp["p2"])
    P_centered = P - P[0:1, :]
    I = np.eye(S, dtype=np.float64)

    # 1. Full NFXP MLE via SciPy BFGS with exact dense-IFT analytical gradient
    t0 = time.perf_counter()
    nk_counter = [0]

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        rc, th1 = float(params[0]), float(params[1])
        e, _ev, q0, q1, nk = solve_bellman_dense(
            rc, th1, P, x, beta, cost_scale, inp["max_contr"], inp["max_nk"], inp["tol"]
        )
        nk_counter[0] += nk
        v0 = -cost_scale * th1 * x + beta * e
        v1 = -rc
        m = np.maximum(v0, v1)
        W = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
        ll = float(np.sum(n0 * (v0 - W) + n1 * (v1 - W)))
        # Dense IFT gradient
        J = I - beta * (P_centered * q0[None, :])
        b_rc = P_centered @ (-q1)
        b_th = P_centered @ (-cost_scale * x * q0)
        de_rc = np.linalg.solve(J, b_rc)
        de_th = np.linalg.solve(J, b_th)
        d_rc = -1.0 - beta * de_rc
        d_th = cost_scale * x - beta * de_th
        sw = n1 * q0 - n0 * q1
        g_rc = float(np.sum(sw * d_rc))
        g_th = float(np.sum(sw * d_th))
        return -ll, np.array([-g_rc, -g_th], dtype=np.float64)

    res = minimize(
        nll_and_grad,
        np.array([inp["init_rc"], inp["init_th1"]], dtype=np.float64),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-12, "maxiter": 100},
    )
    # Polish exact score root grad(RC, th1) = 0 with independent SciPy Powell hybrid solver
    res_root = root(
        lambda p: nll_and_grad(p)[1],
        res.x,
        method="hybr",
        tol=1e-14,
    )
    mle_rc, mle_th1 = float(res_root.x[0]), float(res_root.x[1])
    e_mle, ev_mle, q0_mle, q1_mle, _ = solve_bellman_dense(
        mle_rc, mle_th1, P, x, beta, cost_scale, inp["max_contr"], inp["max_nk"], inp["tol"]
    )
    v0 = -cost_scale * mle_th1 * x + beta * e_mle
    v1 = -mle_rc
    m = np.maximum(v0, v1)
    W = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
    mle_ll = float(np.sum(n0 * (v0 - W) + n1 * (v1 - W)))

    # Fisher information standard errors at MLE
    J = I - beta * (P_centered * q0_mle[None, :])
    de_rc = np.linalg.solve(J, P_centered @ (-q1_mle))
    de_th = np.linalg.solve(J, P_centered @ (-cost_scale * x * q0_mle))
    d_rc = -1.0 - beta * de_rc
    d_th = cost_scale * x - beta * de_th
    iw = N_tot * q0_mle * q1_mle
    H11 = float(np.sum(iw * d_rc * d_rc))
    H12 = float(np.sum(iw * d_rc * d_th))
    H22 = float(np.sum(iw * d_th * d_th))
    det = H11 * H22 - H12 * H12
    mle_se_rc = float(np.sqrt(H22 / det))
    mle_se_th1 = float(np.sqrt(H11 / det))
    t_mle_ms = (time.perf_counter() - t0) * 1000.0

    # Verify uncentered Bellman residual
    v0_u = -cost_scale * mle_th1 * x + beta * ev_mle
    v1_u = -mle_rc + beta * ev_mle[0]
    m_u = np.maximum(v0_u, v1_u)
    W_u = m_u + np.log(np.exp(v0_u - m_u) + np.exp(v1_u - m_u))
    bellman_max_res = float(np.max(np.abs(ev_mle - P @ W_u)))

    # 2. Hotz-Miller (1993) 2-step finite-dependence CCP inversion (2nd stage) & pseudo-MLE
    t1 = time.perf_counter()
    dev_hm = P_centered @ (-np.log(p1_rf))

    def hm_nll_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        rc, th1 = float(params[0]), float(params[1])
        diff = -rc + cost_scale * th1 * x - beta * dev_hm
        md = np.maximum(0.0, diff)
        lse = md + np.log(np.exp(-md) + np.exp(diff - md))
        ll = float(np.sum(n1 * (diff - lse) + n0 * (-lse)))
        q1_h = np.exp(diff - lse)
        sw = n1 - N_tot * q1_h
        g_rc = float(np.sum(sw * (-1.0)))
        g_th = float(np.sum(sw * (cost_scale * x)))
        return -ll, np.array([-g_rc, -g_th], dtype=np.float64)

    res_hm = minimize(
        hm_nll_grad,
        np.array([inp["init_rc"], inp["init_th1"]], dtype=np.float64),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-12},
    )
    res_hm_root = root(lambda p: hm_nll_grad(p)[1], res_hm.x, method="hybr", tol=1e-14)
    hm_rc, hm_th1 = float(res_hm_root.x[0]), float(res_hm_root.x[1])
    hm_ll = float(-hm_nll_grad(res_hm_root.x)[0])
    # Exact finite-dependence identity check at MLE CCPs
    dev_hm_mle = P_centered @ (-np.log(q1_mle))
    hm_fd_max_err = float(np.max(np.abs((ev_mle - ev_mle[0]) - dev_hm_mle)))
    t_hm_ms = (time.perf_counter() - t1) * 1000.0

    # 3. 500-point cold-start joint likelihood grid sweep
    t2 = time.perf_counter()
    sweep_ll = np.empty(K, dtype=np.float64)
    sweep_ev0 = np.empty(K, dtype=np.float64)
    sweep_nk_total = 0
    for k in range(K):
        rc_k = float(inp["sweep_rc"][k])
        th_k = float(inp["sweep_th1"][k])
        e_k, ev_k, _, _, nk_k = solve_bellman_dense(
            rc_k, th_k, P, x, beta, cost_scale, 12, inp["max_nk"], inp["tol"]
        )
        sweep_nk_total += nk_k
        v0_k = -cost_scale * th_k * x + beta * e_k
        v1_k = -rc_k
        m_k = np.maximum(v0_k, v1_k)
        W_k = m_k + np.log(np.exp(v0_k - m_k) + np.exp(v1_k - m_k))
        sweep_ll[k] = float(np.sum(n0 * (v0_k - W_k) + n1 * (v1_k - W_k)))
        sweep_ev0[k] = float(ev_k[0])
    t_sweep_ms = (time.perf_counter() - t2) * 1000.0

    return {
        "mle_rc": mle_rc,
        "mle_th1": mle_th1,
        "mle_se_rc": mle_se_rc,
        "mle_se_th1": mle_se_th1,
        "mle_ll": mle_ll,
        "mle_outer_iters": int(res.nit),
        "mle_nk_total": int(nk_counter[0]),
        "hm_rc": hm_rc,
        "hm_th1": hm_th1,
        "hm_ll": hm_ll,
        "bellman_max_res": bellman_max_res,
        "hm_fd_max_err": hm_fd_max_err,
        "sweep_nk_total": int(sweep_nk_total),
        "ms_mle": t_mle_ms,
        "ms_hm": t_hm_ms,
        "ms_sweep": t_sweep_ms,
        "EV": ev_mle,
        "P_rep": q1_mle,
        "dEV_hm": dev_hm,
        "sweep_ll": sweep_ll,
        "sweep_ev0": sweep_ev0,
    }


if __name__ == "__main__":
    in_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("data/rust_zurcher.bin")
    inp = load_input_bin(in_path)
    out = run_oracle(inp)
    summary = {k: v for k, v in out.items() if not isinstance(v, np.ndarray)}
    print(json.dumps(summary, indent=2))
