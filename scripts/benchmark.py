"""Run 4-way multi-trial benchmarks, verify dynamic parity class, and generate assets/rust_benchmark.png."""

from __future__ import annotations

import json
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.rust_oracle import (
    build_transition_matrix,
    load_input_bin,
    load_output_bin,
    run_oracle,
    solve_bellman_dense,
)

BIN_IN = ROOT / "data" / "rust_zurcher.bin"
ARM_BIN = ROOT / "dist" / "rust_arm64"
C_BIN = ROOT / "baselines" / "c" / "rust_c"
C_SIMD_BIN = ROOT / "baselines" / "c" / "rust_c_simd"
OUT_JSON = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "rust_benchmark.png"


def detect_cpu_brand() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return "Apple Silicon"


def compute_alternative_ses(inp: dict, rc: float, th1: float) -> dict:
    """Compute Observed Hessian and observation-level BHHH (OPG) SEs at the MLE."""
    S = inp["S"]
    beta = inp["beta"]
    cs = inp["cost_scale"]
    n0 = inp["n0"]
    n1 = inp["n1"]
    x = np.arange(S, dtype=np.float64)
    P = build_transition_matrix(S, inp["p0"], inp["p1"], inp["p2"])
    Pc = P - P[0:1, :]
    I = np.eye(S, dtype=np.float64)

    def grad_and_bhhh(rc_v: float, th_v: float) -> tuple[np.ndarray, np.ndarray]:
        _e, _ev, q0, q1, _ = solve_bellman_dense(
            rc_v, th_v, P, x, beta, cs, inp["max_contr"], inp["max_nk"], inp["tol"]
        )
        J = I - beta * (Pc * q0[None, :])
        de_rc = np.linalg.solve(J, Pc @ (-q1))
        de_th = np.linalg.solve(J, Pc @ (-cs * x * q0))
        d_rc = -1.0 - beta * de_rc
        d_th = cs * x - beta * de_th
        sw = n1 * q0 - n0 * q1
        g = np.array([float(np.sum(sw * d_rc)), float(np.sum(sw * d_th))], dtype=np.float64)
        w_bhhh = n1 * (q0**2) + n0 * (q1**2)
        B = np.array(
            [
                [float(np.sum(w_bhhh * d_rc * d_rc)), float(np.sum(w_bhhh * d_rc * d_th))],
                [float(np.sum(w_bhhh * d_rc * d_th)), float(np.sum(w_bhhh * d_th * d_th))],
            ],
            dtype=np.float64,
        )
        return g, B

    g0, B = grad_and_bhhh(rc, th1)
    se_bhhh = np.sqrt(np.diag(np.linalg.inv(B)))

    eps = 1e-6
    g_rc_p, _ = grad_and_bhhh(rc + eps, th1)
    g_rc_m, _ = grad_and_bhhh(rc - eps, th1)
    g_th_p, _ = grad_and_bhhh(rc, th1 + eps)
    g_th_m, _ = grad_and_bhhh(rc, th1 - eps)
    H_obs = -np.column_stack([(g_rc_p - g_rc_m) / (2.0 * eps), (g_th_p - g_th_m) / (2.0 * eps)])
    H_obs = 0.5 * (H_obs + H_obs.T)
    se_obs = np.sqrt(np.diag(np.linalg.inv(H_obs)))

    return {
        "score_inf_norm": float(np.max(np.abs(g0))),
        "observed_hessian_se_rc": float(se_obs[0]),
        "observed_hessian_se_th1": float(se_obs[1]),
        "bhhh_se_rc": float(se_bhhh[0]),
        "bhhh_se_th1": float(se_bhhh[1]),
    }


def run_native_interleaved_trials(
    exes: dict[str, pathlib.Path],
    n_warm: int = 8,
    n_trials: int = 35,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Run interleaved forward/reverse trials across all native binaries to cancel DVFS drift."""
    items = list(exes.items())
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_p = pathlib.Path(tf.name)
    try:
        for _ in range(n_warm):
            for _name, exe in items:
                subprocess.run([str(exe), str(BIN_IN), str(out_p)], check=True, capture_output=True)

        rec: dict[str, dict[str, list[float]]] = {
            name: {"mle": [], "hm": [], "sweep": [], "wall": []} for name, _ in items
        }
        last_res: dict[str, dict] = {}
        for trial in range(n_trials):
            order = items if (trial % 2 == 0) else list(reversed(items))
            for name, exe in order:
                t0 = time.perf_counter()
                subprocess.run([str(exe), str(BIN_IN), str(out_p)], check=True, capture_output=True)
                rec[name]["wall"].append((time.perf_counter() - t0) * 1000.0)
                parsed = load_output_bin(out_p)
                last_res[name] = parsed
                rec[name]["mle"].append(parsed["ms_mle"])
                rec[name]["hm"].append(parsed["ms_hm"])
                rec[name]["sweep"].append(parsed["ms_sweep"])

        stats_out: dict[str, dict] = {}
        for name, _ in items:
            med_sweep = statistics.median(rec[name]["sweep"])
            stats_out[name] = {
                "compute_ms_mle_median": statistics.median(rec[name]["mle"]),
                "compute_ms_hm_median": statistics.median(rec[name]["hm"]),
                "compute_ms_sweep_median": med_sweep,
                "wall_ms_total_median": statistics.median(rec[name]["wall"]),
                "compute_ms_mle_min": min(rec[name]["mle"]),
                "compute_ms_sweep_min": min(rec[name]["sweep"]),
                "sweep_grid_points_per_sec": 500.0 / (med_sweep / 1000.0),
                "n_trials": n_trials,
                "n_e2e_trials": n_trials,
                "interleaved": True,
            }
        return last_res, stats_out
    finally:
        out_p.unlink(missing_ok=True)


def run_python_trials(inp: dict, n_trials: int = 5, n_e2e_trials: int = 5) -> tuple[dict, dict]:
    mle_ms, hm_ms, sweep_ms = [], [], []
    last_ref = None
    for _ in range(n_trials):
        last_ref = run_oracle(inp)
        mle_ms.append(last_ref["ms_mle"])
        hm_ms.append(last_ref["ms_hm"])
        sweep_ms.append(last_ref["ms_sweep"])

    # Measure >= 5 end-to-end subprocess invocations for a genuine wall-clock median
    e2e_runs = []
    for _ in range(n_e2e_trials):
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, str(ROOT / "baselines" / "python" / "rust_oracle.py"), str(BIN_IN)],
            check=True,
            capture_output=True,
        )
        e2e_runs.append((time.perf_counter() - t0) * 1000.0)

    med_sweep = statistics.median(sweep_ms)
    stats = {
        "compute_ms_mle_median": statistics.median(mle_ms),
        "compute_ms_hm_median": statistics.median(hm_ms),
        "compute_ms_sweep_median": med_sweep,
        "wall_ms_total_median": statistics.median(e2e_runs),
        "sweep_grid_points_per_sec": 500.0 / (med_sweep / 1000.0),
        "n_trials": n_trials,
        "n_e2e_trials": n_e2e_trials,
    }
    assert last_ref is not None
    return last_ref, stats


def inspect_binary_stats(exe: pathlib.Path) -> dict:
    dis = subprocess.check_output(["otool", "-tvj", str(exe)], text=True)
    neon_lines = [ln for ln in dis.splitlines() if re.search(r"\.(2d|16b)\b", ln)]
    fmla_lines = [ln for ln in dis.splitlines() if re.search(r"\b(fmla|fmls)\.2d\b", ln)]
    total_insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    return {
        "total_bytes": exe.stat().st_size,
        "total_instructions": len(total_insns),
        "neon_128bit_opcodes": len(neon_lines),
        "neon_fmla_fmls_opcodes": len(fmla_lines),
    }


def compute_parity(a: dict, b: dict) -> dict:
    out = {}
    for k in ("mle_rc", "mle_th1", "mle_se_rc", "mle_se_th1", "mle_ll", "hm_rc", "hm_th1", "hm_ll"):
        ad = float(abs(a[k] - b[k]))
        rd = float(ad / max(abs(b[k]), 1e-15))
        out[k] = {"max_abs": ad, "max_rel": rd}
    for k in ("EV", "P_rep", "dEV_hm", "sweep_ll", "sweep_ev0"):
        ad = float(np.max(np.abs(a[k] - b[k])))
        rd = float(np.max(np.abs(a[k] - b[k]) / np.maximum(np.abs(b[k]), 1e-15)))
        out[k] = {"max_abs": ad, "max_rel": rd}
    return out


def classify_parity(p: dict) -> str:
    """Dynamically determine parity class from actual measured errors (never hardcoded)."""
    class_a = (
        p["mle_rc"]["max_abs"] < 1e-11
        and p["mle_th1"]["max_abs"] < 1e-11
        and p["mle_se_rc"]["max_abs"] < 1e-11
        and p["mle_se_th1"]["max_abs"] < 1e-11
        and p["mle_ll"]["max_abs"] < 1e-11
        and p["hm_rc"]["max_abs"] < 1e-11
        and p["hm_th1"]["max_abs"] < 1e-11
        and p["hm_ll"]["max_abs"] < 1e-11
        and p["EV"]["max_abs"] < 1e-11
        and p["EV"]["max_rel"] < 1e-13
        and p["P_rep"]["max_abs"] < 1e-13
        and p["dEV_hm"]["max_abs"] < 1e-13
        and p["sweep_ll"]["max_abs"] < 1e-11
        and p["sweep_ev0"]["max_rel"] < 1e-13
    )
    if class_a:
        return "A"
    class_b = (
        p["mle_rc"]["max_abs"] < 1e-8
        and p["mle_th1"]["max_abs"] < 1e-8
        and p["mle_ll"]["max_abs"] < 1e-8
        and p["EV"]["max_rel"] < 1e-10
    )
    return "B" if class_b else "FAIL"


def make_chart(
    cpu_brand: str,
    inp: dict,
    arm: dict,
    arm_s: dict,
    c_simd_s: dict,
    c_s: dict,
    py_s: dict,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B0F17",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#2A3548",
            "axes.labelcolor": "#E5E7EB",
            "text.color": "#F3F4F6",
            "xtick.color": "#9CA3AF",
            "ytick.color": "#9CA3AF",
            "grid.color": "#1F2937",
            "font.family": "DejaVu Sans",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.0), dpi=220)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.83, bottom=0.15, wspace=0.29)

    # --- Left panel: Rust (1987) Replacement Hazard P(replace|x) & Bellman Value Gap EV(x) - EV(0) ---
    S = inp["S"]
    miles_k = np.arange(S, dtype=np.float64) * 5.0  # thousands of miles (0..445k)
    p_rep_pct = arm["P_rep"] * 100.0
    dev = arm["EV"] - arm["EV"][0]

    # Empirical binned replacement rates (25,000-mile buckets where N >= 15; excludes 7 obs >= 375k mi)
    n0 = inp["n0"]
    n1 = inp["n1"]
    emp_x, emp_y = [], []
    n_plotted = 0
    n_total = round(float(np.sum(n0 + n1)))
    for start in range(0, 75, 5):
        tot = float(np.sum(n0[start : start + 5] + n1[start : start + 5]))
        rep = float(np.sum(n1[start : start + 5]))
        if tot >= 15.0:
            emp_x.append((start + 2.0) * 5.0)
            emp_y.append(100.0 * rep / tot)
            n_plotted += round(tot)

    ln1 = ax1.plot(
        miles_k,
        p_rep_pct,
        color="#38BDF8",
        linewidth=2.4,
        label="NFXP Hazard P(replace | x) [%]",
        zorder=4,
    )
    sc1 = ax1.scatter(
        emp_x,
        emp_y,
        color="#FBBF24",
        edgecolor="#0B0F17",
        linewidth=0.7,
        s=36,
        zorder=5,
        label=f"Empirical Rate (25k-mi bins ≥15 obs: N={n_plotted:,} / {n_total:,})",
    )
    ax1.set_xlabel("Odometer Mileage Since Last Replacement (thousands of miles)", fontsize=9.6)
    ax1.set_ylabel("Monthly Replacement Probability (%)", color="#38BDF8", fontsize=9.6)
    ax1.tick_params(axis="y", colors="#38BDF8")
    ax1.set_xlim(0, 445)
    ax1.set_ylim(-0.3, 10.5)
    ax1.grid(True, linestyle="--", alpha=0.45)

    ax1b = ax1.twinx()
    ln2 = ax1b.plot(
        miles_k,
        dev,
        color="#F472B6",
        linewidth=2.1,
        linestyle="--",
        label="Bellman Value Gap EV(x) - EV(0)",
        zorder=3,
    )
    ax1b.set_ylabel("Expected Value Gap EV(x) - EV(0)", color="#F472B6", fontsize=9.6)
    ax1b.tick_params(axis="y", colors="#F472B6")
    ax1b.spines["right"].set_color("#2A3548")
    ax1b.spines["top"].set_visible(False)
    ax1b.set_ylim(-8.5, 0.5)
    ax1.spines["top"].set_visible(False)

    ax1.set_title(
        "Rust (1987) Zurcher Bus Engine Replacement (Groups 1–4)\n"
        f"NFXP MLE: RC={arm['mle_rc']:.3f} (Fisher SE {arm['mle_se_rc']:.3f}), "
        f"θ₁={arm['mle_th1']:.3f} (SE {arm['mle_se_th1']:.3f}), LL={arm['mle_ll']:.2f}",
        fontsize=10.0,
        fontweight="bold",
        pad=10,
    )

    handles = ln1 + [sc1] + ln2
    labels = [h.get_label() for h in handles]
    ax1.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.45, 0.98),
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=7.9,
    )

    # --- Right panel: 4-Way Compute-Only Latency (ARM64 NEON vs NEON-C vs Scalar-C vs SciPy Dense) ---
    tasks = [
        "NFXP Full MLE\n(Native: 26 NK;\nSciPy: 623 NK)",
        "Hotz-Miller 2-Step\n(2nd-stage CCP\ninversion + NR)",
        "500-Pt Joint LL Grid\n(Cold start;\n~3,994 NK solves)",
    ]
    arm_vals = [
        arm_s["compute_ms_mle_median"],
        arm_s["compute_ms_hm_median"],
        arm_s["compute_ms_sweep_median"],
    ]
    csimd_vals = [
        c_simd_s["compute_ms_mle_median"],
        c_simd_s["compute_ms_hm_median"],
        c_simd_s["compute_ms_sweep_median"],
    ]
    c_vals = [
        c_s["compute_ms_mle_median"],
        c_s["compute_ms_hm_median"],
        c_s["compute_ms_sweep_median"],
    ]
    py_vals = [
        py_s["compute_ms_mle_median"],
        py_s["compute_ms_hm_median"],
        py_s["compute_ms_sweep_median"],
    ]

    x_pos = np.arange(len(tasks)) * 1.45
    w = 0.26
    b_arm = ax2.bar(x_pos - 1.5 * w, arm_vals, width=w, color="#22D3EE", label="Raw ARM64 NEON (16.2 KiB, 0 libc/libm)")
    b_simd = ax2.bar(x_pos - 0.5 * w, csimd_vals, width=w, color="#34D399", label="NEON-Intrinsics C (clang -O3 + <arm_neon.h>)")
    b_c = ax2.bar(x_pos + 0.5 * w, c_vals, width=w, color="#818CF8", label="Scalar-libm C (clang -O3 -mcpu=native -lm)")
    b_py = ax2.bar(x_pos + 1.5 * w, py_vals, width=w, color="#FB7185", label="Independent Python SciPy Dense")

    ax2.set_yscale("log")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(tasks, fontsize=8.4)
    ax2.set_ylabel("Compute-Only Median Latency (ms, log scale)", fontsize=9.6)
    ax2.set_ylim(0.0012, 5000.0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    def fmt_ms(v: float) -> str:
        if v < 0.02:
            return f"{v * 1000:.1f}µs"
        if v < 1.0:
            return f"{v * 1000:.0f}µs"
        if v < 10.0:
            return f"{v:.2f}ms"
        return f"{v:.1f}ms"

    for bars, color, dx in (
        (b_arm, "#67E8F9", -0.02),
        (b_simd, "#6EE7B7", 0.0),
        (b_c, "#A5B4FC", 0.0),
        (b_py, "#FDA4AF", 0.0),
    ):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0 + dx,
                h * 1.20,
                fmt_ms(h),
                ha="center",
                va="bottom",
                fontsize=6.1,
                fontweight="bold",
                color=color,
            )

    sp_simd_sweep = c_simd_s["compute_ms_sweep_median"] / arm_s["compute_ms_sweep_median"]
    sp_c_sweep = c_s["compute_ms_sweep_median"] / arm_s["compute_ms_sweep_median"]
    sp_py_sweep = py_s["compute_ms_sweep_median"] / arm_s["compute_ms_sweep_median"]
    ax2.set_title(
        "Compute-Only Latency (CNTVCT_EL0 / perf_counter)\n"
        f"500-Pt Grid: {arm_s['sweep_grid_points_per_sec']:,.0f} grid-pts/s "
        f"({sp_simd_sweep:.2f}× vs NEON-C, {sp_c_sweep:.2f}× vs Scalar-C, {sp_py_sweep:.1f}× vs SciPy)",
        fontsize=9.8,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=7.6,
    )

    fig.suptitle(
        f"rust-silicon — Raw ARM64 + 128-bit NEON Rust (1987) NFXP & Hotz-Miller CCP ({cpu_brand})",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    cpu_brand = detect_cpu_brand()
    inp = load_input_bin(BIN_IN)
    native_res, native_stats = run_native_interleaved_trials(
        {"arm": ARM_BIN, "c_simd": C_SIMD_BIN, "c_scalar": C_BIN},
        n_warm=8,
        n_trials=35,
    )
    arm_res, arm_stats = native_res["arm"], native_stats["arm"]
    c_simd_res, c_simd_stats = native_res["c_simd"], native_stats["c_simd"]
    c_res, c_stats = native_res["c_scalar"], native_stats["c_scalar"]
    py_res, py_stats = run_python_trials(inp, n_trials=5, n_e2e_trials=5)
    bin_stats = inspect_binary_stats(ARM_BIN)
    alt_ses = compute_alternative_ses(inp, arm_res["mle_rc"], arm_res["mle_th1"])

    parity_vs_py = compute_parity(arm_res, py_res)
    parity_vs_c = compute_parity(arm_res, c_res)
    parity_vs_c_simd = compute_parity(arm_res, c_simd_res)
    parity_class = classify_parity(parity_vs_py)
    assert parity_class == "A", f"Expected Parity Class A, got {parity_class}"

    speedups = {
        "mle_vs_neon_c": c_simd_stats["compute_ms_mle_median"] / arm_stats["compute_ms_mle_median"],
        "mle_vs_scalar_c": c_stats["compute_ms_mle_median"] / arm_stats["compute_ms_mle_median"],
        "mle_vs_scipy": py_stats["compute_ms_mle_median"] / arm_stats["compute_ms_mle_median"],
        "hm_vs_neon_c": c_simd_stats["compute_ms_hm_median"] / arm_stats["compute_ms_hm_median"],
        "hm_vs_scalar_c": c_stats["compute_ms_hm_median"] / arm_stats["compute_ms_hm_median"],
        "hm_vs_scipy": py_stats["compute_ms_hm_median"] / arm_stats["compute_ms_hm_median"],
        "sweep_vs_neon_c": c_simd_stats["compute_ms_sweep_median"] / arm_stats["compute_ms_sweep_median"],
        "sweep_vs_scalar_c": c_stats["compute_ms_sweep_median"] / arm_stats["compute_ms_sweep_median"],
        "sweep_vs_scipy": py_stats["compute_ms_sweep_median"] / arm_stats["compute_ms_sweep_median"],
        "e2e_vs_neon_c": c_simd_stats["wall_ms_total_median"] / arm_stats["wall_ms_total_median"],
        "e2e_vs_scalar_c": c_stats["wall_ms_total_median"] / arm_stats["wall_ms_total_median"],
        "e2e_vs_scipy": py_stats["wall_ms_total_median"] / arm_stats["wall_ms_total_median"],
    }

    summary = {
        "hardware": {"cpu_brand": cpu_brand},
        "binary": bin_stats,
        "estimates": {
            "mle_rc": arm_res["mle_rc"],
            "mle_th1": arm_res["mle_th1"],
            "mle_se_rc_conditional_expected_fisher": arm_res["mle_se_rc"],
            "mle_se_th1_conditional_expected_fisher": arm_res["mle_se_th1"],
            "mle_se_rc_observed_hessian": alt_ses["observed_hessian_se_rc"],
            "mle_se_th1_observed_hessian": alt_ses["observed_hessian_se_th1"],
            "mle_se_rc_bhhh": alt_ses["bhhh_se_rc"],
            "mle_se_th1_bhhh": alt_ses["bhhh_se_th1"],
            "mle_score_inf_norm": alt_ses["score_inf_norm"],
            "mle_ll": arm_res["mle_ll"],
            "mle_outer_updates": arm_res["mle_outer_iters"],
            "mle_outer_evals": arm_res["mle_outer_iters"] + 1,
            "mle_nk_total_native": arm_res["mle_nk_total"],
            "mle_nk_total_scipy_bfgs_hybr": py_res["mle_nk_total"],
            "hm_rc": arm_res["hm_rc"],
            "hm_th1": arm_res["hm_th1"],
            "hm_ll": arm_res["hm_ll"],
            "bellman_max_res": arm_res["bellman_max_res"],
            "hm_fd_max_err_at_mle": arm_res["hm_fd_max_err"],
            "sweep_nk_total_arm64": arm_res["sweep_nk_total"],
            "sweep_nk_total_neon_c": c_simd_res["sweep_nk_total"],
            "sweep_nk_total_scalar_c": c_res["sweep_nk_total"],
            "sweep_nk_total_scipy": py_res["sweep_nk_total"],
        },
        "timings": {
            "arm64_neon": arm_stats,
            "clang_o3_neon_c": c_simd_stats,
            "clang_o3_scalar_c": c_stats,
            "python_scipy_dense": py_stats,
        },
        "speedups": speedups,
        "parity_class": parity_class,
        "parity_arm64_vs_scipy_dense": parity_vs_py,
        "parity_arm64_vs_neon_c": parity_vs_c_simd,
        "parity_arm64_vs_scalar_c": parity_vs_c,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    make_chart(cpu_brand, inp, arm_res, arm_stats, c_simd_stats, c_stats, py_stats)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
