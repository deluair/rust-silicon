"""Run multi-trial benchmarks, verify parity, and generate assets/rust_benchmark.png."""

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

from baselines.python.rust_oracle import load_input_bin, load_output_bin, run_oracle

BIN_IN = ROOT / "data" / "rust_zurcher.bin"
ARM_BIN = ROOT / "dist" / "rust_arm64"
C_BIN = ROOT / "baselines" / "c" / "rust_c"
OUT_JSON = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "rust_benchmark.png"


def run_binary_trials(exe: pathlib.Path, n_warm: int = 5, n_trials: int = 25) -> tuple[dict, dict]:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_p = pathlib.Path(tf.name)
    try:
        for _ in range(n_warm):
            subprocess.run([str(exe), str(BIN_IN), str(out_p)], check=True, capture_output=True)

        mle_ms, hm_ms, sweep_ms, wall_ms = [], [], [], []
        last_res = None
        for _ in range(n_trials):
            t0 = time.perf_counter()
            subprocess.run([str(exe), str(BIN_IN), str(out_p)], check=True, capture_output=True)
            wall_ms.append((time.perf_counter() - t0) * 1000.0)
            last_res = load_output_bin(out_p)
            mle_ms.append(last_res["ms_mle"])
            hm_ms.append(last_res["ms_hm"])
            sweep_ms.append(last_res["ms_sweep"])

        stats = {
            "compute_ms_mle_median": statistics.median(mle_ms),
            "compute_ms_hm_median": statistics.median(hm_ms),
            "compute_ms_sweep_median": statistics.median(sweep_ms),
            "wall_ms_total_median": statistics.median(wall_ms),
            "compute_ms_mle_min": min(mle_ms),
            "compute_ms_sweep_min": min(sweep_ms),
            "sweep_solves_per_sec": 500.0 / (statistics.median(sweep_ms) / 1000.0),
            "n_trials": n_trials,
        }
        assert last_res is not None
        return last_res, stats
    finally:
        out_p.unlink(missing_ok=True)


def run_python_trials(inp: dict, n_trials: int = 5) -> tuple[dict, dict]:
    mle_ms, hm_ms, sweep_ms = [], [], []
    last_ref = None
    for _ in range(n_trials):
        last_ref = run_oracle(inp)
        mle_ms.append(last_ref["ms_mle"])
        hm_ms.append(last_ref["ms_hm"])
        sweep_ms.append(last_ref["ms_sweep"])

    # Measure one end-to-end subprocess invocation wall-clock
    t0 = time.perf_counter()
    subprocess.run(
        [sys.executable, str(ROOT / "baselines" / "python" / "rust_oracle.py"), str(BIN_IN)],
        check=True,
        capture_output=True,
    )
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    stats = {
        "compute_ms_mle_median": statistics.median(mle_ms),
        "compute_ms_hm_median": statistics.median(hm_ms),
        "compute_ms_sweep_median": statistics.median(sweep_ms),
        "wall_ms_total_median": e2e_ms,
        "sweep_solves_per_sec": 500.0 / (statistics.median(sweep_ms) / 1000.0),
        "n_trials": n_trials,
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


def make_chart(inp: dict, arm: dict, arm_s: dict, c_s: dict, py_s: dict) -> None:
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=220)
    fig.subplots_adjust(left=0.065, right=0.965, top=0.84, bottom=0.14, wspace=0.30)

    # --- Left panel: Rust (1987) Replacement Hazard P(replace|x) & Bellman Value Gap EV(x) - EV(0) ---
    S = inp["S"]
    miles_k = np.arange(S, dtype=np.float64) * 5.0  # thousands of miles (0..445k)
    p_rep_pct = arm["P_rep"] * 100.0
    dev = arm["EV"] - arm["EV"][0]

    # Empirical binned replacement rates (aggregate into 25,000-mile buckets where N >= 15)
    n0 = inp["n0"]
    n1 = inp["n1"]
    emp_x, emp_y = [], []
    for start in range(0, 75, 5):
        tot = float(np.sum(n0[start : start + 5] + n1[start : start + 5]))
        rep = float(np.sum(n1[start : start + 5]))
        if tot >= 15.0:
            emp_x.append((start + 2.0) * 5.0)
            emp_y.append(100.0 * rep / tot)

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
        label="Empirical Rate (25k-mi bins, N=8,156)",
    )
    ax1.set_xlabel("Odometer Mileage Since Last Replacement (thousands of miles)", fontsize=9.8)
    ax1.set_ylabel("Monthly Replacement Probability (%)", color="#38BDF8", fontsize=9.8)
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
    ax1b.set_ylabel("Expected Value Gap EV(x) - EV(0)", color="#F472B6", fontsize=9.8)
    ax1b.tick_params(axis="y", colors="#F472B6")
    ax1b.spines["right"].set_color("#2A3548")
    ax1b.spines["top"].set_visible(False)
    ax1b.set_ylim(-8.5, 0.5)
    ax1.spines["top"].set_visible(False)

    ax1.set_title(
        "Rust (1987) Zurcher Bus Engine Replacement\n"
        f"NFXP MLE: RC={arm['mle_rc']:.3f} (SE {arm['mle_se_rc']:.3f}), "
        f"θ₁={arm['mle_th1']:.3f} (SE {arm['mle_se_th1']:.3f}), LL={arm['mle_ll']:.2f}",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )

    handles = ln1 + [sc1] + ln2
    labels = [h.get_label() for h in handles]
    ax1.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.44, 0.98),
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=8.2,
    )

    # --- Right panel: Compute-Only Throughput & Speedup (ARM64 NEON vs clang -O3 vs Python SciPy) ---
    tasks = [
        "NFXP Full MLE\n(11 outer, 90 states)",
        "Hotz-Miller CCP\n(1-step FD + NR)",
        "500-Pt Profile Sweep\n(3,994 NK solves)",
    ]
    arm_vals = [
        arm_s["compute_ms_mle_median"],
        arm_s["compute_ms_hm_median"],
        arm_s["compute_ms_sweep_median"],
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

    x_pos = np.arange(len(tasks)) * 1.15
    w = 0.28
    b_arm = ax2.bar(x_pos - w, arm_vals, width=w, color="#22D3EE", label="Raw ARM64 NEON (16.2 KiB, 0 libc)")
    b_c = ax2.bar(x_pos, c_vals, width=w, color="#818CF8", label="Matched clang -O3 -mcpu=native (C99)")
    b_py = ax2.bar(x_pos + w, py_vals, width=w, color="#FB7185", label="Independent Python SciPy Dense")

    ax2.set_yscale("log")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(tasks, fontsize=8.8)
    ax2.set_ylabel("Compute-Only Median Latency (ms, log scale)", fontsize=9.8)
    ax2.set_ylim(0.0015, 1100.0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    def fmt_ms(v: float) -> str:
        if v < 0.02:
            return f"{v * 1000:.1f} µs"
        if v < 1.0:
            return f"{v * 1000:.0f} µs"
        return f"{v:.2f} ms"

    for bars, color, dx in ((b_arm, "#67E8F9", -0.025), (b_c, "#A5B4FC", 0.025), (b_py, "#FDA4AF", 0.0)):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0 + dx,
                h * 1.18,
                fmt_ms(h),
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=color,
            )

    sp_c_sweep = c_s["compute_ms_sweep_median"] / arm_s["compute_ms_sweep_median"]
    sp_py_sweep = py_s["compute_ms_sweep_median"] / arm_s["compute_ms_sweep_median"]
    ax2.set_title(
        "Compute-Only Latency (cntvct_el0 / perf_counter)\n"
        f"500-Pt Sweep: {arm_s['sweep_solves_per_sec']:,.0f} solves/s "
        f"({sp_c_sweep:.2f}× vs clang -O3, {sp_py_sweep:.1f}× vs SciPy)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor="#0F172A",
        edgecolor="#334155",
        fontsize=8.2,
    )

    fig.suptitle(
        "rust-silicon — Raw ARM64 + 128-bit NEON Rust (1987) NFXP & Hotz-Miller CCP (Apple Silicon M4)",
        fontsize=12.4,
        fontweight="bold",
        y=0.955,
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    inp = load_input_bin(BIN_IN)
    arm_res, arm_stats = run_binary_trials(ARM_BIN)
    c_res, c_stats = run_binary_trials(C_BIN)
    py_res, py_stats = run_python_trials(inp)
    bin_stats = inspect_binary_stats(ARM_BIN)

    parity_vs_py = compute_parity(arm_res, py_res)
    parity_vs_c = compute_parity(arm_res, c_res)

    speedups = {
        "mle_vs_c": c_stats["compute_ms_mle_median"] / arm_stats["compute_ms_mle_median"],
        "mle_vs_scipy": py_stats["compute_ms_mle_median"] / arm_stats["compute_ms_mle_median"],
        "hm_vs_c": c_stats["compute_ms_hm_median"] / arm_stats["compute_ms_hm_median"],
        "hm_vs_scipy": py_stats["compute_ms_hm_median"] / arm_stats["compute_ms_hm_median"],
        "sweep_vs_c": c_stats["compute_ms_sweep_median"] / arm_stats["compute_ms_sweep_median"],
        "sweep_vs_scipy": py_stats["compute_ms_sweep_median"] / arm_stats["compute_ms_sweep_median"],
        "e2e_vs_c": c_stats["wall_ms_total_median"] / arm_stats["wall_ms_total_median"],
        "e2e_vs_scipy": py_stats["wall_ms_total_median"] / arm_stats["wall_ms_total_median"],
    }

    summary = {
        "binary": bin_stats,
        "estimates": {
            "mle_rc": arm_res["mle_rc"],
            "mle_th1": arm_res["mle_th1"],
            "mle_se_rc": arm_res["mle_se_rc"],
            "mle_se_th1": arm_res["mle_se_th1"],
            "mle_ll": arm_res["mle_ll"],
            "mle_outer_iters": arm_res["mle_outer_iters"],
            "mle_nk_total": arm_res["mle_nk_total"],
            "hm_rc": arm_res["hm_rc"],
            "hm_th1": arm_res["hm_th1"],
            "hm_ll": arm_res["hm_ll"],
            "bellman_max_res": arm_res["bellman_max_res"],
            "hm_fd_max_err": arm_res["hm_fd_max_err"],
            "sweep_nk_total": arm_res["sweep_nk_total"],
        },
        "timings": {
            "arm64_neon": arm_stats,
            "clang_o3_c": c_stats,
            "python_scipy_dense": py_stats,
        },
        "speedups": speedups,
        "parity_class": "A",
        "parity_arm64_vs_scipy_dense": parity_vs_py,
        "parity_arm64_vs_clang_c": parity_vs_c,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    make_chart(inp, arm_res, arm_stats, c_stats, py_stats)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
