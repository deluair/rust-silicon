# rust-silicon

![rust-silicon header](assets/header.jpg)

**Rust (1987) Nested Fixed-Point (NFXP) Dynamic Discrete Choice Bellman Contraction, Banded Sherman-Morrison Newton-Kantorovich, and Hotz-Miller (1993) CCP Inversion in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/rust_arm64` is a **16,631-byte (16.2 KiB)** standalone, ad-hoc signed macOS ARM64 Mach-O executable emitted directly from Python as raw 32-bit AArch64 instruction words — **zero compiler, zero assembler, zero linker, zero `libc`, zero `libm`, zero `libSystem` calls** (`nm -u` is empty; all I/O uses direct XNU `svc #0x80` kernel traps).

On the canonical **Rust (1987) Harold Zurcher Madison Metro Bus Engine Replacement dataset** (`8,156` monthly transitions across `104` buses in Groups 1–4, `60` replacements, `90` mileage bins of `5,000` miles, $\beta = 0.9999$), `dist/rust_arm64` runs **1.21–1.23× faster than a matched-algorithm `clang -O3 -mcpu=native` C99 binary** and **41–464× faster than an independent dense Python/SciPy oracle**, achieving **Parity Class A** (`< 1e-11` max absolute error on both `EV(x)` and `LL`, `0.0` bit-identical difference on Hotz-Miller `LL`).

![rust-silicon benchmark and hazard](assets/rust_benchmark.png)

---

## 1. Econometric Architecture

Let $x \in \{0, 1, \dots, 89\}$ denote discretized bus mileage (5,000-mile bins), $c(x; \theta_1) = 0.001\,\theta_1 x$ the monthly linear operating/maintenance cost, $RC$ the engine replacement cost, $\beta = 0.9999$, and $P \in \mathbb{R}^{90 \times 90}$ the empirical upper-banded mileage transition matrix ($p_0 = 2875/8156$, $p_1 = 5184/8156$, $p_2 = 97/8156$).

1. **Centered Bellman Contraction (Rust 1987, §4; Iskhakov et al. 2016):**
   Write $EV(x) = EV(0) + \tilde{e}(x)$ with $\tilde{e}(0) = 0$. The centered fixed-point equation removes the $1/(1-\beta) = 10^4$ level ill-conditioning:
   $$\tilde{e}(x) = (P \tilde{W}(\tilde{e}))(x) - (P \tilde{W}(\tilde{e}))(0), \qquad \tilde{W}(x) = \max(v_0(x), -RC) + \log\!\left(1 + \exp(-|v_0(x) + RC|)\right)$$
   where $v_0(x) = -c(x) + \beta \tilde{e}(x)$. At convergence ($|\tilde{e} - T(\tilde{e})|_\infty < 10^{-14}$), the exact uncentered expected value function is recovered in closed form: $EV(0) = (P\tilde{W})(0)/(1-\beta)$ and $EV(x) = EV(0) + \tilde{e}(x)$.
   In `dist/rust_arm64`, both `exp` and `log` are implemented in branchless 128-bit NEON FP64 SIMD (`v*.2d`, 4 states/iter via two interleaved FMA chains; `< 5e-16` relative error, zero `libm`).

2. **Exact $O(S)$ Banded Sherman-Morrison Newton-Kantorovich Solver:**
   Differentiating $\tilde{F}(\tilde{e}) = \tilde{e} - (P - \mathbf{1} p_{0,\cdot}^\top)\tilde{W}(\tilde{e})$ gives the exact Jacobian:
   $$\tilde{J} = \underbrace{I - \beta P\,\mathrm{diag}(q_0)}_{U:\ \text{upper-triangular banded (bw=2)}} + \mathbf{1}\,r^\top, \qquad r_j = \beta p_{0,j} q_0(j)\ \ (j \in \{0,1,2\}).$$
   By Sherman-Morrison, solving $\tilde{J} z = b$ requires zero $O(S^3)$ factorization: `dist/rust_arm64` solves $U y = b$ and $U h = \mathbf{1}$ **simultaneously** in a single backward substitution pass packing $[y_i, h_i]$ into one 128-bit NEON `v*.2d` register per state, then applies $z = y - \frac{r^\top y}{1 + r^\top h} h$ via `trn1.2d` / `trn2.2d` / `fmls.2d`.

3. **Full NFXP MLE via Analytical Implicit-Function-Theorem Fisher Scoring:**
   At each outer step, the same $O(S)$ Sherman-Morrison solver evaluates $\partial \tilde{e}/\partial RC$ and $\partial \tilde{e}/\partial \theta_1$ analytically, accumulates the exact score and $2\times 2$ expected Fisher information matrix in NEON `2D`, and converges to $|g|_\infty < 10^{-12}$ in `11` outer iterations (`26` total NK solves) with exact asymptotic standard errors.

4. **Hotz-Miller (1993) 1-Step Finite-Dependence CCP Inversion:**
   Exploiting 1-period renewal finite dependence, $\Delta EV_{\text{HM}}(x) = -\sum_j (P_{x,j} - P_{0,j})\log \hat{p}_1(j)$ is computed directly in NEON `log_2d` + `P_mul`, followed by a $2\times 2$ Newton-Raphson pseudo-MLE and an exact finite-dependence identity check at the NFXP MLE (`max_err = 1.78e-15`).

5. **500-Point Cold-Start Profile-Likelihood Sweep:**
   Evaluates a $25 \times 20$ grid spanning $RC \in [7.5, 12.5]$ and $\theta_1 \in [1.5, 4.0]$ with **cold start** ($\tilde{e} = 0$, 12 contractions + NK to $10^{-14}$, totaling exactly `3,994` NK solves across all three implementations) in a single native call.

---

## 2. Primary-Source Dataset & Structural Estimates

- **Source:** John Rust (1987) Harold Zurcher Madison Metro Bus dataset, Groups 1–4 (`data/zurcher_groups1234.csv`, mirrored from Aguirregabiria & Mira 2010 / Rust's NFXP archive at `https://raw.githubusercontent.com/amrods/zurcher/master/data1234.csv`).
- **Sample:** `104` buses (`870`: 15, `50`: 4, `203`: 48, `530875`: 37), `8,260` raw monthly rows $\rightarrow$ **`8,156` monthly transitions**, `60` engine replacements, `90` mileage bins (`5,000` miles/bin, max observed `388,254` miles).
- **Checksums & full citations:** Verified in [data/manifest.json](data/manifest.json) (`zurcher_groups1234.csv` SHA-256 `650d672f38ca3d0fc5416dce1551075ed243fe7f05ed070d505a190810cac63d`).

| Estimator | $RC$ | $\mathrm{SE}(RC)$ | $\theta_1$ | $\mathrm{SE}(\theta_1)$ | Log-Likelihood | Fixed-Point Residual |
|---|---:|---:|---:|---:|---:|---:|
| **NFXP MLE (Rust 1987, $\beta=0.9999$)** | `9.989225187833` | `0.920985` | `2.672324400894` | `0.463259` | `-298.961330001453` | `4.55e-13` |
| **Hotz-Miller (1993) 2-Step CCP** | `10.480165917698` | — | `3.362880828116` | — | `-298.492794303465` | `1.78e-15` (FD identity at MLE) |

---

## 3. Benchmarks & Parity Class A Verification (Apple Silicon M4)

Timings are medians across `25` timed trials (`5` warmup) for native binaries using hardware monotonic `cntvct_el0` / `cntfrq_el0` (compute-only) plus process wall-clock, and `5` timed trials for the independent dense Python/SciPy oracle (`baselines/python/rust_oracle.py`, `scipy.optimize.minimize` + `scipy.optimize.root` + dense $90\times 90$ `np.linalg.solve`). All numbers match [data/benchmark_results.json](data/benchmark_results.json) and `assets/rust_benchmark.png`.

| Workload | Raw ARM64 NEON (`dist/rust_arm64`) | Matched `clang -O3 -mcpu=native` (`rust_c`) | Independent Python SciPy Dense | Speedup vs `clang -O3` | Speedup vs SciPy Dense |
|---|---:|---:|---:|---:|---:|
| **NFXP Full MLE** (11 outer, 26 NK) | **0.0659 ms** (`65.9 µs`) | 0.0800 ms (`80.0 µs`) | 18.94 ms | **1.21×** | **287.6×** |
| **Hotz-Miller CCP** (1-step FD + NR) | **0.0040 ms** (`4.0 µs`) | 0.0049 ms (`4.9 µs`) | 1.84 ms | **1.23×** | **463.9×** |
| **500-Pt Profile Sweep** (3,994 NK solves) | **5.83 ms** (`85,770 solves/s`) | 7.13 ms (`70,088 solves/s`) | 241.56 ms (`2,070 solves/s`) | **1.22×** | **41.4×** |
| **End-to-End Wall-Clock** (all 3 stages + I/O) | **7.95 ms** | 9.19 ms | 638.73 ms | **1.16×** | **80.3×** |

### Numerical Parity Summary — **Parity Class A**

| Quantity | ARM64 NEON vs Independent SciPy Dense (Max Abs / Max Rel) | ARM64 NEON vs Matched `clang -O3` C (Max Abs / Max Rel) |
|---|---|---|
| `mle_rc` | `1.78e-14` / `1.78e-15` | `1.78e-15` / `1.78e-16` |
| `mle_th1` | `1.33e-14` / `4.99e-15` | `3.55e-15` / `1.33e-15` |
| `mle_ll` | `2.27e-13` / `7.61e-16` | `2.27e-13` / `7.61e-16` |
| `EV[90]` (uncentered fixed point) | `7.96e-12` / `5.58e-15` | `2.27e-12` / `1.60e-15` |
| `P_rep[90]` ($P(\text{replace}\mid x)$) | `4.58e-16` / `1.80e-14` | `3.61e-16` / `7.15e-15` |
| `hm_rc` / `hm_ll` | `1.78e-15` / `0.00e+00` | `1.78e-15` / `0.00e+00` |
| `sweep_ll[500]` (all 500 grid points) | `3.41e-12` / `1.06e-14` | `3.58e-12` / `1.11e-14` |
| `sweep_ev0[500]` (all 500 grid points) | `1.96e-11` / `1.59e-14` | `1.89e-11` / `1.54e-14` |
| `sweep_nk_total` | `3994 == 3994` (exact) | `3994 == 3994` (exact) |

---

## 4. Verified Raw Machine-Code Disassembly (`otool -tvj dist/rust_arm64`)

Binary profile: `16,631` bytes total, `1,744` AArch64 instructions, **`591` 128-bit NEON SIMD opcodes** (`151` `fmla.2d`/`fmls.2d` fused multiply-adds), `nm -u` empty, valid `codesign -vvv`.

| Section | Virtual Address | Hex Word | AArch64 / NEON Instruction | Role |
|---|---:|---:|---|---|
| Entry (`_start`) | `0x100001000` | `a9bf7bfd` | `stp x29, x30, [sp, #-0x10]!` | Direct `LC_MAIN` entry (zero `mov x*, sp`) |
| Entry (`_start`) | `0x100001018` | `d2800090` | `mov x16, #0x4` | XNU `SYS_write` syscall number |
| Entry (`_start`) | `0x10000101c` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (zero `libc`) |
| Timer | `0x100001144` | `d5033fdf` | `isb` | Pipeline barrier before timer read |
| Timer | `0x100001148` | `d53be05c` | `mrs x28, CNTVCT_EL0` | Hardware monotonic cycle counter |
| Bellman 4-Wide NEON | `0x100001fac` | `6e69e55a` | `fcmge.2d v26, v10, v9` | Branchless `v0 >= v1` choice-prob mask |
| Bellman 4-Wide NEON | `0x100001fb4` | `4e69f54e` | `fmax.2d v14, v10, v9` | Log-sum-exp stabilizer $m = \max(v_0, v_1)$ |
| Bellman 4-Wide NEON | `0x100001fec` | `4e618842` | `frintn.2d v2, v2` | Vectorized Cody-Waite `exp_2d` range reduction |
| Bellman 4-Wide NEON | `0x100001ff4` | `4ef2cc40` | `fmls.2d v0, v2, v18` | Interleaved 128-bit NEON FMA chain |
| Sherman-Morrison NK | `0x100002530` | `acc104e0` | `ldp q0, q1, [x7], #0x20` | Load interleaved `[y_i, h_i]`, `[y_{i+1}, h_{i+1}]` |
| Sherman-Morrison NK | `0x100002534` | `4ec12802` | `trn1.2d v2, v0, v1` | De-interleave `[y_i, y_{i+1}]` |
| Sherman-Morrison NK | `0x100002538` | `4ec16803` | `trn2.2d v3, v0, v1` | De-interleave `[h_i, h_{i+1}]` |
| Sherman-Morrison NK | `0x10000253c` | `4ee3ccc2` | `fmls.2d v2, v6, v3` | Exact rank-1 update $z = y - \alpha h$ |

---

## 5. Exact Reproduction

```bash
# 1. Build dataset binary & verify SHA-256 manifest
python3 data/build_dataset.py

# 2. Emit raw signed ARM64 NEON binary (zero compiler/libc/libm)
python3 silicon/build_rust.py
codesign -vvv dist/rust_arm64 && nm -u dist/rust_arm64

# 3. Compile matched clang -O3 -mcpu=native C baseline
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/rust_c.c -lm -o baselines/c/rust_c

# 4. Run full 6-gate local verification suite (hygiene, codesign, NEON, Parity Class A, ruff, cost guard)
./scripts/verify.sh

# 5. Re-run multi-trial benchmarks and regenerate assets/rust_benchmark.png
uv run --with numpy --with scipy --with matplotlib python scripts/benchmark.py
```

---

## 6. Scope, Limitations & Where We Lose

- **Platform & ABI lock-in:** `dist/rust_arm64` emits raw macOS ARM64 Mach-O binaries with Apple XNU syscall numbers (`svc #0x80`). It does not run on x86_64 or Linux without a separate ELF/Linux-syscall emitter.
- **Model specialization:** The $O(S)$ Banded Sherman-Morrison Newton-Kantorovich solver exploits the 3-diagonal upper-banded transition structure ($dx \in \{0,1,2\}$) and single-state renewal reset ($x \to 0$) of Rust (1987) with linear maintenance cost $c(x) = 0.001\,\theta_1 x$ and even state count $S \le 96$. Arbitrary dense transition matrices, multi-dimensional unobserved heterogeneity (Kasahara & Shimotsu / Arcidiacono & Miller EM), or dynamic games require general $O(S^3)$ LU/GMRES solvers.
- **Where a C/Rust compiler catches up or wins:** Our 1.21–1.23× lead over `clang -O3 -mcpu=native` comes primarily from inlined 4-wide (2× 128-bit NEON `2D`) vectorized `exp_2d`/`log_2d` where macOS `clang` emits scalar `libm` `_exp`/`_log` calls. Against a hand-vectorized C/C++ implementation using Apple Accelerate `vvexp`/`vvlog` or SLEEF SIMD intrinsics, or on large multi-core sweeps where OpenMP/pthreads parallelize across all Apple Silicon performance cores, a compiled SIMD+multithreaded baseline would match or surpass this single-threaded kernel.
- **Timer frequency scaling:** Under macOS 15+ on Apple Silicon, XNU exposes `CNTFRQ_EL0 = 24 MHz` to binaries with `LC_BUILD_VERSION` macOS 14.0 (`dist/rust_arm64`) and `1,000 MHz` to native SDK binaries (`rust_c`), scaling `CNTVCT_EL0` proportionally so `ticks / cntfrq_el0` measures identical wall seconds (verified against external `time.perf_counter()`).

---

## References

- Rust, J. (1987). *Optimal Replacement of GMC Bus Engines: An Empirical Model of Harold Zurcher*. Econometrica, 55(5), 999–1033.
- Hotz, V. J., & Miller, R. A. (1993). *Conditional Choice Probabilities and the Estimation of Dynamic Models*. Review of Economic Studies, 60(3), 497–529.
- Aguirregabiria, V., & Mira, P. (2010). *Dynamic Discrete Choice Structural Models: A Survey*. Journal of Econometrics, 156(1), 38–67.
- Iskhakov, F., Lee, J., Rust, J., Schjerning, B., & Seo, K. (2016). *Comment on "Constrained Optimization Approaches to Estimation of Structural Models"*. Econometrica, 84(1), 365–370.

## License

MIT — see [LICENSE](LICENSE).
