# rust-silicon

![rust-silicon header](assets/header.jpg)

**Rust (1987) Nested Fixed-Point (NFXP) Dynamic Discrete Choice Bellman Contraction, Banded Sherman-Morrison Newton-Kantorovich, and Hotz-Miller (1993) 2-Step CCP Inversion in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/rust_arm64` is a **16,631-byte (16.2 KiB)** standalone, ad-hoc signed macOS ARM64 Mach-O executable emitted directly from Python as raw 32-bit AArch64 instruction words — **zero compiler, zero assembler, zero linker, zero `libc`, zero `libm`, zero `libSystem` calls** (`nm -u` is empty; all I/O uses direct XNU `svc #0x80` kernel traps).

On the canonical **Rust (1987) Harold Zurcher Madison Metro Bus Engine Replacement dataset** (`data1234.csv`, Groups 1–4: `8,156` monthly transitions across `104` buses, `60` replacements, `90` mileage bins of `5,000` miles, $\beta = 0.9999$), benchmarked on **Apple M5 Max** (35 interleaved forward/reverse trials):
- **Matches** a controlled hand-vectorized `<arm_neon.h>` `clang -O3 -mcpu=native` strict IEEE-754 C99 baseline (`baselines/c/rust_c_simd.c`) at **1.00–1.13×** (`4.31 ms` vs `4.30 ms`, `0.9995×` on the 500-point joint likelihood grid; `1.01×` on NFXP MLE; `1.13×` on Hotz-Miller), confirming that inline 128-bit NEON `exp`/`log` and critical-path Sherman-Morrison scheduling drive the performance over scalar `libm`.
- Runs **1.18–1.70× faster** than a matched-algorithm scalar-`libm` `clang -O3 -mcpu=native` C99 baseline (`baselines/c/rust_c.c`) and **47.1× faster** on the 500-point joint likelihood grid (**63.5×** end-to-end) than an independent dense Python/SciPy oracle (`baselines/python/rust_oracle.py`).
- Achieves dynamically verified **Parity Class A** against all three baselines (`4.55e-12` max abs / `3.19e-15` max rel on `EV[90]` vs SciPy; `1.82e-12` max abs / `1.27e-15` max rel vs NEON-C; `5.68e-14` max abs on `mle_ll`; `3.58e-12` max abs on `sweep_ll[500]`; `1.60e-14` max rel on `sweep_ev0[500]`).

![rust-silicon benchmark and hazard](assets/rust_benchmark.png)

---

## 1. Econometric Architecture

Let $x \in \{0, 1, \dots, 89\}$ denote discretized bus mileage (5,000-mile bins), $c(x; \theta_1) = 0.001\,\theta_1 x$ the monthly linear operating/maintenance cost, $RC$ the engine replacement cost, $\beta = 0.9999$, and $P \in \mathbb{R}^{90 \times 90}$ the empirical upper-banded mileage transition matrix ($p_0 = 2875/8156$, $p_1 = 5184/8156$, $p_{2+} = 97/8156$; see Section 2 regarding the two `dx > 2` transitions pooled into `2+`).

1. **Centered Bellman Contraction (Rust 1987, §4; Iskhakov et al. 2016):**
   Write $EV(x) = EV(0) + \tilde{e}(x)$ with $\tilde{e}(0) = 0$. Centering removes the $1/(1-\beta) = 10^4$ level ill-conditioning:
   $$\tilde{e}(x) = (P \tilde{W}(\tilde{e}))(x) - (P \tilde{W}(\tilde{e}))(0), \qquad \tilde{W}(x) = \max(v_0(x), -RC) + \log\!\left(1 + \exp(-|v_0(x) + RC|)\right)$$
   where $v_0(x) = -c(x) + \beta \tilde{e}(x)$. At convergence ($|\tilde{e} - T(\tilde{e})|_\infty < 10^{-14}$), the uncentered expected value function is recovered in closed form: $EV(0) = (P\tilde{W})(0)/(1-\beta)$ and $EV(x) = EV(0) + \tilde{e}(x)$.
   In `dist/rust_arm64`, both `exp` and `log` run in branchless 128-bit NEON FP64 SIMD (`v*.2d`, 4 states/iter via two interleaved FMA chains, zero `libm`). Independently verified accuracy domains (`tests/test_parity.py`):
   - `_exp_2d`: valid on $x \in (-708.0, 708.0]$ with `< 5e-16` max relative error (`~3.2e-16` tested); inputs $x \le -708.0$ flush cleanly to `0.0` (where $e^{-708} \approx 3.31\times 10^{-308}$) and $x > 708.0$ clamp at `708.0`.
   - `_log_2d`: valid on positive normal IEEE-754 doubles $[2^{-1022}, 10^{307}]$ with `< 5e-16` max relative error (`~4.4e-16` tested; $\log(1.0) = 0.0$ exact). Callers validate positive finite inputs before invoking `_log_2d`.

2. **Exact $O(S)$ Banded Sherman-Morrison Newton-Kantorovich Solver:**
   Differentiating $\tilde{F}(\tilde{e}) = \tilde{e} - (P - \mathbf{1} p_{0,\cdot}^\top)\tilde{W}(\tilde{e})$ gives the exact Jacobian:
   $$\tilde{J} = \underbrace{I - \beta P\,\mathrm{diag}(q_0)}_{U:\ \text{upper-triangular banded (bw=2)}} + \mathbf{1}\,r^\top, \qquad r_j = \beta p_{0,j} q_0(j)\ \ (j \in \{0,1,2\}).$$
   By Sherman-Morrison, solving $\tilde{J} z = b$ avoids $O(S^3)$ factorization: `dist/rust_arm64` solves $U y = b$ and $U h = \mathbf{1}$ simultaneously in a single backward pass packing $[y_i, h_i]$ into one 128-bit NEON `v*.2d` register per state, then applies $z = y - \frac{r^\top y}{1 + r^\top h} h$ via `trn1.2d` / `trn2.2d` / `fmls.2d` with a singularity guard on $1 + r^\top h$.

3. **Full NFXP MLE via Analytical Implicit-Function-Theorem Fisher Scoring:**
   At each outer step, the same $O(S)$ Sherman-Morrison solver evaluates $\partial \tilde{e}/\partial RC$ and $\partial \tilde{e}/\partial \theta_1$ analytically, accumulates the score and $2\times 2$ conditional expected Fisher information matrix in NEON `2D`, and converges to $|\Delta\theta|_\infty < 10^{-13}$ and $|g|_\infty < 10^{-11}$ in **`11` parameter updates (`12` scoring evaluations, `26` total NK solves)**.

4. **Hotz-Miller (1993) 2-Step Finite-Dependence CCP Estimator:**
   - **First stage (precomputed in `data/build_dataset.py`, outside the inner HM timer):** quadratic logistic regression $\hat{p}_1(x) = \sigma(-10.462 + 20.838 u - 14.955 u^2)$ with $u = x/90$. Note that the quadratic fit peaks near state `63` and declines thereafter; states `78–89` have zero observations in the sample.
   - **Second stage (timed):** exploiting 1-period renewal finite dependence, $\Delta EV_{\text{HM}}(x) = -\sum_j (P_{x,j} - P_{0,j})\log \hat{p}_1(j)$ is computed in NEON `_log_2d` + `_pmul_neon`, followed by a $2\times 2$ Newton-Raphson pseudo-MLE. Separately, the exact finite-dependence identity $\max_x |(EV_{\text{MLE}}(x) - EV_{\text{MLE}}(0)) - (P - \mathbf{1}p_{0,\cdot}^\top)(-\log P_{\text{rep,MLE}})|$ is verified at the NFXP MLE (`1.78e-15`; this checks the renewal identity at NFXP CCPs, not an HM fixed-point residual).

5. **500-Point Cold-Start Joint Likelihood Grid Sweep:**
   Evaluates a $25 \times 20$ **joint likelihood grid** (holding no nuisance parameters profiled out) spanning $RC \in [7.5, 12.5]$ and $\theta_1 \in [1.5, 4.0]$ with **cold start** ($\tilde{e} = 0$, 12 contractions + NK to $10^{-14}$, totaling `3,993` NK solves in ARM64 and NEON-C, `3,994` in Scalar-C, and `3,992` in SciPy Dense) in a single native call.

---

## 2. Primary-Source Dataset, Transition Disclosure & Structural Estimates

- **Source & Provenance:** Groups 1–4 extract (`data1234.csv`, attributed to Aguirregabiria & Mira 2010 and derived from John Rust's 1987 NFXP archive), mirrored from `https://github.com/amrods/zurcher` (`retrieved_date: 2026-12-23`, matching upstream `data1234.csv` byte-for-byte). Pinned SHA-256 checksums are verified non-circularly in [data/manifest.json](data/manifest.json) (`zurcher_groups1234.csv` SHA-256 `650d672f38ca3d0fc5416dce1551075ed243fe7f05ed070d505a190810cac63d`; LF/binary line endings enforced by `.gitattributes`).
- **Sample & Transition Censoring Disclosure:** `104` buses (`870`: 15, `50`: 4, `203`: 48, `530875`: 37), `8,260` raw monthly rows $\rightarrow$ **`8,156` monthly transitions**, `60` engine replacements, `90` mileage bins (`5,000` miles/bin, max observed `388,254` miles). Exact bin-increment counts are **`2,875` (`dx=0`), `5,184` (`dx=1`), `95` (`dx=2`), and `2` (`dx > 2`)**: bus `78` (`Apr-82 → May-82`, `dx=24` bins) and bus `101` (`Nov-84 → Dec-84`, `dx=4` bins). Following the standard 3-state transition discretization, those two `dx > 2` transitions are pooled into the `2+` category (`95 + 2 = 97`, $p_{2+} = 97/8156$); the 3-diagonal transition matrix assigns zero probability to `dx > 2`.

### Structural Parameter Estimates & Standard Error Disclosure

The native binaries compute **conditional expected Fisher information standard errors** (inverting the expected information matrix conditional on the first-stage empirical transition probabilities $p_0, p_1, p_{2+}$, without accounting for first-stage transition estimation variance). For full econometric transparency, the table below reports **Observed Hessian** and **BHHH (outer-product-of-gradient)** SEs alongside **Rust (1987) Table IX** (Groups 1–4, $\beta = 0.9999$, which used BHHH SEs on Rust's original raw archive; the ~2% parameter difference between `9.9892 / 2.6723` and Rust's `9.7558 / 2.6275` reflects the well-known extract/discretization difference between Aguirregabiria & Mira's `data1234.csv` and Rust's raw binary files):

| Estimator / Reference | $RC$ | $\theta_1$ | Cond. Expected Fisher SE ($RC$ / $\theta_1$) | Observed Hessian SE ($RC$ / $\theta_1$) | BHHH (OPG) SE ($RC$ / $\theta_1$) | Log-Likelihood |
|---|---:|---:|---:|---:|---:|---:|
| **NFXP MLE (`data1234.csv`, $\beta=0.9999$)** | `9.989225` | `2.672324` | `0.921` / `0.463` | `0.942` / `0.478` | `1.239` / `0.607` | `-298.961330` |
| **Rust (1987) Table IX (Groups 1–4, $\beta=0.9999$)** | `9.7558` | `2.6275` | — | — | `1.227` / `0.618` | — |
| **Hotz-Miller (1993) 2-Step CCP** (quad. logit 1st stage) | `10.480166` | `3.362881` | — *(not computed)* | — | — | `-298.492794` *(pseudo-LL)* |

*Why Hotz-Miller pseudo-LL (`-298.49`) exceeds NFXP LL (`-298.96`):* The 2-step CCP pseudo-likelihood plugs in unconstrained 3-parameter quadratic-logit first-stage CCPs rather than enforcing the Bellman fixed-point constraint across all 90 states. The extra first-stage flexibility improves in-sample pseudo-fit over the 2-parameter structural Bellman model, so the two log-likelihoods are not nested on the same parameter space.

---

## 3. Benchmarks & Parity Class A Verification (Apple M5 Max)

Timings are medians on **Apple M5 Max** across `35` interleaved forward/reverse timed trials (`8` warmup) for all three native binaries (`CNTVCT_EL0` / `CNTFRQ_EL0` for compute-only; `time.perf_counter()` for process wall-clock) and `5` timed trials (both compute-only and `5` separate end-to-end subprocess trials) for the independent dense Python/SciPy oracle (`baselines/python/rust_oracle.py`). All figures match [data/benchmark_results.json](data/benchmark_results.json) and `assets/rust_benchmark.png`.

> **Workload caveat on SciPy NFXP MLE:** All three native binaries run identical analytical Fisher scoring (`11` updates / `12` evals, `26` NK solves). The independent SciPy oracle uses `scipy.optimize.minimize(..., method="BFGS")` followed by a `scipy.optimize.root(..., method="hybr")` polish, executing **`623` dense NK solves** — so the MLE speedup vs SciPy reflects both algorithmic work (`623` vs `26` solves) and compiled vs interpreted execution. The **500-point joint likelihood grid** (`3,993` vs `3,992` solves) is the apples-to-apples solver throughput benchmark.

| Workload | Raw ARM64 NEON (`dist/rust_arm64`) | NEON-Intrinsics C (`rust_c_simd`) | Scalar-libm C (`rust_c`) | Independent Python SciPy Dense | vs NEON-C | vs Scalar-C | vs SciPy Dense |
|---|---:|---:|---:|---:|---:|---:|---:|
| **NFXP Full MLE** *(native: 26 NK; SciPy: 623 NK)* | **0.0498 ms** (`49.8 µs`) | 0.0503 ms (`50.3 µs`) | 0.0846 ms (`84.6 µs`) | 42.13 ms | **1.01×** | **1.70×** | **845×** |
| **Hotz-Miller 2-Step CCP** *(2nd stage only)* | **0.0036 ms** (`3.58 µs`) | 0.0040 ms (`4.04 µs`) | 0.0042 ms (`4.23 µs`) | 1.42 ms | **1.13×** | **1.18×** | **396×** |
| **500-Pt Joint LL Grid** *(cold start, 3,993 NK)* | **4.31 ms** (`116,104 grid-pts/s`) | 4.30 ms (`116,159 grid-pts/s`) | 7.31 ms (`68,358 grid-pts/s`) | 202.76 ms (`2,466 grid-pts/s`) | **1.00×** | **1.70×** | **47.1×** |
| **End-to-End Wall-Clock** *(all 3 stages + I/O)* | **6.68 ms** | 6.66 ms | 9.74 ms | 424.08 ms *(5 trials)* | **1.00×** | **1.46×** | **63.5×** |

### Numerical Parity Summary — **Parity Class A** *(dynamically classified)*

| Quantity | ARM64 NEON vs SciPy Dense (Max Abs / Max Rel) | ARM64 NEON vs NEON-C (Max Abs / Max Rel) | ARM64 NEON vs Scalar-C (Max Abs / Max Rel) |
|---|---|---|---|
| `mle_rc` | `1.95e-14` / `1.96e-15` | `1.78e-15` / `1.78e-16` | `1.78e-15` / `1.78e-16` |
| `mle_th1` | `9.77e-15` / `3.66e-15` | `7.55e-15` / `2.83e-15` | `1.78e-15` / `6.65e-16` |
| `mle_se_rc` / `mle_se_th1` | `3.66e-15` / `1.11e-15` | `2.00e-15` / `8.88e-16` | `1.89e-15` / `1.33e-15` |
| `mle_ll` | `5.68e-14` / `1.90e-16` | `5.68e-14` / `1.90e-16` | `5.68e-14` / `1.90e-16` |
| `EV[90]` (uncentered fixed point) | `4.55e-12` / `3.19e-15` | `1.82e-12` / `1.27e-15` | `6.82e-13` / `4.77e-16` |
| `P_rep[90]` ($P(\text{replace}\mid x)$) | `4.44e-16` / `1.97e-14` | `2.71e-16` / `6.83e-15` | `6.66e-16` / `7.81e-15` |
| `hm_rc` / `hm_ll` | `1.78e-15` / `0.00e+00` | `1.78e-15` / `5.68e-14` | `1.78e-15` / `0.00e+00` |
| `sweep_ll[500]` (all 500 grid points) | `3.58e-12` / `1.13e-14` | `1.02e-12` / `2.80e-15` | `2.44e-12` / `8.00e-15` |
| `sweep_ev0[500]` (all 500 grid points) | `2.48e-11` / `1.60e-14` | `4.77e-12` / `3.57e-15` | `1.93e-11` / `1.58e-14` |
| `sweep_nk_total` *(at $10^{-14}$ floor)* | `3,993` vs `3,992` | `3,993` vs `3,993` | `3,993` vs `3,994` |

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Census Field | Audited Value (Apple M5 Max, 35 Interleaved Trials, `CNTVCT_EL0`) |
|---|---|
| **`arm64_ms`** | **`4.3065 ms`** (`4.0897 ms` min; 500-Pt Joint LL Grid, `3,993` NK solves) |
| **`fair_c_ms`** | **`4.3044 ms`** (`4.1231 ms` min; `clang -O3 -mcpu=native` strict IEEE-754 `<arm_neon.h>`, `3,993` NK solves) |
| **`live_ratio`** | **`0.9995×`** (`1.000×` exact tie; NFXP MLE `1.009×`, Hotz-Miller `1.128×`) |
| **`prior_ratio`** | `1.0048×` (`1.00×`, prior Apple M5 laptop: `4.63 ms` vs `4.66 ms`) |
| **`handicap_fixed`** | **Symmetric (both sides):** ARM64 — replaced all 17 `eor.16b` non-zeroing stalls with `movi.2d #0`, removed 36 redundant `orr.16b` copy-backs in inline 4-wide `exp`/`log`, hoisted `cbz` out of Bellman pass-2 and invariants out of HM loop, converted 2-branch loops (`_inner_nk_loop`, `_sweep_lp`) to single-branch bottom-tested loops, adopted `fabd.2d` + indexed `fmla.2d`/`fmul.2d`; NEON-C — added `restrict` (`out_max_F`, `hdr`) and `static inline __attribute__((always_inline))` on `bellman_step_neon` (eliminating per-call 25-constant stack-spill prologue); both sides symmetrically scheduled off-critical-path $a_2 y_{i+2}$ before $a_1 y_{i+1}$ in Sherman-Morrison backward substitution (`-6%` wall-time on both sides) |
| **`c_ffast_math_check`** | **PASS — ZERO `-ffast-math`** (`clang -O3 -mcpu=native -Wall -Wextra -Werror ... -lm`; strict IEEE-754 verified) |
| **`verdict`** | **TIE (`1.000×` / `0.9995×`) — Parity Class A** (`EV` max rel `1.27e-15` vs NEON-C, `3.19e-15` vs SciPy; `scripts/verify.sh` 6/6 PASS) |

---

## 4. Verified Raw Machine-Code Disassembly (`otool -tvj dist/rust_arm64`)

Binary profile: `16,631` bytes total, `2,008` AArch64 instructions, **`513` 128-bit NEON SIMD `.2d`/`.16b` opcodes** (`692` total NEON/Q ops; `151` `fmla.2d`/`fmls.2d` fused multiply-adds; `0` `eor.16b` non-zeroing stalls), `nm -u` empty, valid `codesign -vvv`, and **zero** register-31 (`sp`/`xzr`) encoding defects across the entire disassembly (`tests/test_binary_hygiene.py`).

| Section | Virtual Address | Hex Word | AArch64 / NEON Instruction | Role |
|---|---:|---:|---|---|
| Entry (`_start`) | `0x100001000` | `a9bf7bfd` | `stp x29, x30, [sp, #-0x10]!` | Direct `LC_MAIN` entry (full-binary reg-31 verified) |
| Entry (`_start`) | `0x100001018` | `d2800090` | `mov x16, #0x4` | XNU `SYS_write` syscall number |
| Entry (`_start`) | `0x10000101c` | `d4001001` | `svc #0x80` | Direct XNU kernel trap (zero `libc`) |
| Timer | `0x1000013c8` | `d5033fdf` | `isb` | Pipeline barrier before timer read |
| Timer | `0x1000013cc` | `d53be05c` | `mrs x28, CNTVCT_EL0` | Fixed-frequency monotonic timer (`24 MHz`, ~41.7 ns/tick) |
| Zero Idiom | `0x100001528` | `6f00e410` | `movi.2d v16, #0000000000000000` | Zero-dependency Apple Silicon NEON zero idiom (zero `eor.16b`) |
| Bellman 4-Wide NEON | `0x100002344` | `6e69e55a` | `fcmge.2d v26, v10, v9` | Branchless `v0 >= v1` choice-prob mask |
| Bellman 4-Wide NEON | `0x10000234c` | `4e69f54e` | `fmax.2d v14, v10, v9` | Log-sum-exp stabilizer $m = \max(v_0, v_1)$ |
| Bellman 4-Wide NEON | `0x100002354` | `6ee9d540` | `fabd.2d v0, v10, v9` | Single-instruction $|v_0 - v_1|$ difference |
| Bellman 4-Wide NEON | `0x10000237c` | `4e618842` | `frintn.2d v2, v2` | Vectorized Cody-Waite `exp_2d` range reduction |
| Bellman 4-Wide NEON | `0x100002384` | `4ef2cc40` | `fmls.2d v0, v2, v18` | Interleaved 128-bit NEON FMA chain |
| Sherman-Morrison NK | `0x1000027bc` | `4fd712a4` | `fmla.2d v4, v21, v23[0]` | Off-critical-path $a_2 y_{i+2}$ scheduled before $a_1 y_{i+1}$ |
| Sherman-Morrison NK | `0x100002888` | `acc104e0` | `ldp q0, q1, [x7], #0x20` | Load interleaved `[y_i, h_i]`, `[y_{i+1}, h_{i+1}]` |
| Sherman-Morrison NK | `0x10000288c` | `4ec12802` | `trn1.2d v2, v0, v1` | De-interleave `[y_i, y_{i+1}]` |
| Sherman-Morrison NK | `0x100002890` | `4ec16803` | `trn2.2d v3, v0, v1` | De-interleave `[h_i, h_{i+1}]` |
| Sherman-Morrison NK | `0x100002894` | `4ee3ccc2` | `fmls.2d v2, v6, v3` | Exact rank-1 update $z = y - \alpha h$ |

---

## 5. Exact Reproduction

```bash
# 1. Verify pinned CSV & binary SHA-256 checksums and byte-identical rebuild (non-circular)
python3 data/build_dataset.py --check

# 2. Verify committed ARM64 binary reproducibility (zero compiler/libc/libm)
python3 silicon/build_rust.py --out /tmp/rust_arm64_check && cmp -s dist/rust_arm64 /tmp/rust_arm64_check
codesign -vvv dist/rust_arm64 && nm -u dist/rust_arm64

# 3. Compile both matched clang -O3 -mcpu=native C baselines (scalar-libm & NEON-intrinsics)
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/rust_c.c -lm -o baselines/c/rust_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/rust_c_simd.c -lm -o baselines/c/rust_c_simd

# 4. Run full 6-gate local verification suite (pinned manifest, repro, hygiene, parity+fuzz, ruff, cost guard)
./scripts/verify.sh

# 5. Re-run 4-way multi-trial benchmarks and regenerate data/benchmark_results.json & assets/rust_benchmark.png
uv run --with numpy --with scipy --with matplotlib python scripts/benchmark.py
```

---

## 6. Scope, Limitations & Where We Lose

- **Platform & ABI lock-in:** `dist/rust_arm64` emits raw macOS ARM64 Mach-O binaries with Apple XNU syscall numbers (`svc #0x80`). It does not run on x86_64 or Linux without a separate ELF/Linux-syscall emitter.
- **Model specialization & input bounds:** The $O(S)$ Banded Sherman-Morrison Newton-Kantorovich solver exploits the 3-diagonal upper-banded transition structure ($dx \in \{0,1,2+\}$) and single-state renewal reset ($x \to 0$) of Rust (1987) with linear maintenance cost $c(x) = 0.001\,\theta_1 x$. Binaries enforce even $S \in [4, 96]$, $K \le 1{,}000{,}000$, full payload length, finite/in-range header parameters, positive `p1_rf`, determinant/singularity guards, ordered NaN-safe convergence checks (`b.mi`/`b.pl`), and non-convergence exits (`exit 6–9`). Arbitrary dense transition matrices, multi-dimensional unobserved heterogeneity (Kasahara & Shimotsu / Arcidiacono & Miller EM), or dynamic games require general $O(S^3)$ LU/GMRES solvers.
- **Where a C/Rust compiler ties or wins:** Our **1.70×** lead over scalar-`libm` `clang -O3 -mcpu=native` (`rust_c`) disappears once `clang` is given the same hand-vectorized `<arm_neon.h>` SIMD `exp`/`log` and interleaved Sherman-Morrison (`rust_c_simd`, **1.00×** parity: `4.31 ms` vs `4.30 ms`). Against a multi-threaded SIMD C/Rust implementation using OpenMP/pthreads across all Apple Silicon performance cores on large parameter sweeps, a compiled parallel baseline would easily outperform this single-threaded kernel.
- **Timer quantization (`CNTVCT_EL0`):** `CNTVCT_EL0` is a fixed-frequency monotonic counter, **not** a CPU cycle counter. Under macOS 15+ on Apple Silicon, XNU exposes `CNTFRQ_EL0 = 24 MHz` (`~41.7 ns/tick`) to binaries targeting macOS 14.0 (`dist/rust_arm64`) and `1,000 MHz` to native SDK binaries (`rust_c`, `rust_c_simd`), scaling `CNTVCT_EL0` proportionally so `ticks / cntfrq_el0` measures identical wall seconds. At `24 MHz`, the `3.58 µs` Hotz-Miller 2nd-stage timing spans only `~86` timer ticks (`~1.2%` quantization per run).
- **Single-machine timing & econometric scope:** All timings were measured on a single **Apple M5 Max**; ratios can shift modestly across Apple Silicon generations (M1–M5). Reported binary SEs are conditional expected Fisher information SEs (Observed Hessian and BHHH SEs are reported separately in Section 2); Hotz-Miller 2-step SEs and first-stage estimation cost are not included in the inner HM kernel; and two observed transitions (`dx = 4, 24`) are pooled into the `2+` transition bin.

---

## References

- Rust, J. (1987). *Optimal Replacement of GMC Bus Engines: An Empirical Model of Harold Zurcher*. Econometrica, 55(5), 999–1033.
- Hotz, V. J., & Miller, R. A. (1993). *Conditional Choice Probabilities and the Estimation of Dynamic Models*. Review of Economic Studies, 60(3), 497–529.
- Aguirregabiria, V., & Mira, P. (2010). *Dynamic Discrete Choice Structural Models: A Survey*. Journal of Econometrics, 156(1), 38–67.
- Iskhakov, F., Lee, J., Rust, J., Schjerning, B., & Seo, K. (2016). *Comment on "Constrained Optimization Approaches to Estimation of Structural Models"*. Econometrica, 84(1), 365–370.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (rust-silicon):** **No for general production (`1.00×` / `0.9995×`, statistical tie vs matched NEON-C / LLVM on Apple M5 Max) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Exact tie (`0.9995×`) vs matched strict IEEE-754 NEON-C on the 500-pt grid & `1.01×` on NFXP MLE (`1.13×` Hotz-Miller) in 16.2 KiB; the `47.1×–845×` win over SciPy is banded/Newton-Kantorovich + NEON `exp`/`log`, equally attainable in Rust/C. Virtually all of the speedup over scalar C (`1.70×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,631 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Rust (1987) 500-Pt Joint LL Grid + NFXP MLE (HM: 1.13×)`) | **`4.31 ms`** (`1.00×`) | `4.30 ms` (**`1.000×`** / `0.9995×`) | `7.31 ms` (`1.70×`) | 202.76 ms (`47.1×` vs SciPy dense; `845×` NFXP MLE) |
| **Binary Footprint & Imports** | **`16,631 B`**, `692` NEON/Q ops (`513` `.2d`/`.16b`), **`0` libc/libm imports** | `34,280 B` (`clang`/LLVM; same backend as `rustc`) | `34,296 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT — see [LICENSE](LICENSE).
