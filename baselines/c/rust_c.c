/*
 * Matched-algorithm clang -O3 -mcpu=native C99 baseline (scalar libm exp/log)
 * for Rust (1987) NFXP & Hotz-Miller (1993) 2-Step CCP.
 *
 * Implements the same econometric algorithm, binary input/output format, convergence
 * tolerances, input/numerical guards, and hardware monotonic timer (cntvct_el0 / cntfrq_el0)
 * as dist/rust_arm64, calling standard C libm exp()/log() (paired with rust_c_simd.c for
 * a controlled hand-vectorized <arm_neon.h> SIMD math baseline):
 *   1. Centered Bellman contraction T(e) with single-exp log-sum-exp max(v0,v1)+log(1+exp(-|v0-v1|))
 *   2. Exact O(S) Banded Sherman-Morrison Newton-Kantorovich linear solver
 *   3. Full NFXP MLE via Analytical IFT Fisher Scoring (+ conditional expected Fisher SEs)
 *   4. Hotz-Miller (1993) 2-step finite-dependence CCP inversion (2nd stage) + 2x2 NR pseudo-MLE
 *   5. 500-point cold-start joint likelihood grid sweep
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN  0x5255535453494C31ULL
#define MAGIC_OUT 0x525553544F555431ULL
#define MIN_S 4
#define MAX_S 96
#define MAX_K 1000000ULL
#define DET_EPS 1e-30

typedef struct {
    uint64_t magic;
    uint64_t S;
    uint64_t K;
    uint64_t n_obs;
    double beta;
    double cost_scale;
    double p0;
    double p1;
    double p2;
    double init_rc;
    double init_th1;
    double tol;
    uint64_t max_contr;
    uint64_t max_nk;
    uint64_t max_outer;
    uint64_t reserved;
} InputHeader;

typedef struct {
    uint64_t magic;
    uint64_t S;
    uint64_t K;
    uint64_t mle_outer_iters;
    uint64_t mle_nk_total;
    uint64_t sweep_nk_total;
    uint64_t ticks_mle;
    uint64_t ticks_hm;
    uint64_t ticks_sweep;
    uint64_t cntfrq_hz;
    double mle_rc;
    double mle_th1;
    double mle_se_rc;
    double mle_se_th1;
    double mle_ll;
    double hm_rc;
    double hm_th1;
    double hm_ll;
    double bellman_max_res;
    double hm_fd_max_err;
} OutputHeader;

static inline uint64_t read_cntvct(void) {
    uint64_t val;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(val));
    return val;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t val;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(val));
    return val;
}

static inline void pmul(
    const double *restrict src,
    double *restrict dst,
    int S,
    double p0,
    double p1,
    double p2
) {
    for (int i = 0; i < S - 2; ++i) {
        dst[i] = p0 * src[i] + p1 * src[i + 1] + p2 * src[i + 2];
    }
    dst[S - 2] = p0 * src[S - 2] + (p1 + p2) * src[S - 1];
    dst[S - 1] = src[S - 1];
}

static double bellman_step(
    double RC,
    double beta,
    double p0,
    double p1,
    double p2,
    int S,
    int update_e,
    const double *restrict c_vec,
    double *restrict e,
    double *restrict W,
    double *restrict q0,
    double *restrict q1,
    double *restrict F,
    double *restrict tmp,
    double *out_max_F
) {
    const double v1 = -RC;
    if (update_e) {
        for (int i = 0; i < S; ++i) {
            double v0 = beta * e[i] - c_vec[i];
            double m = (v0 > v1) ? v0 : v1;
            double d = fabs(v0 - v1);
            W[i] = m + log(1.0 + exp(-d));
        }
    } else {
        for (int i = 0; i < S; ++i) {
            double v0 = beta * e[i] - c_vec[i];
            double m = (v0 > v1) ? v0 : v1;
            double d = fabs(v0 - v1);
            double em = exp(-d);
            double den = 1.0 + em;
            double inv = 1.0 / den;
            W[i] = m + log(den);
            if (v0 >= v1) {
                q0[i] = inv;
                q1[i] = em * inv;
            } else {
                q0[i] = em * inv;
                q1[i] = inv;
            }
        }
    }

    pmul(W, tmp, S, p0, p1, p2);
    double pw0 = tmp[0];
    double max_F = 0.0;
    for (int i = 0; i < S; ++i) {
        double te = tmp[i] - pw0;
        double fi = e[i] - te;
        F[i] = fi;
        double af = fabs(fi);
        if (isnan(af) || af > max_F) max_F = af;
        if (update_e) e[i] = te;
    }
    if (update_e) e[0] = 0.0;
    *out_max_F = max_F;
    return pw0;
}

static int solve_j_sm(
    const double *restrict rhs,
    const double *restrict q0,
    double *restrict out_z,
    int S,
    double beta,
    double p0,
    double p1,
    double p2
) {
    double y[MAX_S], h[MAX_S];
    double bp0 = beta * p0;
    double bp1 = beta * p1;
    double bp2 = beta * p2;

    double d = 1.0 - beta * q0[S - 1];
    if (!isfinite(d) || fabs(d) <= DET_EPS) return 8;
    y[S - 1] = rhs[S - 1] / d;
    h[S - 1] = 1.0 / d;

    d = 1.0 - bp0 * q0[S - 2];
    if (!isfinite(d) || fabs(d) <= DET_EPS) return 8;
    double a1 = (bp1 + bp2) * q0[S - 1];
    y[S - 2] = (rhs[S - 2] + a1 * y[S - 1]) / d;
    h[S - 2] = (1.0 + a1 * h[S - 1]) / d;

    for (int i = S - 3; i >= 0; --i) {
        d = 1.0 - bp0 * q0[i];
        if (!isfinite(d) || fabs(d) <= DET_EPS) return 8;
        a1 = bp1 * q0[i + 1];
        double a2 = bp2 * q0[i + 2];
        y[i] = (rhs[i] + a1 * y[i + 1] + a2 * y[i + 2]) / d;
        h[i] = (1.0 + a1 * h[i + 1] + a2 * h[i + 2]) / d;
    }

    double ry = bp0 * q0[0] * y[0] + bp1 * q0[1] * y[1] + bp2 * q0[2] * y[2];
    double rh = bp0 * q0[0] * h[0] + bp1 * q0[1] * h[1] + bp2 * q0[2] * h[2];
    double sm_den = 1.0 + rh;
    if (!isfinite(sm_den) || fabs(sm_den) <= DET_EPS) return 8;
    double alpha = ry / sm_den;
    if (!isfinite(alpha)) return 8;
    for (int i = 0; i < S; ++i) {
        out_z[i] = y[i] - alpha * h[i];
    }
    return 0;
}

typedef struct {
    double ll;
    double ev0;
    double pw0;
    uint64_t nk_used;
    int status;
} InnerResult;

static InnerResult solve_nfxp_inner(
    double RC,
    double th1,
    int n_contr,
    int cold_start,
    const InputHeader *hdr,
    const double *restrict n0,
    const double *restrict n1,
    const double *restrict x_vec,
    double *restrict e,
    double *restrict c_vec,
    double *restrict W,
    double *restrict q0,
    double *restrict q1,
    double *restrict F,
    double *restrict z,
    double *restrict tmp
) {
    InnerResult res;
    memset(&res, 0, sizeof(res));
    int S = (int)hdr->S;
    double beta = hdr->beta;
    double p0 = hdr->p0, p1 = hdr->p1, p2 = hdr->p2;
    double tol = hdr->tol;
    double scale = hdr->cost_scale * th1;

    for (int i = 0; i < S; ++i) c_vec[i] = scale * x_vec[i];
    if (cold_start) {
        for (int i = 0; i < S; ++i) e[i] = 0.0;
    }

    double max_F = 0.0;
    for (int it = 0; it < n_contr; ++it) {
        bellman_step(RC, beta, p0, p1, p2, S, 1, c_vec, e, W, q0, q1, F, tmp, &max_F);
        if (max_F < tol) break;
    }

    uint64_t nk_used = 0;
    for (uint64_t nk = 0; nk < hdr->max_nk; ++nk) {
        bellman_step(RC, beta, p0, p1, p2, S, 0, c_vec, e, W, q0, q1, F, tmp, &max_F);
        if (max_F < tol) break;
        int st = solve_j_sm(F, q0, z, S, beta, p0, p1, p2);
        if (st != 0) {
            res.status = st;
            return res;
        }
        for (int i = 0; i < S; ++i) e[i] -= z[i];
        e[0] = 0.0;
        nk_used = nk + 1;
    }

    double pw0 = bellman_step(RC, beta, p0, p1, p2, S, 0, c_vec, e, W, q0, q1, F, tmp, &max_F);
    if (!(max_F < tol)) {
        res.status = 9;
        return res;
    }
    double ll = 0.0;
    for (int i = 0; i < S; ++i) {
        double v0 = beta * e[i] - c_vec[i];
        double v1 = -RC;
        ll += n0[i] * (v0 - W[i]) + n1[i] * (v1 - W[i]);
    }
    double ev0 = pw0 / (1.0 - beta);
    if (!isfinite(ll) || !isfinite(ev0)) {
        res.status = 8;
        return res;
    }
    res.ll = ll;
    res.ev0 = ev0;
    res.pw0 = pw0;
    res.nk_used = nk_used;
    res.status = 0;
    return res;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: rust_c <input.bin> <output.bin>\n");
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open input");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(InputHeader)) {
        close(fd);
        return 2;
    }
    void *in_map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (in_map == MAP_FAILED) return 2;

    const InputHeader *hdr = (const InputHeader *)in_map;
    if (
        hdr->magic != MAGIC_IN
        || hdr->S < MIN_S
        || hdr->S > MAX_S
        || (hdr->S & 1ULL) != 0
        || hdr->K > MAX_K
        || hdr->max_outer == 0
        || !isfinite(hdr->beta) || hdr->beta < 0.0 || hdr->beta >= 1.0
        || !isfinite(hdr->tol) || hdr->tol <= 0.0
        || !isfinite(hdr->cost_scale)
        || !isfinite(hdr->p0) || hdr->p0 < 0.0
        || !isfinite(hdr->p1) || hdr->p1 < 0.0
        || !isfinite(hdr->p2) || hdr->p2 < 0.0
        || !isfinite(hdr->init_rc)
        || !isfinite(hdr->init_th1)
    ) {
        munmap(in_map, (size_t)st.st_size);
        return 6;
    }

    uint64_t req_bytes = 128ULL + 8ULL * (3ULL * hdr->S + 2ULL * hdr->K);
    if ((uint64_t)st.st_size < req_bytes) {
        munmap(in_map, (size_t)st.st_size);
        return 7;
    }

    int S = (int)hdr->S;
    int K = (int)hdr->K;
    const double *in_base = (const double *)((const uint8_t *)in_map + 128);
    const double *n0 = in_base;
    const double *n1 = n0 + S;
    const double *p1_rf = n1 + S;
    const double *sweep_rc = p1_rf + S;
    const double *sweep_th1 = sweep_rc + K;

    for (int i = 0; i < S; ++i) {
        if (!isfinite(p1_rf[i]) || !(p1_rf[i] > 0.0) || !(p1_rf[i] <= 1.0)) {
            munmap(in_map, (size_t)st.st_size);
            return 6;
        }
    }

    size_t out_bytes = sizeof(OutputHeader) + (size_t)(3 * S + 2 * K) * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    if (!out_buf) {
        munmap(in_map, (size_t)st.st_size);
        return 3;
    }

    OutputHeader *ohdr = (OutputHeader *)out_buf;
    double *out_ev = (double *)(out_buf + sizeof(OutputHeader));
    double *out_prep = out_ev + S;
    double *out_dev_hm = out_prep + S;
    double *out_sweep_ll = out_dev_hm + S;
    double *out_sweep_ev0 = out_sweep_ll + K;

    ohdr->magic = MAGIC_OUT;
    ohdr->S = (uint64_t)S;
    ohdr->K = (uint64_t)K;
    ohdr->cntfrq_hz = read_cntfrq();

    double x_vec[MAX_S], e[MAX_S], c_vec[MAX_S], W[MAX_S], q0[MAX_S], q1[MAX_S];
    double F[MAX_S], z[MAX_S], tmp[MAX_S], tmp2[MAX_S], de_rc[MAX_S], de_th[MAX_S];
    for (int i = 0; i < S; ++i) x_vec[i] = (double)i;

    /* Stage 1: Full NFXP MLE via Analytical IFT Fisher Scoring */
    uint64_t t0 = read_cntvct();
    double RC = hdr->init_rc;
    double th1 = hdr->init_th1;
    uint64_t outer_iters = 0;
    uint64_t mle_nk_total = 0;
    double mle_ll = 0.0, mle_ev0 = 0.0, se_rc = 0.0, se_th1 = 0.0;
    int mle_converged = 0;

    for (uint64_t outer = 0; outer < hdr->max_outer; ++outer) {
        int nc = (outer == 0) ? (int)hdr->max_contr : 4;
        int cs = (outer == 0) ? 1 : 0;
        InnerResult r = solve_nfxp_inner(
            RC, th1, nc, cs, hdr, n0, n1, x_vec, e, c_vec, W, q0, q1, F, z, tmp
        );
        if (r.status != 0) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return r.status;
        }
        mle_nk_total += r.nk_used;
        mle_ll = r.ll;
        mle_ev0 = r.ev0;

        for (int i = 0; i < S; ++i) tmp2[i] = -q1[i];
        pmul(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
        for (int i = 0; i < S; ++i) F[i] = tmp[i] - tmp[0];
        if (solve_j_sm(F, q0, de_rc, S, hdr->beta, hdr->p0, hdr->p1, hdr->p2) != 0) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }

        for (int i = 0; i < S; ++i) tmp2[i] = -hdr->cost_scale * x_vec[i] * q0[i];
        pmul(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
        for (int i = 0; i < S; ++i) F[i] = tmp[i] - tmp[0];
        if (solve_j_sm(F, q0, de_th, S, hdr->beta, hdr->p0, hdr->p1, hdr->p2) != 0) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }

        double g1 = 0.0, g2 = 0.0, H11 = 0.0, H12 = 0.0, H22 = 0.0;
        for (int i = 0; i < S; ++i) {
            double d_rc = -1.0 - hdr->beta * de_rc[i];
            double d_th = hdr->cost_scale * x_vec[i] - hdr->beta * de_th[i];
            double sw = n1[i] * q0[i] - n0[i] * q1[i];
            g1 += sw * d_rc;
            g2 += sw * d_th;
            double iw = (n0[i] + n1[i]) * q0[i] * q1[i];
            H11 += iw * d_rc * d_rc;
            H12 += iw * d_rc * d_th;
            H22 += iw * d_th * d_th;
        }
        double det = H11 * H22 - H12 * H12;
        if (!isfinite(det) || !(det > DET_EPS) || !isfinite(H11) || !(H11 > 0.0) || !isfinite(H22) || !(H22 > 0.0)) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }
        double dRC = (H22 * g1 - H12 * g2) / det;
        double dth = (H11 * g2 - H12 * g1) / det;
        if (!isfinite(dRC) || !isfinite(dth)) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }
        se_rc = sqrt(H22 / det);
        se_th1 = sqrt(H11 / det);
        outer_iters = outer;
        double max_step = fmax(fabs(dRC), fabs(dth));
        double max_grad = fmax(fabs(g1), fabs(g2));
        if (max_step < 1e-13 && max_grad < 1e-11) {
            mle_converged = 1;
            break;
        }
        if (outer + 1 < hdr->max_outer) {
            RC += dRC;
            th1 += dth;
        }
    }
    if (!mle_converged) {
        free(out_buf);
        munmap(in_map, (size_t)st.st_size);
        return 9;
    }

    uint64_t t1 = read_cntvct();
    ohdr->ticks_mle = t1 - t0;
    ohdr->mle_outer_iters = outer_iters;
    ohdr->mle_nk_total = mle_nk_total;
    ohdr->mle_rc = RC;
    ohdr->mle_th1 = th1;
    ohdr->mle_se_rc = se_rc;
    ohdr->mle_se_th1 = se_th1;
    ohdr->mle_ll = mle_ll;

    for (int i = 0; i < S; ++i) {
        out_ev[i] = mle_ev0 + e[i];
        out_prep[i] = q1[i];
    }

    /* Uncentered Bellman residual check */
    double v1_u = -RC + hdr->beta * out_ev[0];
    for (int i = 0; i < S; ++i) {
        double v0_u = -c_vec[i] + hdr->beta * out_ev[i];
        double m = (v0_u > v1_u) ? v0_u : v1_u;
        tmp2[i] = m + log(1.0 + exp(-fabs(v0_u - v1_u)));
    }
    pmul(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
    double bres = 0.0;
    for (int i = 0; i < S; ++i) {
        double d = fabs(out_ev[i] - tmp[i]);
        if (isnan(d) || d > bres) bres = d;
    }
    ohdr->bellman_max_res = bres;

    /* Stage 2: Hotz-Miller (1993) 2-Step Finite-Dependence CCP (2nd Stage) */
    uint64_t t2 = read_cntvct();
    for (int i = 0; i < S; ++i) tmp2[i] = -log(p1_rf[i]);
    pmul(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
    for (int i = 0; i < S; ++i) out_dev_hm[i] = tmp[i] - tmp[0];

    double hm_rc = hdr->init_rc;
    double hm_th1 = hdr->init_th1;
    double hm_ll = 0.0;
    int hm_converged = 0;
    for (int it = 0; it < 25; ++it) {
        double ll_v = 0.0, g1 = 0.0, g2 = 0.0, H11 = 0.0, H12 = 0.0, H22 = 0.0;
        for (int i = 0; i < S; ++i) {
            double z2 = hdr->cost_scale * x_vec[i];
            double diff = -hm_rc + hm_th1 * z2 - hdr->beta * out_dev_hm[i];
            double md = (diff > 0.0) ? diff : 0.0;
            double e0 = exp(-md);
            double e1 = exp(diff - md);
            double den = e0 + e1;
            double lse = md + log(den);
            double q0h = e0 / den;
            double q1h = e1 / den;
            ll_v += n1[i] * (diff - lse) + n0[i] * (-lse);
            double sw = n1[i] * q0h - n0[i] * q1h;
            g1 -= sw;
            g2 += sw * z2;
            double iw = (n0[i] + n1[i]) * q0h * q1h;
            H11 += iw;
            H12 -= iw * z2;
            H22 += iw * z2 * z2;
        }
        if (!isfinite(ll_v)) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }
        hm_ll = ll_v;
        double det = H11 * H22 - H12 * H12;
        if (!isfinite(det) || !(det > DET_EPS)) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }
        double dRC = (H22 * g1 - H12 * g2) / det;
        double dth = (H11 * g2 - H12 * g1) / det;
        if (!isfinite(dRC) || !isfinite(dth)) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }
        hm_rc += dRC;
        hm_th1 += dth;
        if (fmax(fabs(dRC), fabs(dth)) < 1e-13) {
            hm_converged = 1;
            break;
        }
    }
    if (!hm_converged) {
        free(out_buf);
        munmap(in_map, (size_t)st.st_size);
        return 9;
    }
    ohdr->hm_rc = hm_rc;
    ohdr->hm_th1 = hm_th1;
    ohdr->hm_ll = hm_ll;

    for (int i = 0; i < S; ++i) {
        if (!isfinite(out_prep[i]) || !(out_prep[i] > 0.0)) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }
        tmp2[i] = -log(out_prep[i]);
    }
    pmul(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
    double hm_fd = 0.0;
    for (int i = 0; i < S; ++i) {
        double d = fabs(e[i] - (tmp[i] - tmp[0]));
        if (isnan(d) || d > hm_fd) hm_fd = d;
    }
    ohdr->hm_fd_max_err = hm_fd;
    uint64_t t3 = read_cntvct();
    ohdr->ticks_hm = t3 - t2;

    /* Stage 3: 500-Point Cold-Start Joint Likelihood Grid Sweep */
    uint64_t t4 = read_cntvct();
    uint64_t sweep_nk_total = 0;
    for (int k = 0; k < K; ++k) {
        InnerResult rk = solve_nfxp_inner(
            sweep_rc[k], sweep_th1[k], 12, 1, hdr, n0, n1, x_vec, e, c_vec, W, q0, q1, F, z, tmp
        );
        if (rk.status != 0) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return rk.status;
        }
        sweep_nk_total += rk.nk_used;
        out_sweep_ll[k] = rk.ll;
        out_sweep_ev0[k] = rk.ev0;
    }
    uint64_t t5 = read_cntvct();
    ohdr->ticks_sweep = t5 - t4;
    ohdr->sweep_nk_total = sweep_nk_total;

    int ofd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) {
        perror("open output");
        free(out_buf);
        munmap(in_map, (size_t)st.st_size);
        return 4;
    }
    size_t written = 0;
    while (written < out_bytes) {
        ssize_t n = write(ofd, out_buf + written, out_bytes - written);
        if (n <= 0) {
            close(ofd);
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 5;
        }
        written += (size_t)n;
    }
    close(ofd);

    double freq = (double)ohdr->cntfrq_hz;
    printf(
        "rust_c:\n"
        "  mle_rc=%.17g\n"
        "  mle_th1=%.17g\n"
        "  mle_se_rc=%.17g\n"
        "  mle_se_th1=%.17g\n"
        "  mle_ll=%.17g\n"
        "  hm_rc=%.17g\n"
        "  hm_th1=%.17g\n"
        "  hm_ll=%.17g\n"
        "  bellman_max_res=%.17g\n"
        "  hm_fd_max_err=%.17g\n"
        "  compute_ms_mle=%.17g\n"
        "  compute_ms_hm=%.17g\n"
        "  compute_ms_sweep=%.17g\n"
        "  sweep_nk_total=%llu\n"
        "  cntfrq_hz=%llu\n",
        ohdr->mle_rc,
        ohdr->mle_th1,
        ohdr->mle_se_rc,
        ohdr->mle_se_th1,
        ohdr->mle_ll,
        ohdr->hm_rc,
        ohdr->hm_th1,
        ohdr->hm_ll,
        ohdr->bellman_max_res,
        ohdr->hm_fd_max_err,
        (double)ohdr->ticks_mle * 1000.0 / freq,
        (double)ohdr->ticks_hm * 1000.0 / freq,
        (double)ohdr->ticks_sweep * 1000.0 / freq,
        (unsigned long long)ohdr->sweep_nk_total,
        (unsigned long long)ohdr->cntfrq_hz
    );

    free(out_buf);
    munmap(in_map, (size_t)st.st_size);
    return 0;
}
