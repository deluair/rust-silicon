/*
 * Hand-vectorized ARM64 NEON intrinsics (<arm_neon.h>) clang -O3 -mcpu=native C99 baseline
 * for Rust (1987) NFXP & Hotz-Miller (1993) 2-Step CCP.
 *
 * Implements the EXACT same 128-bit NEON FP64 SIMD exp_2d / log_2d polynomials,
 * 4-wide (2x float64x2_t) Bellman operator, NEON pmul, and NEON interleaved [y_i, h_i]
 * Banded Sherman-Morrison solver as dist/rust_arm64 — providing a controlled SIMD-C
 * comparison alongside scalar-libm rust_c.c so raw machine-code vs compiler SIMD codegen
 * can be measured directly.
 */

#include <arm_neon.h>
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

/* Vectorized 128-bit NEON FP64 exp(x), matching silicon/build_rust.py (_exp_2d).
 * Valid domain: x in (-708.0, 708.0], max rel err < 5e-16; flushes x <= -708.0 to 0.0.
 */
static inline float64x2_t neon_exp_2d(float64x2_t x) {
    const float64x2_t v_lo = vdupq_n_f64(-708.0);
    const float64x2_t v_hi = vdupq_n_f64(708.0);
    const float64x2_t v_inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t v_ln2_hi = vdupq_n_f64(0.693147180369123816490);
    const float64x2_t v_ln2_lo = vdupq_n_f64(1.90821492927058770002e-10);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const int64x2_t v_bias = vdupq_n_s64(1023);

    uint64x2_t mask = vcgtq_f64(x, v_lo);
    x = vmaxq_f64(x, v_lo);
    x = vminq_f64(x, v_hi);

    float64x2_t kf = vrndnq_f64(vmulq_f64(x, v_inv_ln2));
    float64x2_t r = vfmsq_f64(x, kf, v_ln2_hi);
    r = vfmsq_f64(r, kf, v_ln2_lo);

    float64x2_t p = vdupq_n_f64(1.0 / 479001600.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), r, p);
    p = vfmaq_f64(vdupq_n_f64(0.5), r, p);
    p = vfmaq_f64(v_one, r, p);
    p = vfmaq_f64(v_one, r, p);

    int64x2_t ki = vcvtnq_s64_f64(kf);
    int64x2_t scale_bits = vshlq_n_s64(vaddq_s64(ki, v_bias), 52);
    float64x2_t res = vmulq_f64(p, vreinterpretq_f64_s64(scale_bits));
    return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(res), mask));
}

/* Vectorized 128-bit NEON FP64 log(x), matching silicon/build_rust.py (_log_2d).
 * Valid domain: positive normal IEEE-754 doubles [2^-1022, 1e307], max rel err < 5e-16.
 */
static inline float64x2_t neon_log_2d(float64x2_t x) {
    const int64x2_t v_magic = vdupq_n_s64(0x00095F619980C433LL);
    const int64x2_t v_bias = vdupq_n_s64(1023);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const float64x2_t v_two = vdupq_n_f64(2.0);
    const float64x2_t v_ln2_hi = vdupq_n_f64(0.693147180369123816490);
    const float64x2_t v_ln2_lo = vdupq_n_f64(1.90821492927058770002e-10);

    int64x2_t xi = vreinterpretq_s64_f64(x);
    int64x2_t ki = vsubq_s64(vshrq_n_s64(vaddq_s64(xi, v_magic), 52), v_bias);
    float64x2_t m = vreinterpretq_f64_s64(vsubq_s64(xi, vshlq_n_s64(ki, 52)));

    float64x2_t t = vdivq_f64(vsubq_f64(m, v_one), vaddq_f64(m, v_one));
    float64x2_t s = vmulq_f64(t, t);

    float64x2_t p = vdupq_n_f64(1.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), s, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), s, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), s, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), s, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), s, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), s, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), s, p);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), s, p);
    p = vfmaq_f64(v_one, s, p);

    float64x2_t lnm = vmulq_f64(vmulq_f64(t, v_two), p);
    float64x2_t kf = vcvtq_f64_s64(ki);
    lnm = vfmaq_f64(lnm, kf, v_ln2_lo);
    lnm = vfmaq_f64(lnm, kf, v_ln2_hi);
    return lnm;
}

static inline void pmul_neon(
    const double *restrict src,
    double *restrict dst,
    int S,
    double p0,
    double p1,
    double p2
) {
    float64x2_t vp0 = vdupq_n_f64(p0);
    float64x2_t vp1 = vdupq_n_f64(p1);
    float64x2_t vp2 = vdupq_n_f64(p2);
    for (int i = 0; i < S - 2; i += 2) {
        float64x2_t a = vld1q_f64(src + i);
        float64x2_t b = vld1q_f64(src + i + 1);
        float64x2_t c = vld1q_f64(src + i + 2);
        float64x2_t r = vmulq_f64(vp0, a);
        r = vfmaq_f64(r, vp1, b);
        r = vfmaq_f64(r, vp2, c);
        vst1q_f64(dst + i, r);
    }
    dst[S - 2] = p0 * src[S - 2] + (p1 + p2) * src[S - 1];
    dst[S - 1] = src[S - 1];
}

static inline __attribute__((always_inline)) double bellman_step_neon(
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
    double *restrict out_max_F
) {
    float64x2_t v_beta = vdupq_n_f64(beta);
    float64x2_t v_v1 = vdupq_n_f64(-RC);
    float64x2_t v_one = vdupq_n_f64(1.0);

    if (update_e) {
        int i = 0;
        for (; i + 3 < S; i += 4) {
            float64x2_t v0a = vsubq_f64(vmulq_f64(v_beta, vld1q_f64(e + i)), vld1q_f64(c_vec + i));
            float64x2_t v0b = vsubq_f64(vmulq_f64(v_beta, vld1q_f64(e + i + 2)), vld1q_f64(c_vec + i + 2));
            float64x2_t ma = vmaxq_f64(v0a, v_v1);
            float64x2_t mb = vmaxq_f64(v0b, v_v1);
            float64x2_t da = vnegq_f64(vabsq_f64(vsubq_f64(v0a, v_v1)));
            float64x2_t db = vnegq_f64(vabsq_f64(vsubq_f64(v0b, v_v1)));
            float64x2_t ema = neon_exp_2d(da);
            float64x2_t emb = neon_exp_2d(db);
            float64x2_t wa = vaddq_f64(ma, neon_log_2d(vaddq_f64(v_one, ema)));
            float64x2_t wb = vaddq_f64(mb, neon_log_2d(vaddq_f64(v_one, emb)));
            vst1q_f64(W + i, wa);
            vst1q_f64(W + i + 2, wb);
        }
        if (i < S) {
            float64x2_t v0 = vsubq_f64(vmulq_f64(v_beta, vld1q_f64(e + i)), vld1q_f64(c_vec + i));
            float64x2_t m = vmaxq_f64(v0, v_v1);
            float64x2_t d = vnegq_f64(vabsq_f64(vsubq_f64(v0, v_v1)));
            float64x2_t w = vaddq_f64(m, neon_log_2d(vaddq_f64(v_one, neon_exp_2d(d))));
            vst1q_f64(W + i, w);
        }
    } else {
        int i = 0;
        for (; i + 3 < S; i += 4) {
            float64x2_t v0a = vsubq_f64(vmulq_f64(v_beta, vld1q_f64(e + i)), vld1q_f64(c_vec + i));
            float64x2_t v0b = vsubq_f64(vmulq_f64(v_beta, vld1q_f64(e + i + 2)), vld1q_f64(c_vec + i + 2));
            uint64x2_t mska = vcgeq_f64(v0a, v_v1);
            uint64x2_t mskb = vcgeq_f64(v0b, v_v1);
            float64x2_t ma = vmaxq_f64(v0a, v_v1);
            float64x2_t mb = vmaxq_f64(v0b, v_v1);
            float64x2_t ema = neon_exp_2d(vnegq_f64(vabsq_f64(vsubq_f64(v0a, v_v1))));
            float64x2_t emb = neon_exp_2d(vnegq_f64(vabsq_f64(vsubq_f64(v0b, v_v1))));
            float64x2_t dena = vaddq_f64(v_one, ema);
            float64x2_t denb = vaddq_f64(v_one, emb);
            float64x2_t qhia = vdivq_f64(v_one, dena);
            float64x2_t qhib = vdivq_f64(v_one, denb);
            float64x2_t qloa = vmulq_f64(ema, qhia);
            float64x2_t qlob = vmulq_f64(emb, qhib);
            vst1q_f64(q0 + i, vbslq_f64(mska, qhia, qloa));
            vst1q_f64(q0 + i + 2, vbslq_f64(mskb, qhib, qlob));
            vst1q_f64(q1 + i, vbslq_f64(mska, qloa, qhia));
            vst1q_f64(q1 + i + 2, vbslq_f64(mskb, qlob, qhib));
            vst1q_f64(W + i, vaddq_f64(ma, neon_log_2d(dena)));
            vst1q_f64(W + i + 2, vaddq_f64(mb, neon_log_2d(denb)));
        }
        if (i < S) {
            float64x2_t v0 = vsubq_f64(vmulq_f64(v_beta, vld1q_f64(e + i)), vld1q_f64(c_vec + i));
            uint64x2_t msk = vcgeq_f64(v0, v_v1);
            float64x2_t m = vmaxq_f64(v0, v_v1);
            float64x2_t em = neon_exp_2d(vnegq_f64(vabsq_f64(vsubq_f64(v0, v_v1))));
            float64x2_t den = vaddq_f64(v_one, em);
            float64x2_t qhi = vdivq_f64(v_one, den);
            float64x2_t qlo = vmulq_f64(em, qhi);
            vst1q_f64(q0 + i, vbslq_f64(msk, qhi, qlo));
            vst1q_f64(q1 + i, vbslq_f64(msk, qlo, qhi));
            vst1q_f64(W + i, vaddq_f64(m, neon_log_2d(den)));
        }
    }

    pmul_neon(W, tmp, S, p0, p1, p2);
    double pw0 = tmp[0];
    float64x2_t v_pw0 = vdupq_n_f64(pw0);
    float64x2_t v_max = vdupq_n_f64(0.0);
    for (int i = 0; i < S; i += 2) {
        float64x2_t te = vsubq_f64(vld1q_f64(tmp + i), v_pw0);
        float64x2_t ei = vld1q_f64(e + i);
        float64x2_t fi = vsubq_f64(ei, te);
        vst1q_f64(F + i, fi);
        v_max = vmaxq_f64(v_max, vabsq_f64(fi));
        if (update_e) vst1q_f64(e + i, te);
    }
    if (update_e) e[0] = 0.0;
    double m0 = vgetq_lane_f64(v_max, 0);
    double m1 = vgetq_lane_f64(v_max, 1);
    *out_max_F = (isnan(m0) || isnan(m1)) ? NAN : ((m0 > m1) ? m0 : m1);
    return pw0;
}

static int solve_j_sm_neon(
    const double *restrict rhs,
    const double *restrict q0,
    double *restrict out_z,
    int S,
    double beta,
    double p0,
    double p1,
    double p2
) {
    float64x2_t yh[MAX_S];
    double bp0 = beta * p0;
    double bp1 = beta * p1;
    double bp2 = beta * p2;

    double d = 1.0 - beta * q0[S - 1];
    if (!isfinite(d) || fabs(d) <= DET_EPS) return 8;
    float64x2_t r_last = {rhs[S - 1], 1.0};
    yh[S - 1] = vdivq_f64(r_last, vdupq_n_f64(d));

    d = 1.0 - bp0 * q0[S - 2];
    if (!isfinite(d) || fabs(d) <= DET_EPS) return 8;
    double a1 = (bp1 + bp2) * q0[S - 1];
    float64x2_t r_m2 = {rhs[S - 2], 1.0};
    yh[S - 2] = vdivq_f64(vfmaq_f64(r_m2, vdupq_n_f64(a1), yh[S - 1]), vdupq_n_f64(d));

    for (int i = S - 3; i >= 0; --i) {
        d = 1.0 - bp0 * q0[i];
        if (!isfinite(d) || fabs(d) <= DET_EPS) return 8;
        float64x2_t va1 = vdupq_n_f64(bp1 * q0[i + 1]);
        float64x2_t va2 = vdupq_n_f64(bp2 * q0[i + 2]);
        float64x2_t r_i = {rhs[i], 1.0};
        r_i = vfmaq_f64(r_i, va2, yh[i + 2]);
        r_i = vfmaq_f64(r_i, va1, yh[i + 1]);
        yh[i] = vdivq_f64(r_i, vdupq_n_f64(d));
    }

    float64x2_t dot = vmulq_f64(vdupq_n_f64(bp0 * q0[0]), yh[0]);
    dot = vfmaq_f64(dot, vdupq_n_f64(bp1 * q0[1]), yh[1]);
    dot = vfmaq_f64(dot, vdupq_n_f64(bp2 * q0[2]), yh[2]);
    double ry = vgetq_lane_f64(dot, 0);
    double rh = vgetq_lane_f64(dot, 1);
    double sm_den = 1.0 + rh;
    if (!isfinite(sm_den) || fabs(sm_den) <= DET_EPS) return 8;
    double alpha = ry / sm_den;
    if (!isfinite(alpha)) return 8;
    float64x2_t v_alpha = vdupq_n_f64(alpha);

    for (int i = 0; i < S; i += 2) {
        float64x2_t y_pair = vtrn1q_f64(yh[i], yh[i + 1]);
        float64x2_t h_pair = vtrn2q_f64(yh[i], yh[i + 1]);
        vst1q_f64(out_z + i, vfmsq_f64(y_pair, v_alpha, h_pair));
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

static InnerResult solve_nfxp_inner_neon(
    double RC,
    double th1,
    int n_contr,
    int cold_start,
    const InputHeader *restrict hdr,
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
    float64x2_t v_scale = vdupq_n_f64(hdr->cost_scale * th1);

    for (int i = 0; i < S; i += 2) {
        vst1q_f64(c_vec + i, vmulq_f64(v_scale, vld1q_f64(x_vec + i)));
    }
    if (cold_start) {
        float64x2_t v_zero = vdupq_n_f64(0.0);
        for (int i = 0; i < S; i += 2) vst1q_f64(e + i, v_zero);
    }

    double max_F = 0.0;
    for (int it = 0; it < n_contr; ++it) {
        bellman_step_neon(RC, beta, p0, p1, p2, S, 1, c_vec, e, W, q0, q1, F, tmp, &max_F);
        if (max_F < tol) break;
    }

    uint64_t nk_used = 0;
    for (uint64_t nk = 0; nk < hdr->max_nk; ++nk) {
        bellman_step_neon(RC, beta, p0, p1, p2, S, 0, c_vec, e, W, q0, q1, F, tmp, &max_F);
        if (max_F < tol) break;
        int st = solve_j_sm_neon(F, q0, z, S, beta, p0, p1, p2);
        if (st != 0) {
            res.status = st;
            return res;
        }
        for (int i = 0; i < S; i += 2) {
            vst1q_f64(e + i, vsubq_f64(vld1q_f64(e + i), vld1q_f64(z + i)));
        }
        e[0] = 0.0;
        nk_used = nk + 1;
    }

    double pw0 = bellman_step_neon(RC, beta, p0, p1, p2, S, 0, c_vec, e, W, q0, q1, F, tmp, &max_F);
    if (!(max_F < tol)) {
        res.status = 9;
        return res;
    }

    float64x2_t v_beta = vdupq_n_f64(beta);
    float64x2_t v_v1 = vdupq_n_f64(-RC);
    float64x2_t v_ll = vdupq_n_f64(0.0);
    for (int i = 0; i < S; i += 2) {
        float64x2_t ci = vld1q_f64(c_vec + i);
        float64x2_t ei = vld1q_f64(e + i);
        float64x2_t wi = vld1q_f64(W + i);
        float64x2_t v0 = vsubq_f64(vmulq_f64(v_beta, ei), ci);
        v_ll = vfmaq_f64(v_ll, vld1q_f64(n0 + i), vsubq_f64(v0, wi));
        v_ll = vfmaq_f64(v_ll, vld1q_f64(n1 + i), vsubq_f64(v_v1, wi));
    }
    double ll = vaddvq_f64(v_ll);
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
        fprintf(stderr, "usage: rust_c_simd <input.bin> <output.bin>\n");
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
        InnerResult r = solve_nfxp_inner_neon(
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

        for (int i = 0; i < S; i += 2) vst1q_f64(tmp2 + i, vnegq_f64(vld1q_f64(q1 + i)));
        pmul_neon(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
        float64x2_t t0v = vdupq_n_f64(tmp[0]);
        for (int i = 0; i < S; i += 2) vst1q_f64(F + i, vsubq_f64(vld1q_f64(tmp + i), t0v));
        if (solve_j_sm_neon(F, q0, de_rc, S, hdr->beta, hdr->p0, hdr->p1, hdr->p2) != 0) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }

        float64x2_t v_ncs = vdupq_n_f64(-hdr->cost_scale);
        for (int i = 0; i < S; i += 2) {
            vst1q_f64(tmp2 + i, vmulq_f64(v_ncs, vmulq_f64(vld1q_f64(x_vec + i), vld1q_f64(q0 + i))));
        }
        pmul_neon(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
        t0v = vdupq_n_f64(tmp[0]);
        for (int i = 0; i < S; i += 2) vst1q_f64(F + i, vsubq_f64(vld1q_f64(tmp + i), t0v));
        if (solve_j_sm_neon(F, q0, de_th, S, hdr->beta, hdr->p0, hdr->p1, hdr->p2) != 0) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }

        float64x2_t vg1 = vdupq_n_f64(0.0), vg2 = vdupq_n_f64(0.0);
        float64x2_t vH11 = vdupq_n_f64(0.0), vH12 = vdupq_n_f64(0.0), vH22 = vdupq_n_f64(0.0);
        float64x2_t v_beta = vdupq_n_f64(hdr->beta);
        float64x2_t v_cs = vdupq_n_f64(hdr->cost_scale);
        float64x2_t v_m1 = vdupq_n_f64(-1.0);
        for (int i = 0; i < S; i += 2) {
            float64x2_t n0i = vld1q_f64(n0 + i);
            float64x2_t n1i = vld1q_f64(n1 + i);
            float64x2_t q0i = vld1q_f64(q0 + i);
            float64x2_t q1i = vld1q_f64(q1 + i);
            float64x2_t d_rc = vfmsq_f64(v_m1, v_beta, vld1q_f64(de_rc + i));
            float64x2_t d_th = vfmsq_f64(vmulq_f64(v_cs, vld1q_f64(x_vec + i)), v_beta, vld1q_f64(de_th + i));
            float64x2_t sw = vfmsq_f64(vmulq_f64(n1i, q0i), n0i, q1i);
            vg1 = vfmaq_f64(vg1, sw, d_rc);
            vg2 = vfmaq_f64(vg2, sw, d_th);
            float64x2_t iw = vmulq_f64(vmulq_f64(vaddq_f64(n0i, n1i), q0i), q1i);
            float64x2_t iwr = vmulq_f64(iw, d_rc);
            vH11 = vfmaq_f64(vH11, iwr, d_rc);
            vH12 = vfmaq_f64(vH12, iwr, d_th);
            vH22 = vfmaq_f64(vH22, vmulq_f64(iw, d_th), d_th);
        }
        double g1 = vaddvq_f64(vg1), g2 = vaddvq_f64(vg2);
        double H11 = vaddvq_f64(vH11), H12 = vaddvq_f64(vH12), H22 = vaddvq_f64(vH22);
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
        if (fmax(fabs(dRC), fabs(dth)) < 1e-13 && fmax(fabs(g1), fabs(g2)) < 1e-11) {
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
    float64x2_t v_beta = vdupq_n_f64(hdr->beta);
    float64x2_t v_v1u = vdupq_n_f64(-RC + hdr->beta * out_ev[0]);
    float64x2_t v_one = vdupq_n_f64(1.0);
    for (int i = 0; i < S; i += 2) {
        float64x2_t v0u = vsubq_f64(vmulq_f64(v_beta, vld1q_f64(out_ev + i)), vld1q_f64(c_vec + i));
        float64x2_t m = vmaxq_f64(v0u, v_v1u);
        float64x2_t em = neon_exp_2d(vnegq_f64(vabsq_f64(vsubq_f64(v0u, v_v1u))));
        vst1q_f64(tmp2 + i, vaddq_f64(m, neon_log_2d(vaddq_f64(v_one, em))));
    }
    pmul_neon(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
    double bres = 0.0;
    for (int i = 0; i < S; ++i) {
        double d = fabs(out_ev[i] - tmp[i]);
        if (isnan(d) || d > bres) bres = d;
    }
    ohdr->bellman_max_res = bres;

    /* Stage 2: Hotz-Miller (1993) 2-Step Finite-Dependence CCP (2nd Stage) */
    uint64_t t2 = read_cntvct();
    for (int i = 0; i < S; i += 2) vst1q_f64(tmp2 + i, vnegq_f64(neon_log_2d(vld1q_f64(p1_rf + i))));
    pmul_neon(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
    float64x2_t t0v = vdupq_n_f64(tmp[0]);
    for (int i = 0; i < S; i += 2) vst1q_f64(out_dev_hm + i, vsubq_f64(vld1q_f64(tmp + i), t0v));

    double hm_rc = hdr->init_rc;
    double hm_th1 = hdr->init_th1;
    double hm_ll = 0.0;
    int hm_converged = 0;
    float64x2_t v_cs = vdupq_n_f64(hdr->cost_scale);
    float64x2_t v_zero = vdupq_n_f64(0.0);

    for (int it = 0; it < 25; ++it) {
        float64x2_t vll = v_zero, vg1 = v_zero, vg2 = v_zero;
        float64x2_t vH11 = v_zero, vH12 = v_zero, vH22 = v_zero;
        float64x2_t v_mrc = vdupq_n_f64(-hm_rc);
        float64x2_t v_cth = vdupq_n_f64(hdr->cost_scale * hm_th1);
        for (int i = 0; i < S; i += 2) {
            float64x2_t xi = vld1q_f64(x_vec + i);
            float64x2_t z2 = vmulq_f64(v_cs, xi);
            float64x2_t diff = vfmsq_f64(vfmaq_f64(v_mrc, v_cth, xi), v_beta, vld1q_f64(out_dev_hm + i));
            float64x2_t md = vmaxq_f64(diff, v_zero);
            float64x2_t e0 = neon_exp_2d(vnegq_f64(md));
            float64x2_t e1 = neon_exp_2d(vsubq_f64(diff, md));
            float64x2_t den = vaddq_f64(e0, e1);
            float64x2_t lse = vaddq_f64(md, neon_log_2d(den));
            float64x2_t q0h = vdivq_f64(e0, den);
            float64x2_t q1h = vdivq_f64(e1, den);
            float64x2_t n0i = vld1q_f64(n0 + i);
            float64x2_t n1i = vld1q_f64(n1 + i);
            vll = vfmaq_f64(vll, n1i, vsubq_f64(diff, lse));
            vll = vfmsq_f64(vll, n0i, lse);
            float64x2_t sw = vfmsq_f64(vmulq_f64(n1i, q0h), n0i, q1h);
            vg1 = vsubq_f64(vg1, sw);
            vg2 = vfmaq_f64(vg2, sw, z2);
            float64x2_t iw = vmulq_f64(vmulq_f64(vaddq_f64(n0i, n1i), q0h), q1h);
            vH11 = vaddq_f64(vH11, iw);
            vH12 = vfmsq_f64(vH12, iw, z2);
            vH22 = vfmaq_f64(vH22, vmulq_f64(iw, z2), z2);
        }
        double ll_v = vaddvq_f64(vll);
        if (!isfinite(ll_v)) {
            free(out_buf);
            munmap(in_map, (size_t)st.st_size);
            return 8;
        }
        hm_ll = ll_v;
        double g1 = vaddvq_f64(vg1), g2 = vaddvq_f64(vg2);
        double H11 = vaddvq_f64(vH11), H12 = vaddvq_f64(vH12), H22 = vaddvq_f64(vH22);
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
    }
    for (int i = 0; i < S; i += 2) vst1q_f64(tmp2 + i, vnegq_f64(neon_log_2d(vld1q_f64(out_prep + i))));
    pmul_neon(tmp2, tmp, S, hdr->p0, hdr->p1, hdr->p2);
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
        InnerResult rk = solve_nfxp_inner_neon(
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
        "rust_c_simd:\n"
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
