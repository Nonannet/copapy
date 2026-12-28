#include <stdint.h>
#include "stencil_helper.h"

volatile extern int dummy_int;
volatile extern float dummy_float;

NOINLINE float auxsub_get_42(int n) {
    return n * 5.0f + 21.0f;
}

NOINLINE float aux_get_42(float n) {
    return auxsub_get_42(n * 3.0f + 42.0f);
}

// tanh based on expf, with the Taylor series for small arguments where
// 1 - exp(-2x) loses precision
NOINLINE float aux_tanh(float x) {
    float a = fabsf(x);
    if (a < 0.25f) {
        float x2 = x * x;
        return x * (1.0f + x2 * (-1.0f / 3.0f + x2 * (2.0f / 15.0f + x2 * (-17.0f / 315.0f + x2 * (62.0f / 2835.0f)))));
    }
    float e = expf(-2.0f * a);
    float t = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -t : t;
}

// Integer power by squaring, exact up to the wrap around on overflow (like int
// multiplication). A negative exponent gives 1 / x^-e truncated towards zero:
// 0 for |x| > 1 and for x = 0
NOINLINE int aux_ipow(int x, int e) {
    if (e < 0) return x == 1 ? 1 : x == -1 ? ((e & 1) ? -1 : 1) : 0;
    unsigned int r = 1, b = (unsigned int)x;
    while (e) {
        if (e & 1) r *= b;
        b *= b;
        e >>= 1;
    }
    return (int)r;
}

// Array kernels without variants for the element types, the kernels generated
// for each type are in generate_stencils.py

// Strided copy of 32 bit elements for transposing, slicing and broadcasting.
// Parameters as int array: [offset, n0, n1, n2, n3, s0, s1, s2, s3] with the
// sizes n and the source strides s (in elements) of up to 4 dimensions.
// Contiguous rows (s3 = 1, e.g. slices of rows) are copied by a separate loop
// nest with a stride 1 inner loop that the compiler can vectorize.
#define STRIDED_COPY(type, inner_index) \
    for (int i0 = 0; i0 < n0; i0++) \
        for (int i1 = 0; i1 < n1; i1++) \
            for (int i2 = 0; i2 < n2; i2++) { \
                const type *r = s + i0 * s0 + i1 * s1 + i2 * s2; \
                for (int i3 = 0; i3 < n3; i3++) o[i3] = r[inner_index]; \
                o += n3; \
            }

KERNEL void aux_arr_copy32(const int *restrict a, int *restrict o, const int *restrict p) {
    const int *s = a + p[0];
    int n0 = p[1], n1 = p[2], n2 = p[3], n3 = p[4];
    int s0 = p[5], s1 = p[6], s2 = p[7], s3 = p[8];
    if (s3 == 1) {
        STRIDED_COPY(int, i3)
    } else {
        STRIDED_COPY(int, i3 * s3)
    }
}

// Strided copy of byte elements, parameters like for aux_arr_copy32
KERNEL void aux_arr_copy8(const byte *restrict a, byte *restrict o, const int *restrict p) {
    const byte *s = a + p[0];
    int n0 = p[1], n1 = p[2], n2 = p[3], n3 = p[4];
    int s0 = p[5], s1 = p[6], s2 = p[7], s3 = p[8];
    if (s3 == 1) {
        STRIDED_COPY(byte, i3)
    } else {
        STRIDED_COPY(byte, i3 * s3)
    }
}

#undef STRIDED_COPY

// Gradient of the strided copy of float elements (aux_arr_copy32): the elements
// of g are added to the n elements of o at the positions they were copied from,
// all other elements are 0. Broadcasted elements (stride 0) are summed up.
// Parameters p like for aux_arr_copy32.
KERNEL void aux_arr_scatteradd_float(const float *restrict g, float *restrict o, const int *restrict p, int n) {
    for (int i = 0; i < n; i++) o[i] = 0.0f;
    float *d = o + p[0];
    int n0 = p[1], n1 = p[2], n2 = p[3], n3 = p[4];
    int s0 = p[5], s1 = p[6], s2 = p[7], s3 = p[8];
    for (int i0 = 0; i0 < n0; i0++)
        for (int i1 = 0; i1 < n1; i1++)
            for (int i2 = 0; i2 < n2; i2++) {
                float *r = d + i0 * s0 + i1 * s1 + i2 * s2;
                for (int i3 = 0; i3 < n3; i3++) r[i3 * s3] += g[i3];
                g += n3;
            }
}

// Copy of the ring buffer a of n 32 bit elements starting at the element
// s (0 <= s < n): o[i] = a[(s + i) % n], as two contiguous copies
KERNEL void aux_arr_roll32(const int *restrict a, int *restrict o, int s, int n) {
    for (int i = 0; i < n - s; i++) o[i] = a[s + i];
    o += n - s;
    for (int i = 0; i < s; i++) o[i] = a[i];
}

// 2D convolution (cross-correlation) of a float input [n, ci, h, w] with the
// weights [co, ci, kh, kw] and a bias [co]. Parameters as int array:
// [n, ci, h, w, co, kh, kw, oh, ow, sh, sw, ph, pw, dh, dw] with the output
// size o, the strides s, the zero padding p and the dilation d. Each weight is
// accumulated over the output rows, which keeps the inner loop contiguous for
// vectorization without reassociation of floats. The loop bounds exclude the
// padding, the input is not copied.
KERNEL void aux_arr_conv2d(const float *restrict x, const float *restrict wt, const float *restrict bias, float *restrict o, const int *restrict p) {
    int nb = p[0], ci = p[1], h = p[2], w = p[3], co = p[4], kh = p[5], kw = p[6], oh = p[7], ow = p[8];
    int sh = p[9], sw = p[10], ph = p[11], pw = p[12], dh = p[13], dw = p[14];
    for (int b = 0; b < nb; b++)
        for (int c = 0; c < co; c++) {
            float *restrict oc = o + (b * co + c) * oh * ow;
            float bv = bias[c];
            for (int i = 0; i < oh * ow; i++) oc[i] = bv;
            for (int q = 0; q < ci; q++) {
                const float *xq = x + (b * ci + q) * h * w;
                const float *wq = wt + (c * ci + q) * kh * kw;
                for (int ky = 0; ky < kh; ky++) {
                    // Input row of output row oy: oy * sh - ty, must be in [0, h)
                    int ty = ph - ky * dh;
                    int y0 = ty > 0 ? (ty + sh - 1) / sh : 0;
                    int y1 = h + ty > 0 ? (h + ty - 1) / sh + 1 : 0;
                    if (y1 > oh) y1 = oh;
                    for (int kx = 0; kx < kw; kx++) {
                        int tx = pw - kx * dw;
                        int x0 = tx > 0 ? (tx + sw - 1) / sw : 0;
                        int x1 = w + tx > 0 ? (w + tx - 1) / sw + 1 : 0;
                        if (x1 > ow) x1 = ow;
                        float wv = wq[ky * kw + kx];
                        for (int oy = y0; oy < y1; oy++) {
                            const float *xr = xq + (oy * sh - ty) * w;
                            float *restrict r = oc + oy * ow;
                            for (int ox = x0; ox < x1; ox++) r[ox] += wv * xr[ox * sw - tx];
                        }
                    }
                }
            }
        }
}

// Solution x of the linear system a x = b for a row-major n x n matrix a and
// n x r right-hand sides b by Gaussian elimination with partial pivoting. The
// dimensions are passed as int array [n, r]. The elimination runs on a copy of a
// in the work array w (n x n) and on the copy of b in the result. The pivot row is
// selected by a mask and always swapped (with itself if it is already in place):
// no data dependent branches. The reciprocal of each pivot is stored in the
// diagonal of w for the back substitution (one division per column).
KERNEL void aux_arr_solve_float(const float *restrict a, const float *restrict b, float *restrict x, float *restrict w, const int *restrict p) {
    int n = p[0], r = p[1];
    for (int i = 0; i < n * n; i++) w[i] = a[i];
    for (int i = 0; i < n * r; i++) x[i] = b[i];
    for (int k = 0; k < n; k++) {
        int pv = k;
        for (int i = k + 1; i < n; i++) {
            int m = -(fabsf(w[i * n + k]) > fabsf(w[pv * n + k])); VALUE_BARRIER(m);
            pv = (i & m) | (pv & ~m);
        }
        float *wk = w + k * n, *wp = w + pv * n;
        float *xk = x + k * r, *xp = x + pv * r;
        for (int j = k; j < n; j++) { float t = wk[j]; wk[j] = wp[j]; wp[j] = t; }
        for (int j = 0; j < r; j++) { float t = xk[j]; xk[j] = xp[j]; xp[j] = t; }
        float inv = 1.0f / wk[k];
        wk[k] = inv;
        for (int i = k + 1; i < n; i++) {
            float *restrict wi = w + i * n;
            float *restrict xi = x + i * r;
            float f = wi[k] * inv;
            for (int j = k + 1; j < n; j++) wi[j] -= f * wk[j];
            for (int j = 0; j < r; j++) xi[j] -= f * xk[j];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        const float *wi = w + i * n;
        float *restrict xi = x + i * r;
        for (int q = i + 1; q < n; q++) {
            const float *xq = x + q * r;
            float f = wi[q];
            for (int j = 0; j < r; j++) xi[j] -= f * xq[j];
        }
        float inv = wi[i];
        for (int j = 0; j < r; j++) xi[j] *= inv;
    }
}

// Determinant of a row-major n x n matrix a by Gaussian elimination with partial
// pivoting on a copy of a in the work array w (n x n): the product of the pivots
// with the sign flipped for each swap of two different rows. The pivot row is
// selected and the sign is flipped without data dependent branches. A pivot of
// zero (singular matrix) is replaced by 1 as divisor: the elements below it are
// zero as well, the result is 0 instead of nan.
KERNEL float aux_arr_det_float(const float *restrict a, float *restrict w, int n) {
    union { float f; unsigned int u; } det = {1.0f};
    for (int i = 0; i < n * n; i++) w[i] = a[i];
    for (int k = 0; k < n; k++) {
        int pv = k;
        for (int i = k + 1; i < n; i++) {
            int m = -(fabsf(w[i * n + k]) > fabsf(w[pv * n + k])); VALUE_BARRIER(m);
            pv = (i & m) | (pv & ~m);
        }
        float *wk = w + k * n, *wp = w + pv * n;
        for (int j = k; j < n; j++) { float t = wk[j]; wk[j] = wp[j]; wp[j] = t; }
        det.u ^= (unsigned int)(pv != k) << 31;
        float pivot = wk[k];
        det.f *= pivot;
        float inv = 1.0f / (pivot + (float)(pivot == 0.0f));
        for (int i = k + 1; i < n; i++) {
            float *restrict wi = w + i * n;
            float f = wi[k] * inv;
            for (int j = k + 1; j < n; j++) wi[j] -= f * wk[j];
        }
    }
    return det.f;
}

// x if all bits of the int mask m are set, y if no bit is set (exact, an inf
// or nan in the operand that is not selected has no effect)
static inline float select_float(int m, float x, float y) {
    union { float f; int i; } a = {x}, b = {y}, r;
    r.i = (a.i & m) | (b.i & ~m);
    return r.f;
}

// Singular value decomposition a = u diag(s) vh of a row-major m x n matrix a by
// the one-sided Jacobi method (Hestenes) with a fixed number of sweeps, without
// data dependent branches: the execution time only depends on the size.
//
// The columns of b = a (m >= n) or b = a^T (m < n), r x k with r = max(m, n) and
// k = min(m, n), are rotated pairwise until they are orthogonal. The rotations
// accumulate to v: b = u_b diag(s) v^T with s the column norms. For a wide matrix
// a = v diag(s) u_b^T, u and vh are swapped. Each rotation puts the column with
// the larger norm first, a final sort orders the singular values descending.
//
// The matrix is scaled by a power of 2 (exact) to a largest magnitude of 1 to 2:
// the squared column norms neither overflow nor underflow for any finite input.
// Columns of u_b for singular values <= r * eps * s[0] (rank deficient matrices)
// are not defined by b: they are completed by the unit vector with the largest
// part orthogonal to the previous columns. All columns are orthogonalized (two
// Gram-Schmidt passes), u and vh are orthonormal also for singular matrices.
//
// Arguments:
//     o: Result u (m x k), s (k) and vh (k x n), row-major
//     w: Work memory of k * r + k * k floats
//     p: Parameters m, n and the number of sweeps
KERNEL void aux_arr_svd_float(const float *restrict a, float *restrict o, float *restrict w, const int *restrict p) {
    int m = p[0], n = p[1], sweeps = p[2];
    int tall = m >= n;
    int r = tall ? m : n, k = tall ? n : m;
    int sr = tall ? n : 1, sc = tall ? 1 : n;  // b[i][j] = a[i * sr + j * sc]
    float *b = w;          // k columns of b with r elements
    float *v = w + k * r;  // k columns of v with k elements
    float *s = o + m * k;

    // Exact scaling by 2^(127 - e) for a largest magnitude of 2^(e - 127) * 1.x
    union { float f; unsigned int u; } amax = {0.0f}, scale, unscale;
    for (int i = 0; i < m * n; i++) amax.f = select_float(-(fabsf(a[i]) > amax.f), fabsf(a[i]), amax.f);
    int e = (int)(amax.u >> 23);  // Sign bit is 0
    e = e < 2 ? 2 : e > 253 ? 253 : e;
    scale.u = (unsigned int)(254 - e) << 23;
    unscale.u = (unsigned int)e << 23;

    for (int j = 0; j < k; j++) {
        for (int i = 0; i < r; i++) b[j * r + i] = a[i * sr + j * sc] * scale.f;
        for (int i = 0; i < k; i++) v[j * k + i] = (float)(i == j);
    }

    for (int sweep = 0; sweep < sweeps; sweep++) {
        for (int pi = 0; pi < k - 1; pi++) {
            for (int qi = pi + 1; qi < k; qi++) {
                float *restrict bp = b + pi * r, *restrict bq = b + qi * r;
                float *restrict vp = v + pi * k, *restrict vq = v + qi * k;
                float alpha = 0.0f, beta = 0.0f, gamma = 0.0f;
                for (int i = 0; i < r; i++) {
                    alpha += bp[i] * bp[i];
                    beta += bq[i] * bq[i];
                    gamma += bp[i] * bq[i];
                }
                // tan of the rotation angle t = sign(z) / (|z| + sqrt(1 + z^2)) with
                // z = (beta - alpha) / (2 gamma), without a division by gamma: t = 0
                // for gamma = 0 (orthogonal columns), t = +-1 for alpha = beta
                float d = beta - alpha;
                float den = fabsf(d) + sqrtf(d * d + 4.0f * gamma * gamma);
                den += (float)(den == 0.0f);
                float t = 2.0f * gamma * copysignf(1.0f, d) / den;
                float c = 1.0f / sqrtf(1.0f + t * t);
                float sn = c * t;
                // Norms after the rotation: alpha - t gamma and beta + t gamma,
                // swap the new columns if the second one is larger
                int sw = -((alpha - t * gamma) < (beta + t * gamma)); VALUE_BARRIER(sw);
                float c1 = select_float(sw, sn, c), s1 = select_float(sw, c, -sn);
                float c2 = select_float(sw, c, sn), s2 = select_float(sw, -sn, c);
                for (int i = 0; i < r; i++) {
                    float x = bp[i], y = bq[i];
                    bp[i] = c1 * x + s1 * y;
                    bq[i] = c2 * x + s2 * y;
                }
                for (int i = 0; i < k; i++) {
                    float x = vp[i], y = vq[i];
                    vp[i] = c1 * x + s1 * y;
                    vq[i] = c2 * x + s2 * y;
                }
            }
        }
    }

    // Singular values sorted descending: selection sort, swaps of the columns
    for (int j = 0; j < k; j++) {
        float acc = 0.0f;
        for (int i = 0; i < r; i++) acc += b[j * r + i] * b[j * r + i];
        s[j] = sqrtf(acc);
    }
    for (int j = 0; j < k; j++) {
        int pv = j;
        for (int i = j + 1; i < k; i++) {
            int msk = -(s[i] > s[pv]); VALUE_BARRIER(msk);
            pv = (i & msk) | (pv & ~msk);
        }
        float t = s[j]; s[j] = s[pv]; s[pv] = t;
        float *bj = b + j * r, *bv = b + pv * r, *vj = v + j * k, *vv = v + pv * k;
        for (int i = 0; i < r; i++) { float x = bj[i]; bj[i] = bv[i]; bv[i] = x; }
        for (int i = 0; i < k; i++) { float x = vj[i]; vj[i] = vv[i]; vv[i] = x; }
    }

    // Columns of u_b: normalized columns of b or completed for singular values
    // close to zero, orthogonalized against the previous columns
    float tol = s[0] * (float)r * 1.1920929e-7f;
    for (int j = 0; j < k; j++) {
        float *restrict bj = b + j * r;
        int keep = -(s[j] > tol); VALUE_BARRIER(keep);
        int best_i = 0;
        float best = -1.0f;
        for (int i = 0; i < r; i++) {
            float res = 1.0f;  // Squared norm of the unit vector i orthogonal to the previous columns
            for (int l = 0; l < j; l++) res -= b[l * r + i] * b[l * r + i];
            int msk = -(res > best); VALUE_BARRIER(msk);
            best_i = (i & msk) | (best_i & ~msk);
            best = select_float(msk, res, best);
        }
        float inv = 1.0f / s[j];  // inf for s[j] = 0, not selected then
        for (int i = 0; i < r; i++) bj[i] = select_float(keep, bj[i] * inv, (float)(i == best_i));
        for (int pass = 0; pass < 2; pass++) {
            for (int l = 0; l < j; l++) {
                const float *bl = b + l * r;
                float dl = 0.0f;
                for (int i = 0; i < r; i++) dl += bl[i] * bj[i];
                for (int i = 0; i < r; i++) bj[i] -= dl * bl[i];
            }
        }
        float acc = 0.0f;
        for (int i = 0; i < r; i++) acc += bj[i] * bj[i];
        float nrm = 1.0f / sqrtf(acc);
        for (int i = 0; i < r; i++) bj[i] *= nrm;
    }

    for (int j = 0; j < k; j++) s[j] *= unscale.f;

    // u: m x k, vh: k x n
    float *vh = s + k;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < k; j++) o[i * k + j] = tall ? b[j * r + i] : v[j * k + i];
    for (int j = 0; j < k; j++)
        for (int i = 0; i < n; i++) vh[j * n + i] = tall ? v[j * k + i] : b[j * r + i];
}

// Discrete Fourier transform of batch rows of n complex elements: the iterative
// radix-2 FFT for n a power of 2, otherwise the direct sum (n^2 operations).
// There are no data dependent branches: the execution time only depends on the
// parameters.
//
// Row b of the input x_j (j < n) is read from m elements at re + b * m and
// im + b * m, the elements j >= m are 0 (zero padding). With the hermitian flag
// the elements j > n / 2 are the conjugates of the elements n - j: the input
// of an inverse real FFT, only the frequencies 0 to n / 2 are read.
//
// X_k = scale * sum_j x_j * w_n^(j k) with w_n = cos(2 pi / n) -+ i sin(2 pi / n)
// (- forward, + inverse). The table t holds the real parts tc and then the
// imaginary parts ts of L twiddle factors, followed by the scale:
//   n a power of 2: L = n - 1, the factors w_len^k (k < len / 2) of each stage
//     of sub-transforms of len = 2, 4, ..., n elements are stored contiguously
//     at the offset len / 2 - 1 (vector loads in the butterfly loop)
//   other n: L = n, the factors w_n^l for l < n
//
// With the fold flag X_k + conj(X_(n-k)) is written for 0 < k < n - k: the
// adjoint of the hermitian input. The elements k > n / 2 are then undefined.
//
// Arguments:
//     re, im: Real and imaginary parts of the input, im is only read with the imag flag
//     o: Result: batch rows of n real parts followed by batch rows of n imaginary parts
//     t: Twiddle factors and the scale (2 L + 1 floats)
//     p: Parameters n, m, flags and batch, for n a power of 2 followed by the
//        bit-reversed indices of 0 to n - 1. Flags: 1 imaginary part, 2 hermitian
//        input, 4 fold, 8 the imaginary part is stored after the real part (im = re + batch * m)
KERNEL void aux_arr_fft_float(const float *re, const float *im, float *restrict o, const float *restrict t, const int *restrict p) {
    int n = p[0], m = p[1], flags = p[2], batch = p[3];
    int has_im = flags & 1, herm = flags & 2, fold = flags & 4;
    im = (flags & 8) ? re + batch * m : has_im ? im : re;
    int half = n >> 1;
    int pow2 = (n & (n - 1)) == 0;
    int len_t = pow2 ? n - 1 : n;
    const float *tc = t, *ts = t + len_t;
    const int *rev = p + 4;
    float scale = t[2 * len_t];

    for (int b = 0; b < batch; b++) {
        const float *xr = re + b * m, *xi = im + b * m;
        float *restrict yr = o + b * n;
        float *restrict yi = o + (batch + b) * n;

        if (pow2) {
            // Input in bit-reversed order: element j is x_rev[j] (the bit reversal is
            // its own inverse), a gather with a contiguous store
            if (!herm && m == n) {
                if (has_im) {
                    for (int j = 0; j < n; j++) {
                        int src = rev[j];
                        yr[j] = xr[src];
                        yi[j] = xi[src];
                    }
                } else {
                    for (int j = 0; j < n; j++) {
                        yr[j] = xr[rev[j]];
                        yi[j] = 0.0f;
                    }
                }
            } else {
                for (int j = 0; j < n; j++) {
                    int r = rev[j];
                    int mir = herm && r > half;
                    int src = mir ? n - r : r;
                    float vr = 0.0f, vi = 0.0f;
                    if (src < m) {
                        vr = xr[src];
                        if (has_im) vi = xi[src];
                    }
                    yr[j] = vr;
                    yi[j] = mir ? -vi : vi;
                }
            }

            // Stage of len = 2: twiddle factor 1
            for (int i = 0; i + 1 < n; i += 2) {
                float ar = yr[i], ai = yi[i], cr = yr[i + 1], ci = yi[i + 1];
                yr[i] = ar + cr;
                yi[i] = ai + ci;
                yr[i + 1] = ar - cr;
                yi[i + 1] = ai - ci;
            }
            // Stage of len = 4: twiddle factors 1 and -+i (ts[2] = -+1)
            if (n >= 4) {
                float s = ts[2];
                for (int i = 0; i < n; i += 4) {
                    float ar = yr[i], ai = yi[i], cr = yr[i + 2], ci = yi[i + 2];
                    yr[i] = ar + cr;
                    yi[i] = ai + ci;
                    yr[i + 2] = ar - cr;
                    yi[i + 2] = ai - ci;
                    float br = yr[i + 1], bi = yi[i + 1];
                    float pr = -yi[i + 3] * s, pi = yr[i + 3] * s;
                    yr[i + 1] = br + pr;
                    yi[i + 1] = bi + pi;
                    yr[i + 3] = br - pr;
                    yi[i + 3] = bi - pi;
                }
            }
            // Butterflies of the stages with sub-transforms of len = 2 h >= 8 elements
            for (int h = 4; h < n; h <<= 1) {
                const float *restrict wc = tc + h - 1, *restrict ws = ts + h - 1;
                for (int i = 0; i < n; i += 2 * h) {
                    float *restrict ar = yr + i, *restrict ai = yi + i;
                    float *restrict cr = yr + i + h, *restrict ci = yi + i + h;
                    for (int k = 0; k < h; k++) {
                        float pr = cr[k] * wc[k] - ci[k] * ws[k];
                        float pi = cr[k] * ws[k] + ci[k] * wc[k];
                        cr[k] = ar[k] - pr;
                        ci[k] = ai[k] - pi;
                        ar[k] += pr;
                        ai[k] += pi;
                    }
                }
            }
        } else {
            for (int k = 0; k < n; k++) {
                float sr = 0.0f, si = 0.0f;
                int l = 0;  // j * k modulo n
                for (int j = 0; j < n; j++) {
                    int mir = herm && j > half;
                    int src = mir ? n - j : j;
                    float vr = 0.0f, vi = 0.0f;
                    if (src < m) {
                        vr = xr[src];
                        if (has_im) vi = xi[src];
                    }
                    if (mir) vi = -vi;
                    sr += vr * tc[l] - vi * ts[l];
                    si += vr * ts[l] + vi * tc[l];
                    l += k;
                    if (l >= n) l -= n;
                }
                yr[k] = sr;
                yi[k] = si;
            }
        }

        for (int j = 0; j < n; j++) {
            yr[j] *= scale;
            yi[j] *= scale;
        }
        if (fold) {
            for (int k = 1; k <= (n - 1) >> 1; k++) {  // 0 < k < n - k
                yr[k] += yr[n - k];
                yi[k] -= yi[n - k];
            }
        }
    }
}

// Value of the table fp (n >= 2 elements) at the fractional index t by linear
// interpolation between the elements floor(t) and floor(t) + 1. The index is
// clamped to the table: t <= 0 results in fp[0], t >= n - 1 in fp[n - 1]. No
// element outside of the table is accessed for any t, nan results in nan.
static inline float lerp_index(const float *fp, float t, int n) {
    float last = (float)(n - 1);
    float tn = t < 0.0f ? 0.0f : t;  // keeps nan
    tn = tn > last ? last : tn;
    float ts = t > 0.0f ? t : 0.0f;  // nan to 0 for the element index
    ts = ts < last ? ts : last;
    int i = (int)ts;
    i = i < n - 2 ? i : n - 2;
    float f = tn - (float)i;
    return fp[i] * (1.0f - f) + fp[i + 1] * f;
}

KERNEL float aux_arr_lerp_float(const float *restrict fp, float t, int n) {
    return lerp_index(fp, t, n);
}

KERNEL void aux_arr_lerp_floatarr(const float *restrict fp, const float *restrict t, float *restrict o, int n, int m) {
    for (int j = 0; j < m; j++) o[j] = lerp_index(fp, t[j], n);
}

// Fractional index of x in the increasing grid xp (n >= 2 elements): the index i of
// the interval xp[i] <= x < xp[i + 1] plus the position of x in the interval. The
// result is clamped to [0, n - 1] for x outside of the grid, nan results in nan.
// The interval is found by a binary search without data dependent branches, the
// number of steps only depends on n.
static inline float search_index(const float *xp, float x, int n) {
    int lo = 0;
    for (int len = n - 1; len > 1;) {
        int half = len >> 1;
        int m = -(xp[lo + half] <= x); VALUE_BARRIER(m);
        lo += half & m;
        len -= half;
    }
    // Position in the interval clamped to [0, 1] by masks, nan is kept
    union { float f; int i; } u = {(x - xp[lo]) / (xp[lo + 1] - xp[lo])};
    int below = -(u.f < 0.0f); VALUE_BARRIER(below);
    u.i &= ~below;
    float f = u.f > 1.0f ? 1.0f : u.f;
    return (float)lo + f;
}

KERNEL float aux_arr_bsearch_float(const float *restrict xp, float x, int n) {
    return search_index(xp, x, n);
}

KERNEL void aux_arr_bsearch_floatarr(const float *restrict xp, const float *restrict x, float *restrict o, int n, int m) {
    for (int j = 0; j < m; j++) o[j] = search_index(xp, x[j], n);
}

// Fixed-point numbers (copapy.fixed64): the int64 x represents the number x * 2^-32.
// Arrays store it as two int32, low word first, so 4 byte alignment is sufficient.
// 64 bit divisions, int64 <-> float casts and clz are avoided: they are library
// calls (libgcc) on some 32 bit targets.

static inline int64_t fx64_load(const int *w) {
    return (int64_t)(((uint64_t)(uint32_t)w[1] << 32) | (uint32_t)w[0]);
}

static inline void fx64_store(int *w, int64_t x) {
    w[0] = (int)(uint32_t)(uint64_t)x;
    w[1] = (int)(uint32_t)((uint64_t)x >> 32);
}

// Number of significant bits of v (0 for 0) without a clz instruction
static inline uint32_t fx64_bitlen32(uint32_t v) {
    uint32_t n = 0;
    if (v >> 16) { v >>= 16; n += 16; }
    if (v >> 8) { v >>= 8; n += 8; }
    if (v >> 4) { v >>= 4; n += 4; }
    if (v >> 2) { v >>= 2; n += 2; }
    if (v >> 1) { v >>= 1; n += 1; }
    return n + v;
}

// float -> fixed64 (d * 2^32) rounded to nearest even by integer operations on
// the bit pattern (independent of the FPU). |d| >= 2^31 and inf saturate at
// +-(2^63 - 1), nan gives 0.
static inline int64_t fx64_from_float(float d) {
    union { float f; uint32_t u; } c = {d};
    uint32_t b = c.u, e = (b >> 23) & 0xFF;
    uint32_t m = (b & 0x7FFFFF) | (e ? 0x800000u : 0);
    int sh = (int)(e ? e : 1) - 118;  // d * 2^32 = m * 2^sh
    uint64_t r;
    if (e == 0xFF) r = (b & 0x7FFFFF) ? 0 : (uint64_t)INT64_MAX;
    else if (sh > 39) r = (uint64_t)INT64_MAX;  // m < 2^24
    else if (sh >= 0) r = (uint64_t)m << sh;
    else if (sh < -25) r = 0;  // Below half a unit
    else {
        uint32_t s = (uint32_t)-sh, q = m >> s, rem = m & ((1u << s) - 1), half = 1u << (s - 1);
        r = q + (rem > half || (rem == half && (q & 1)));
    }
    return (b >> 31) ? (int64_t)(0 - r) : (int64_t)r;
}

// Magnitude a (up to 2^64 - 1) of a fixed-point number to float (a * 2^-32),
// negative for neg, rounded to nearest even: normalization to 31 bits with a
// sticky bit, one int32 -> float conversion and an exact scaling by a power
// of 2. A single rounding on all IEEE targets (also with x87).
static inline float fx64_to_float(uint64_t a, int neg) {
    uint64_t t = a >> 31;
    uint32_t s = (t >> 32) ? 33 : fx64_bitlen32((uint32_t)t);  // Smallest s with a >> s < 2^31
    uint32_t y = (uint32_t)(a >> s) | ((a & ((1ull << s) - 1)) != 0);
    union { uint32_t u; float f; } scale = {(127 + s - 32) << 23};
    float f = (float)(int)y * scale.f;
    return neg ? -f : f;
}

// x + y, saturating at the int64 range
static inline int64_t fx64_add(int64_t x, int64_t y) {
    uint64_t a = (uint64_t)x, b = (uint64_t)y, s = a + b;
    if ((int64_t)(~(a ^ b) & (a ^ s)) < 0)  // Operands of the same sign, result of the other
        s = x < 0 ? (uint64_t)INT64_MIN : (uint64_t)INT64_MAX;
    return (int64_t)s;
}

// x - y, saturating at the int64 range
static inline int64_t fx64_sub(int64_t x, int64_t y) {
    uint64_t a = (uint64_t)x, b = (uint64_t)y, d = a - b;
    if ((int64_t)((a ^ b) & (a ^ d)) < 0)  // Operands of different signs, result with the sign of y
        d = x < 0 ? (uint64_t)INT64_MIN : (uint64_t)INT64_MAX;
    return (int64_t)d;
}

// x - y as float: the exact difference (up to 2^64 - 1 in magnitude, no
// overflow) rounded once. Its sign is exact: comparisons of fixed-point
// numbers are comparisons of the difference with 0.
static inline float fx64_subf(int64_t x, int64_t y) {
    uint64_t a = (uint64_t)x, b = (uint64_t)y, d = a - b;
    int overflow = (int64_t)((a ^ b) & (a ^ d)) < 0;  // The sign of the difference is the sign of x
    int neg = overflow ? x < 0 : (int64_t)d < 0;
    return fx64_to_float(neg ? 0 - d : d, neg);
}

// Sum of the fixed-point words a and b, n elements
KERNEL void aux_arr_fx64add(const int *restrict a, const int *restrict b, int *restrict o, int n) {
    for (int i = 0; i < n; i++) fx64_store(o + 2 * i, fx64_add(fx64_load(a + 2 * i), fx64_load(b + 2 * i)));
}

// Fixed-point words w plus the floats d, n elements
KERNEL void aux_arr_fx64add_float(const int *restrict w, const float *restrict d, int *restrict o, int n) {
    for (int i = 0; i < n; i++) fx64_store(o + 2 * i, fx64_add(fx64_load(w + 2 * i), fx64_from_float(d[i])));
}

// Difference of the fixed-point words a and b, n elements
KERNEL void aux_arr_fx64sub(const int *restrict a, const int *restrict b, int *restrict o, int n) {
    for (int i = 0; i < n; i++) fx64_store(o + 2 * i, fx64_sub(fx64_load(a + 2 * i), fx64_load(b + 2 * i)));
}

// Difference of the fixed-point words a and b as float, n elements
KERNEL void aux_arr_fx64subf(const int *restrict a, const int *restrict b, float *restrict o, int n) {
    for (int i = 0; i < n; i++) o[i] = fx64_subf(fx64_load(a + 2 * i), fx64_load(b + 2 * i));
}
