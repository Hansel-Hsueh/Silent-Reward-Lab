// Float64 arithmetic, Float32 weights. No contraction or relaxed SIMD.
// Each lane follows the JS accumulation order; no horizontal reductions.
#include <wasm_simd128.h>

void linear_forward(const double *x, const float *w, double *y, double *pack,
                    int count, int k, int n) {
    int i = 0;
    for (; i + 3 < count; i += 4) {
        const double *a = x + i*k, *b = a+k, *c = b+k, *d = c+k;
        double *out = y + i*n;
        for (int t = 0; t < k; ++t) {
            wasm_v128_store(pack+4*t, wasm_f64x2_make(a[t], b[t]));
            wasm_v128_store(pack+4*t+2, wasm_f64x2_make(c[t], d[t]));
        }
        for (int j = 0; j < n; ++j) {
            const float *row = w+j*k;
            v128_t ab = wasm_f64x2_splat(0), cd = ab;
            for (int t = 0; t < k; ++t) {
                v128_t weight = wasm_f64x2_splat((double)row[t]);
                ab = wasm_f64x2_add(ab, wasm_f64x2_mul(weight, wasm_v128_load(pack+4*t)));
                cd = wasm_f64x2_add(cd, wasm_f64x2_mul(weight, wasm_v128_load(pack+4*t+2)));
            }
            out[j] = wasm_f64x2_extract_lane(ab, 0);
            out[n+j] = wasm_f64x2_extract_lane(ab, 1);
            out[2*n+j] = wasm_f64x2_extract_lane(cd, 0);
            out[3*n+j] = wasm_f64x2_extract_lane(cd, 1);
        }
    }
    for (; i + 1 < count; i += 2) {
        const double *a = x + i*k, *b = a+k;
        double *out = y+i*n;
        for (int t = 0; t < k; ++t)
            wasm_v128_store(pack+2*t, wasm_f64x2_make(a[t], b[t]));
        for (int j = 0; j < n; ++j) {
            v128_t ab = wasm_f64x2_splat(0);
            for (int t = 0; t < k; ++t) {
                v128_t weight = wasm_f64x2_splat((double)w[j*k+t]);
                ab = wasm_f64x2_add(ab, wasm_f64x2_mul(weight, wasm_v128_load(pack+2*t)));
            }
            out[j] = wasm_f64x2_extract_lane(ab, 0);
            out[n+j] = wasm_f64x2_extract_lane(ab, 1);
        }
    }
    if (i < count) {
        const double *a = x+i*k;
        for (int j = 0; j < n; ++j) {
            double sum = 0;
            for (int t = 0; t < k; ++t)
                sum += w[j*k+t]*a[t];
            y[i*n+j] = sum;
        }
    }
}

void linear_reverse(const double *x, const float *w, const double *z, double *dx,
                    double *dw, int count, int k, int n) {
    int i = count-1;
    for (; i >= 3; i -= 4) {
        const double *a = x+i*k, *b = a-k, *c = b-k, *d = c-k;
        double *ga = dx+i*k, *gb = ga-k, *gc = gb-k, *gd = gc-k;
        for (int j = 0; j < n; ++j) {
            const double *out = z+i*n+j;
            const float *row = w+j*k;
            double *dr = dw+j*k;
            double u0 = out[0], u1 = out[-n], u2 = out[-2*n], u3 = out[-3*n];
            v128_t z0 = wasm_f64x2_splat(u0), z1 = wasm_f64x2_splat(u1);
            v128_t z2 = wasm_f64x2_splat(u2), z3 = wasm_f64x2_splat(u3);
            int t = 0;
            for (; t+1 < k; t += 2) {
                v128_t weight = wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(row+t));
                wasm_v128_store(ga+t, wasm_f64x2_add(wasm_v128_load(ga+t), wasm_f64x2_mul(z0, weight)));
                wasm_v128_store(gb+t, wasm_f64x2_add(wasm_v128_load(gb+t), wasm_f64x2_mul(z1, weight)));
                wasm_v128_store(gc+t, wasm_f64x2_add(wasm_v128_load(gc+t), wasm_f64x2_mul(z2, weight)));
                wasm_v128_store(gd+t, wasm_f64x2_add(wasm_v128_load(gd+t), wasm_f64x2_mul(z3, weight)));
                v128_t grad = wasm_v128_load(dr+t);
                grad = wasm_f64x2_add(grad, wasm_f64x2_mul(z0, wasm_v128_load(a+t)));
                grad = wasm_f64x2_add(grad, wasm_f64x2_mul(z1, wasm_v128_load(b+t)));
                grad = wasm_f64x2_add(grad, wasm_f64x2_mul(z2, wasm_v128_load(c+t)));
                grad = wasm_f64x2_add(grad, wasm_f64x2_mul(z3, wasm_v128_load(d+t)));
                wasm_v128_store(dr+t, grad);
            }
            if (t < k) {
                const double weight = row[t];
                ga[t] += u0*weight; gb[t] += u1*weight; gc[t] += u2*weight; gd[t] += u3*weight;
                dr[t] = (((dr[t]+u0*a[t])+u1*b[t])+u2*c[t])+u3*d[t];
            }
        }
    }
    for (; i >= 0; --i) {
        const double *a = x+i*k;
        double *ga = dx+i*k;
        for (int j = 0; j < n; ++j) {
            const double u = z[i*n+j];
            const float *row = w+j*k;
            double *dr = dw+j*k;
            for (int t = 0; t < k; ++t) {
                ga[t] += u*row[t];
                dr[t] += u*a[t];
            }
        }
    }
}
