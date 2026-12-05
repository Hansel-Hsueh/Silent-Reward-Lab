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
        // Two output rows reuse each packed input load. Four independent
        // accumulation chains hide add latency without reassociating any dot.
        int j = 0;
        for (; j+1 < n; j += 2) {
            const float *row = w+j*k;
            v128_t ab0 = wasm_f64x2_splat(0), cd0 = ab0, ab1 = ab0, cd1 = ab0;
            for (int t = 0; t < k; ++t) {
                v128_t ab = wasm_v128_load(pack+4*t), cd = wasm_v128_load(pack+4*t+2);
                v128_t w0 = wasm_f64x2_splat((double)row[t]);
                v128_t w1 = wasm_f64x2_splat((double)row[k+t]);
                ab0 = wasm_f64x2_add(ab0, wasm_f64x2_mul(w0, ab));
                cd0 = wasm_f64x2_add(cd0, wasm_f64x2_mul(w0, cd));
                ab1 = wasm_f64x2_add(ab1, wasm_f64x2_mul(w1, ab));
                cd1 = wasm_f64x2_add(cd1, wasm_f64x2_mul(w1, cd));
            }
            wasm_v128_store(out+j, wasm_i64x2_shuffle(ab0, ab1, 0, 2));
            wasm_v128_store(out+n+j, wasm_i64x2_shuffle(ab0, ab1, 1, 3));
            wasm_v128_store(out+2*n+j, wasm_i64x2_shuffle(cd0, cd1, 0, 2));
            wasm_v128_store(out+3*n+j, wasm_i64x2_shuffle(cd0, cd1, 1, 3));
        }
        if (j < n) {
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

// Store 8 output channels together, once per frozen matrix. Dot products
// then vectorize across output channels (no horizontal sum, even with one token).
void pack_panel8(const float *w, double *panel, int k, int n) {
    for (int j = 0; j < n; j += 8)
        for (int t = 0; t < k; ++t)
            for (int l = 0; l < 8; ++l)
                panel[(j*k)+8*t+l] = w[(j+l)*k+t];
}

void forward_panel8(const double *x, const double *panel, double *y, int count, int k, int n) {
    for (int i = 0; i < count; i += 2) {
        const double *a = x+i*k;
        const double *b = i+1<count ? a+k : a;
        for (int j = 0; j < n; j += 8) {
            v128_t sa[4], sb[4];
            #pragma clang loop unroll(full)
            for (int l = 0; l < 4; ++l) sa[l] = sb[l] = wasm_f64x2_splat(0);
            const double *row = panel+j*k;
            for (int t = 0; t < k; ++t) {
                v128_t u = wasm_f64x2_splat(a[t]), v = wasm_f64x2_splat(b[t]);
                #pragma clang loop unroll(full)
                for (int l = 0; l < 4; ++l) {
                    v128_t w = wasm_v128_load(row+8*t+2*l);
                    sa[l] = wasm_f64x2_add(sa[l], wasm_f64x2_mul(w,u));
                    sb[l] = wasm_f64x2_add(sb[l], wasm_f64x2_mul(w,v));
                }
            }
            #pragma clang loop unroll(full)
            for (int l = 0; l < 4; ++l) {
                wasm_v128_store(y+i*n+j+2*l,sa[l]);
                if (i+1<count) wasm_v128_store(y+(i+1)*n+j+2*l,sb[l]);
            }
        }
    }
}

// v/g are already resident for the whole reverse frame. Keep the token order
// and legacy combined update: shared key/value adjoints must accumulate twice.
void attention_reverse(const double *v, double *g, int y, int q,
                       const int *keys, const int *values, int count, int n,
                       int heads, int ps, double norm, int legacy) {
    int dim = n/heads;
    for (int head = 0; head < heads; ++head) {
        int lo = head*dim, hi = lo+dim;
        for (int j = 0; j < count; ++j) {
            int key = keys[j], value = values[j];
            double prob = v[ps+head*count+j], dot = 0;
            for (int k = lo; k < hi; ++k)
                dot += g[y+k]*(v[value+k]-v[y+k]);
            double ds = (prob*norm)*dot;
            if (legacy) for (int k = lo; k < hi; ++k) {
                g[key+k] += prob*g[y+k]+ds*v[q+k];
                g[q+k] += ds*v[key+k];
            } else for (int k = lo; k < hi; ++k) {
                g[q+k] += ds*v[key+k]; g[key+k] += ds*v[q+k]; g[value+k] += prob*g[y+k];
            }
        }
    }
}

// A scalar projection is common in sparse embeddings and the route DAG.
void reverse_one(const double *restrict a, const float *restrict w, const double *restrict z,
                 double *restrict ga, double *restrict dw, int k, int n) {
    for (int j = 0; j < n; ++j) {
        const double u = z[j];
        const float *row = w+j*k;
        double *dr = dw+j*k;
        for (int t = 0; t < k; ++t) {
            ga[t] += u*row[t];
            dr[t] += u*a[t];
        }
    }
}

// For wider batches keep a tile of dW in registers across all tokens, and
// dX across all output rows. Only valid for mutually disjoint x/dx rows.
// The descending token and ascending output-row reductions remain unchanged.
static void reverse_tiles(const double *x, const float *w, const double *z, double *dx,
                          double *dw, const int *refs, int count, int k, int n) {
    for (int j = 0; j < n; ++j) {
        for (int t = 0; t < k; t += 8) {
            double *dr = dw+j*k+t;
            v128_t a = wasm_v128_load(dr), b = wasm_v128_load(dr+2);
            v128_t c = wasm_v128_load(dr+4), d = wasm_v128_load(dr+6);
            for (int i = count-1; i >= 0; --i) {
                const double *v = x+refs[i]+t;
                v128_t u = wasm_f64x2_splat(z[i*n+j]);
                a = wasm_f64x2_add(a, wasm_f64x2_mul(u, wasm_v128_load(v)));
                b = wasm_f64x2_add(b, wasm_f64x2_mul(u, wasm_v128_load(v+2)));
                c = wasm_f64x2_add(c, wasm_f64x2_mul(u, wasm_v128_load(v+4)));
                d = wasm_f64x2_add(d, wasm_f64x2_mul(u, wasm_v128_load(v+6)));
            }
            wasm_v128_store(dr,a); wasm_v128_store(dr+2,b);
            wasm_v128_store(dr+4,c); wasm_v128_store(dr+6,d);
        }
    }
    for (int i = 0; i < count; i += 2) {
        // For an odd tail both lanes compute the same value; store it just once.
        int other = i+1 < count ? i+1 : i;
        for (int t = 0; t < k; t += 8) {
            double *a = dx+refs[i]+t, *b = dx+refs[other]+t;
            v128_t ga[4], gb[4];
            #pragma clang loop unroll(full)
            for (int l = 0; l < 4; ++l) {
                ga[l] = wasm_v128_load(a+2*l); gb[l] = wasm_v128_load(b+2*l);
            }
            for (int j = 0; j < n; ++j) {
                const float *row = w+j*k+t;
                v128_t u = wasm_f64x2_splat(z[i*n+j]), v = wasm_f64x2_splat(z[other*n+j]);
                #pragma clang loop unroll(full)
                for (int l = 0; l < 4; ++l) {
                    v128_t weight = wasm_f64x2_promote_low_f32x4(wasm_v128_load64_zero(row+2*l));
                    ga[l] = wasm_f64x2_add(ga[l], wasm_f64x2_mul(u, weight));
                    gb[l] = wasm_f64x2_add(gb[l], wasm_f64x2_mul(v, weight));
                }
            }
            #pragma clang loop unroll(full)
            for (int l = 0; l < 4; ++l) {
                wasm_v128_store(a+2*l,ga[l]);
                if (other != i) wasm_v128_store(b+2*l,gb[l]);
            }
        }
    }
}

void linear_reverse(const double *x, const float *w, const double *z, double *dx,
                    double *dw, const int *refs, int count, int k, int n, int disjoint) {
    if (disjoint && k%8 == 0 && count >= 8 && n >= 16) {
        reverse_tiles(x,w,z,dx,dw,refs,count,k,n);
        return;
    }
    int i = count-1;
    for (; disjoint && i >= 3; i -= 4) {
        const double *a = x+refs[i], *b = x+refs[i-1], *c = x+refs[i-2], *d = x+refs[i-3];
        double *ga = dx+refs[i], *gb = dx+refs[i-1], *gc = dx+refs[i-2], *gd = dx+refs[i-3];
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
    // Repeated/overlapping input ranges and the tail must visit tokens in order.
    for (; i >= 0; --i)
        reverse_one(x+refs[i], w, z+i*n, dx+refs[i], dw, k, n);
}
