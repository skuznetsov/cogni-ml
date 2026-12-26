// Offline helpers for the matrix-local LUT8 format. No runtime or GPU code.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// Fit each 32-weight group independently to obtain robust initial clusters.
// Retain the best weighted error over several clipped initializations.
extern "C" void lut8_group_seeds(const float *x, const float *weight,
                                 float *seeds, int64_t groups) {
    for (int64_t g = 0; g < groups; ++g) {
        const float *z = x + 32*g, *w = weight + 32*g;
        double lo = z[0], hi = z[0], mass = 0, sum = 0;
        for (int k = 0; k < 32; ++k) {
            lo = std::min(lo, double(z[k])); hi = std::max(hi, double(z[k]));
            mass += w[k]; sum += double(w[k])*z[k];
        }
        const double mean = sum / mass, mid = (lo + hi)*0.5;
        double best = INFINITY, best_d = 0, best_m = 0;
        constexpr double fractions[] = {1.0, 0.9, 0.75, 0.6};
        for (int init = 0; init < 4; ++init) {
            const double frac = fractions[init];
            const double center = init < 2 ? mid : mean;
            double d = std::max((hi-lo)*frac/15, 0x1p-14);
            double m = 7.5*d-center;
            for (int it = 0; it < 4; ++it) {
                double qsum = 0, qqsum = 0, qzsum = 0, err = 0;
                for (int k = 0; k < 32; ++k) {
                    double q = std::clamp(std::nearbyint((z[k]+m)/d), 0.0, 15.0);
                    double e = q*d-m-z[k];
                    err += w[k]*e*e;
                    qsum += w[k]*q; qqsum += w[k]*q*q; qzsum += w[k]*q*z[k];
                }
                if (err < best) { best = err; best_d = d; best_m = m; }
                double det = qqsum-qsum*qsum/mass;
                if (det <= 1e-20) break;
                double next_d = (qzsum-qsum*sum/mass)/det;
                if (!(next_d > 0x1p-14)) break;
                d = next_d; m = (d*qsum-sum)/mass;
            }
        }
        seeds[3*g] = float(best_d);
        seeds[3*g+1] = float(7.5*best_d-best_m);
        seeds[3*g+2] = float(mass);
    }
}

// Enumerate legal indices and codes with the supplied per-weight metric.
extern "C" void lut8_encode(const float *x, const float *weight, const float *lut,
                            uint8_t *idx, uint8_t *codes, int64_t groups) {
    for (int64_t g = 0; g < groups; ++g) {
        const float *z = x+32*g, *w = weight+32*g;
        float best = INFINITY;
        int pick = 0;
        for (int i = 0; i < 256; ++i) {
            float d = lut[2*i], m = lut[2*i+1], inv = 1.0f/d;
            float err = 0;
            #pragma clang loop vectorize(enable)
            for (int k = 0; k < 32; ++k) {
                float q = fminf(15.0f, fmaxf(0.0f, nearbyintf((z[k]+m)*inv)));
                float e = z[k]-(q*d-m);
                err += w[k]*e*e;
            }
            if (err < best) { best = err; pick = i; }
        }
        idx[g] = uint8_t(pick);
        float d = lut[2*pick], m = lut[2*pick+1], inv = 1.0f/d;
        for (int k = 0; k < 32; ++k)
            codes[32*g+k] = uint8_t(fminf(15.0f, fmaxf(0.0f, nearbyintf((z[k]+m)*inv))));
    }
}

// Per-entry normal equations for table fitting and the exact weighted error.
// The optional gradient is one half of the actual output-loss gradient.
extern "C" double lut8_stats(const float *x, const float *weight, const float *lut,
                             const uint8_t *idx, const uint8_t *codes,
                             const float *gradient, double reg, int64_t groups,
                             double *stats) {
    std::memset(stats, 0, 5*256*sizeof(double));
    double loss = 0;
    for (int64_t g = 0; g < groups; ++g) {
        int i = idx[g]; double d = lut[2*i], m = lut[2*i+1];
        double a = 0, b = 0, c = 0, gd = 0, gm = 0;
        for (int k = 0; k < 32; ++k) {
            int j = 32*g+k; double q = codes[j], w = weight[j];
            double e = d*q-m-x[j];
            loss += w*e*e;
            double grad = (gradient ? gradient[j] : 0) + reg*w*e;
            a += w*q*q; b -= w*q; c += w;
            gd += grad*q; gm -= grad;
        }
        stats[5*i] += a; stats[5*i+1] += b; stats[5*i+2] += c;
        stats[5*i+3] += gd; stats[5*i+4] += gm;
    }
    return loss;
}
