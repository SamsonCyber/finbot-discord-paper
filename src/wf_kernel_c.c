/*
 * Walk-forward kernel — C hot loop for production signal evaluation.
 *
 * Replaces the inner loops in production_signals.generate_signal_for_symbol
 * with compiled C. Called from Python via ctypes.
 *
 * Compile:
 *   gcc -O3 -shared -o wf_kernel_c.dll wf_kernel_c.c -lm   (Windows)
 *   gcc -O3 -shared -fPIC -o wf_kernel_c.so wf_kernel_c.c -lm  (Linux)
 *
 * All arrays are flat double* with explicit dimensions.
 * No heap allocation — everything operates on caller-provided buffers.
 */

#include <math.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

/* ── rank_signals ──────────────────────────────────────────────────────
 *
 * For each of n_sigs signals, compute overall HR, long HR, short HR
 * over the training window [start, train_end).
 *
 * sig_matrix:  flat (n_bars × n_sigs) row-major. sig_matrix[i*n_sigs + j] = signal j at bar i.
 * fwd_ret:     flat (n_bars,). forward returns.
 * start:       first bar index to evaluate (tr_s + warmup).
 * train_end:   exclusive end of training window.
 * n_sigs:      number of signals.
 * out_hr:      output (n_sigs,). overall hit rate per signal.
 * out_long_hr: output (n_sigs,). long hit rate.
 * out_short_hr: output (n_sigs,). short hit rate.
 */
EXPORT void rank_signals(
    const double *sig_matrix,
    const double *fwd_ret,
    int start,
    int train_end,
    int n_sigs,
    int n_bars,
    double *out_hr,
    double *out_long_hr,
    double *out_short_hr
) {
    for (int j = 0; j < n_sigs; j++) {
        int correct = 0, total = 0;
        int lc = 0, lt = 0, sc = 0, st = 0;

        for (int i = start; i < train_end; i++) {
            double sv = sig_matrix[i * n_sigs + j];
            double rv = fwd_ret[i];

            if (fabs(sv) <= 1e-6 || fabs(rv) <= 1e-8)
                continue;

            total++;
            if (sv * rv > 0) correct++;

            if (sv > 0) {
                lt++;
                if (rv > 0) lc++;
            } else {
                st++;
                if (rv < 0) sc++;
            }
        }

        out_hr[j] = (total >= 10) ? (double)correct / total : 0.5;
        out_long_hr[j] = (lt >= 5) ? (double)lc / lt : 0.5;
        out_short_hr[j] = (st >= 5) ? (double)sc / st : 0.5;
    }
}


/* ── compute_weighted_votes ────────────────────────────────────────────
 *
 * For each bar in [start, train_end), compute the weighted vote from
 * sign(signal) × weight and store in out_wv.
 * Also compute direction (sign of wv), bullish count, bearish count,
 * nonzero count per bar.
 *
 * sig_matrix:  flat (n_bars × n_sigs).
 * weights:     flat (n_sigs,).
 * out_wv:      output (n_bars,). weighted vote magnitude.
 * out_dir:     output (n_bars,). direction: +1, -1, or 0.
 * out_bull:    output (n_bars,). count of signals > 0.
 * out_bear:    output (n_bars,). count of signals < 0.
 * out_nonzero: output (n_bars,). count of |signal| > 0.5.
 */
EXPORT void compute_weighted_votes(
    const double *sig_matrix,
    const double *weights,
    int start,
    int end,
    int n_sigs,
    int n_bars,
    double *out_wv,
    double *out_dir,
    int *out_bull,
    int *out_bear,
    int *out_nonzero
) {
    for (int i = start; i < end; i++) {
        double wv = 0;
        int bull = 0, bear = 0, nz = 0;
        for (int j = 0; j < n_sigs; j++) {
            double sv = sig_matrix[i * n_sigs + j];
            double s = (sv > 0) ? 1.0 : (sv < 0) ? -1.0 : 0.0;
            wv += s * weights[j];
            if (s > 0) bull++;
            else if (s < 0) bear++;
            if (fabs(sv) > 0.5) nz++;
        }
        out_wv[i] = wv;
        out_dir[i] = (wv > 0) ? 1.0 : (wv < 0) ? -1.0 : 0.0;
        out_bull[i] = bull;
        out_bear[i] = bear;
        out_nonzero[i] = nz;
    }
}


/* ── evaluate_training_window ──────────────────────────────────────────
 *
 * Full gated training accuracy evaluation. Applies:
 *   1. Min agreement gate
 *   2. Conviction threshold gate
 *   3. Direction filter gate
 *   4. VIX quintile gate
 *   5. Autocorrelation gate (50-bar lookback)
 *   6. Trend confirmation gate (5/10/20-bar returns)
 *
 * Returns (correct, total) via output pointers.
 *
 * Parameters:
 *   wv, dir, bull, bear, nonzero: precomputed from compute_weighted_votes
 *   fwd_ret:     forward returns array
 *   vix_arr:     VIX values per bar
 *   log_ret:     log returns per bar
 *   prices:      price array per bar
 *   vix_quints:  4 VIX percentile thresholds (flat array, len=4)
 *   good_vix_q:  5-element boolean: good_vix_q[q] = 1 if quintile q is good
 *   n_good_q:    count of good quintiles (if 5, skip VIX filter)
 *   conv_thresh: conviction threshold
 *   allowed_dir: 0=both, 1=long only, -1=short only
 *   min_agree:   minimum signal agreement count
 *   start, train_end: window bounds
 *   n_bars:      total bar count
 *   out_correct, out_total: output
 */
EXPORT void evaluate_training_window(
    const double *wv,
    const double *dir,
    const int *bull,
    const int *bear,
    const int *nonzero,
    const double *fwd_ret,
    const double *vix_arr,
    const double *log_ret,
    const double *prices,
    const double *vix_quints,
    const int *good_vix_q,
    int n_good_q,
    double conv_thresh,
    int allowed_dir,
    int min_agree,
    int start,
    int train_end,
    int n_bars,
    int *out_correct,
    int *out_total
) {
    int correct = 0, total = 0;

    for (int i = start; i < train_end; i++) {
        /* Gate 1: min agreement */
        if (nonzero[i] < min_agree) continue;
        int agree = (bull[i] > bear[i]) ? bull[i] : bear[i];
        if (agree < min_agree) continue;

        /* Gate 2: conviction */
        if (fabs(wv[i]) < conv_thresh) continue;

        /* Gate 3: direction filter */
        if (allowed_dir == 1 && dir[i] < 0) continue;
        if (allowed_dir == -1 && dir[i] > 0) continue;

        /* Gate 4: VIX quintile */
        if (n_good_q < 5) {
            double v = vix_arr[i];
            int qi = 0;
            for (int t = 0; t < 4; t++) {
                if (v > vix_quints[t]) qi++;
            }
            if (!good_vix_q[qi]) continue;
        }

        /* Gate 5: autocorrelation (50-bar lookback) */
        if (i >= 51) {
            /* Compute autocorrelation of log_ret[i-50:i] */
            double sum_x = 0, sum_y = 0, sum_xx = 0, sum_yy = 0, sum_xy = 0;
            int ac_n = 49;
            for (int k = i - 50; k < i - 1; k++) {
                double x = log_ret[k];
                double y = log_ret[k + 1];
                sum_x += x;
                sum_y += y;
                sum_xx += x * x;
                sum_yy += y * y;
                sum_xy += x * y;
            }
            double mean_x = sum_x / ac_n;
            double mean_y = sum_y / ac_n;
            double var_x = sum_xx / ac_n - mean_x * mean_x;
            double var_y = sum_yy / ac_n - mean_y * mean_y;
            if (var_x > 1e-16 && var_y > 1e-16) {
                double cov = sum_xy / ac_n - mean_x * mean_y;
                double ac = cov / sqrt(var_x * var_y);
                if (isnan(ac) || fabs(ac) < 0.05) continue;
            }
        }

        /* Gate 6: trend confirmation (5/10/20-bar returns) */
        if (i >= 20) {
            double r5 = (prices[i] - prices[i - 5]) / prices[i - 5];
            double r10 = (prices[i] - prices[i - 10]) / prices[i - 10];
            double r20 = (prices[i] - prices[i - 20]) / prices[i - 20];
            if (dir[i] > 0 && !(r5 > 0 || r10 > 0 || r20 > 0)) continue;
            if (dir[i] < 0 && !(r5 < 0 || r10 < 0 || r20 < 0)) continue;
        }

        /* Count hit */
        double actual = fwd_ret[i];
        if (fabs(actual) > 1e-8) {
            total++;
            if (dir[i] * actual > 0) correct++;
        }
    }

    *out_correct = correct;
    *out_total = total;
}


/* ── compute_conviction_threshold ──────────────────────────────────────
 *
 * Compute the 60th percentile of abs(weighted_vote) for bars where
 * abs(wv) > 0.01. Uses selection algorithm (quickselect) to avoid
 * full sort.
 */
static void swap_d(double *a, double *b) { double t = *a; *a = *b; *b = t; }

static double quickselect(double *arr, int n, int k) {
    if (n == 1) return arr[0];
    double pivot = arr[n / 2];
    int lo = 0, hi = n - 1, eq = 0;
    /* 3-way partition */
    double *tmp = arr;  /* in-place */
    int i = 0;
    while (i <= hi) {
        if (tmp[i] < pivot) { swap_d(&tmp[i], &tmp[lo]); lo++; i++; }
        else if (tmp[i] > pivot) { swap_d(&tmp[i], &tmp[hi]); hi--; }
        else { i++; }
    }
    if (k < lo) return quickselect(arr, lo, k);
    if (k > hi) return quickselect(arr + hi + 1, n - hi - 1, k - hi - 1);
    return pivot;
}

EXPORT double compute_conviction_threshold(
    const double *wv,
    int start,
    int end,
    double *scratch,    /* caller-provided buffer, size >= (end - start) */
    int *out_count
) {
    int count = 0;
    for (int i = start; i < end; i++) {
        double v = fabs(wv[i]);
        if (v > 0.01) {
            scratch[count++] = v;
        }
    }
    *out_count = count;
    if (count == 0) return 0.0;

    int k = (int)(count * 0.6);
    if (k >= count) k = count - 1;
    return quickselect(scratch, count, k);
}
