// stable PC skeleton with Fisher z for many graphs; for sizing on made-up data only (checked against pc331.skeletons)
#include <math.h>
#include <string.h>
#define P 16
typedef struct { int p, d; double lim; const unsigned *adj; unsigned *next; double c[P][P * P]; } W;
static void leaf(W *w, unsigned S, const double *c) {
    int p = w->p;
    for (int i = 0; i < p; i++) {
        if (S >> i & 1) continue;
        for (int j = i + 1; j < p; j++) {
            if (S >> j & 1) continue;
            if (!(w->adj[i] >> j & 1)) continue;
            if ((S & ~w->adj[i]) && (S & ~w->adj[j])) continue;
            double r = c[i * p + j];
            if (r * r < w->lim * c[i * p + i] * c[j * p + j]) { w->next[i] &= ~(1u << j); w->next[j] &= ~(1u << i); }
        }
    }
}
static void go(W *w, unsigned S, int size, int from, const double *c) {
    int p = w->p;
    if (size == w->d) { leaf(w, S, c); return; }
    for (int k = from; k < p; k++) {
        unsigned T = S | 1u << k; int ok = 0;
        for (int i = 0; i < p && !ok; i++) ok = !(T & ~w->adj[i]);
        if (!ok) continue;
        double *n = w->c[size];
        double inv = 1 / c[k * p + k];
        for (int i = 0; i < p; i++) { double f = c[i * p + k] * inv; for (int j = i; j < p; j++) n[i * p + j] = c[i * p + j] - f * c[k * p + j]; }
        for (int i = 0; i < p; i++) for (int j = 0; j < i; j++) n[i * p + j] = n[j * p + i];
        go(w, T, size + 1, k + 1, n);
    }
}
void skeletons(const double *corr, long graphs, int p, int n, double crit, unsigned *out) {
    W w; w.p = p;
    for (long g = 0; g < graphs; g++) {
        unsigned adj[P], next[P];
        for (int i = 0; i < p; i++) adj[i] = ((1u << p) - 1) & ~(1u << i);
        for (int d = 0; d < p - 1; d++) {
            int most = 0;
            for (int i = 0; i < p; i++) { int b = __builtin_popcount(adj[i]); if (b > most) most = b; }
            if (most <= d) break;
            double t = tanh(crit / sqrt(n - d - 3.0));
            memcpy(next, adj, sizeof adj);
            w.d = d; w.lim = t * t; w.adj = adj; w.next = next;
            go(&w, 0, 0, 0, corr + g * p * p);
            memcpy(adj, next, sizeof adj);
        }
        memcpy(out + g * p, adj, p * sizeof(unsigned));
    }
}
