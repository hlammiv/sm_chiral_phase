"""Locality of the gauge variation of the WB order-5 phase F = 4320 * 2 Im c5 (half probes).
Field A: Gaussian links supported on the 2^4 block {0,1}^4 of an L^4 lattice (zero elsewhere).
At site x0 = (d,0,0,0) put either
  gauge: B = grad(omega), omega = delta_{x,x0}  (A_mu(x0 - mu) += 1, A_mu(x0) -= 1)
  ctrl : B = Gaussian links on the 4 links leaving x0 (a generic, non-gauge perturbation)
and measure the multilinear coefficient G(d) = 5 Gamma(A,A,A,A,B) by central difference
  [F(A + eps B) - F(A - eps B)] / (2 eps)        (error O(eps^2), eps = 1e-4, complex128).
A gauge-invariant phase has G_gauge = 0 identically.  If the WB gauge breaking is local, G_gauge(d) falls off
exponentially with d; the control shows how a generic (physical, non-local) amplitude falls off.
usage: python3 -I gauge_loc.py L nconf nproc [npole=8] [seed=4242]"""
import sys, os, time, numpy as np
from multiprocessing import Pool
here = os.path.dirname(os.path.abspath(__file__))
for d in ('../impl_hw', '../algebraic', '../..'):
    sys.path.insert(0, os.path.normpath(os.path.join(here, d)))
from f5_wide import PertWide
from kramers import half_probes

L, nconf, nproc = (int(a) for a in sys.argv[1:4])
npole = int(sys.argv[4]) if len(sys.argv) > 4 else 8
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 4242
dims = (L,)*4; EPS = 1e-4
HP = half_probes(dims); _P = None

def F(W):
    global _P
    if _P is None:
        _P = PertWide(dims, npole=npole, dtype=np.complex128)
    return 4320*2*_P.logdet_coeffs(W, nb=32, probes=HP)[4].imag

def fields():
    rng = np.random.default_rng(seed); out = []
    for c in range(nconf):
        A = np.zeros((4,) + dims); A[:, :2, :2, :2, :2] = rng.normal(size=(4, 2, 2, 2, 2))
        Bs = {}
        for d in range(L//2 + 1):
            x0 = (d % L, 0, 0, 0)
            G = np.zeros((4,) + dims)
            for m in range(4):
                xm = list(x0); xm[m] = (xm[m] - 1) % L
                G[(m,) + tuple(xm)] += 1.0; G[(m,) + x0] -= 1.0
            C = np.zeros((4,) + dims); C[(slice(None),) + x0] = rng.normal(size=4)
            Bs[('gauge', d)] = G; Bs[('ctrl', d)] = C
        out.append((A, Bs))
    return out

def work(job):
    c, kind, d, sgn, W = job
    t = time.time(); f = F(W)
    return c, kind, d, sgn, f, time.time() - t

if __name__ == '__main__':
    FL = fields(); jobs = []
    for c, (A, Bs) in enumerate(FL):
        jobs.append((c, 'base', -1, 0, A))
        for (kind, d), B in Bs.items():
            for sgn in (+1, -1):
                jobs.append((c, kind, d, sgn, A + sgn*EPS*B))
    print(f"# gauge_loc L={L} nconf={nconf} npole={npole} seed={seed} eps={EPS} jobs={len(jobs)}", flush=True)
    res = {}
    with Pool(nproc) as pool:
        for c, kind, d, sgn, f, dt in pool.imap_unordered(work, jobs):
            res[(c, kind, d, sgn)] = f
            print(f"eval conf {c} {kind} d={d} sgn={sgn:+d} F={f:+.15e} [{dt:.0f}s]", flush=True)
    for c in range(nconf):
        print(f"conf {c}: F(A) = {res[(c, 'base', -1, 0)]:+.6e}")
        for d in range(L//2 + 1):
            g = {k: (res[(c, k, d, 1)] - res[(c, k, d, -1)])/(2*EPS) for k in ('gauge', 'ctrl')}
            print(f"  d={d}: G_gauge = {g['gauge']:+.6e}   G_ctrl = {g['ctrl']:+.6e}   ratio = {abs(g['gauge'])/max(abs(g['ctrl']), 1e-300):.3e}")
