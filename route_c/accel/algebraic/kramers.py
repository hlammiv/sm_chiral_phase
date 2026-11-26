"""Kramers halving of the exact trace.  Theta = W K, W = diag(sigma2, sigma2) (spin), K = complex conjugation
(p -> -p), is antiunitary with Theta^2 = -1, commutes with g5, and maps H(A) -> H(-A).  Hence on the free eps=+1
space Theta L5[A] Theta^-1 = L5[-A] = -L5[A] (odd order), and Im<Theta u, L u> = Im<u, L u> for every odd order.
Since Theta u lives at -p and is orthogonal to u, Im Tr L_odd = 2 * sum over probes at half of the momenta
(both a at each p in the half set H, H u -H = all; a self-conjugate momentum p = -p (odd L in the antiperiodic
axis: p = (0,0,0,pi) type) contributes one probe a=0 with weight 2).  Real parts (=0 identically for odd
orders) and even orders are NOT obtained.
half_probes(dims, apbc): probe indices (2*p_flat + a) for f5.Pert/PertFast.logdet_coeffs; returns V of the 2V.
usage (check): python3 -I kramers.py L0 L1 L2 L3 seed npole"""
import sys, os, numpy as np

def half_probes(dims, apbc=(0, 0, 0, 1)):
    dims = tuple(dims)
    n = np.stack(np.meshgrid(*[np.arange(L) for L in dims], indexing='ij'), -1).reshape(-1, 4)
    nm = n.copy()
    for m, L in enumerate(dims):
        nm[:, m] = (-n[:, m] - (1 if apbc[m] else 0)) % L        # index of -p
    i = np.ravel_multi_index(n.T, dims); j = np.ravel_multi_index(nm.T, dims)
    pr = []
    for a, b in zip(i, j):
        if a < b:
            pr += [2*a, 2*a+1]
        elif a == b:
            pr += [2*a]
    return np.array(sorted(pr))

if __name__ == '__main__':
    import time
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', '..'))
    from f5_fast import PertFast
    dims = tuple(int(a) for a in sys.argv[1:5]); seed, npole = int(sys.argv[5]), int(sys.argv[6])
    V = int(np.prod(dims)); hp = half_probes(dims); assert len(hp) == V, (len(hp), V)
    rng = np.random.default_rng(seed); A = rng.normal(size=(4,)+dims)*0.7      # generic (non-Landau) field
    P = PertFast(dims, npole=npole)
    t = time.time(); cf = P.logdet_coeffs(A, nb=8); t1 = time.time()-t
    t = time.time(); ch = P.logdet_coeffs(A, nb=8, probes=hp); t2 = time.time()-t
    print(f"dims={dims} V={V} probes full={2*V} half={len(hp)}  time {t1:.1f}s vs {t2:.1f}s")
    for m in range(5):
        print(f"  c{m+1}: full Im {cf[m].imag:+.15e}  2*half Im {2*ch[m].imag:+.15e}  rel {abs(2*ch[m].imag/cf[m].imag-1) if abs(cf[m].imag)>1e-12 else float('nan'):.2e}   (full Re {cf[m].real:+.3e})")
