"""Chaos-3 part of M = <(4320 F5)^2> with the internal (tadpole) photon summed EXACTLY (engine.py) and the
polarisation average E_w done analytically (transverse projector); only the outer k1,k2,k3 (and the outer
polarisations eps_i = P_T(k_i) z_i, z real normal) are Monte Carlo, with the sampler of ../mcmom.py:
  k1, k2 (or the channel-mixture pair) ~ 1/khat^2, closing leg, weight w = 3 Zn^2 / sum_i khat_i^2,
  estimate of M3/V = 4320^2 * 600 * w * |sigma|^2      (|sigma|^2 >= 0, exact for the given k, eps)
Lattice mode  (mode L, size L):   exact finite-volume chaos-3 number (fermion antiperiodic in axis 3).
Inf mode      (mode inf, size N): continuous outer k (sampler common.sample_khat), inner fermion and photon
  sums = deterministic N^4 Riemann sums (fermion twist theta given by 'tw': 'a3' = (0,0,0,pi/N), 'a4' = pi/N all,
  'p' = 0), photon q != 0 on the periodic N-grid.  N-convergence checked separately (conv.py).
usage: python -I run.py mode size nsamp seed npole out [tw] [pol: gauss|rad] [dtype: c128|c64]
  pol=rad: eps = sum_a s_a u_a(k), s_a = +-1, u_a orthonormal transverse basis (E eps eps^dag = P_T, lower variance)
Output: one line per sample: est(M3/V) |sigma|^2 w sigma.re sigma.im  n/k (12 numbers)  seconds
"""
import sys, os, time, numpy as np
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..')); sys.path.insert(0, _here)
import gam5, common as cm
from engine6 import Engine6

Q2 = 4320.0**2

def radpol(k, rng):
    P = cm.proj(k); ev, U = np.linalg.eigh(P)
    u = U[:, ev > 0.5]
    return u @ rng.choice([-1.0, 1.0], size=u.shape[1])

def twist(tw, N):
    return {'a3': (0, 0, 0, np.pi/N), 'a4': (np.pi/N,)*4, 'p': (0, 0, 0, 0)}[tw]

if __name__ == '__main__':
    mode, size = sys.argv[1], int(sys.argv[2])
    nsamp, seed, npole, out = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    tw = sys.argv[7] if len(sys.argv) > 7 else 'a3'
    polm = sys.argv[8] if len(sys.argv) > 8 else 'gauss'
    dt = {'c128': np.complex128, 'c64': np.complex64}[sys.argv[9] if len(sys.argv) > 9 else 'c128']
    rng = np.random.default_rng(seed)
    if mode == 'L':
        L = size; dims = (L,)*4; V = L**4
        poles = gam5.poles_for(dims, npole); E = Engine6(L, (0, 0, 0, np.pi/L), poles, dtype=dt)
        ng = np.stack(np.meshgrid(*[np.arange(L)]*4, indexing='ij'), -1).reshape(-1, 4)[1:]
        kh = cm.khat2(2*np.pi*ng/L); gw = (1/kh)/(1/kh).sum(); Zn = (1/kh).sum()/V
        samp = lambda: ng[rng.choice(len(ng), p=gw)].copy()
        tok = lambda n: 2*np.pi*n/L
        close = lambda nl: (-np.sum(nl, 0)) % L
        isnz = lambda n: np.any(n % L != 0)
    else:
        N = size; V = None
        poles = gam5.poles_for(None, npole); E = Engine6(N, twist(tw, N), poles, dtype=dt)
        samp = lambda: cm.sample_khat(rng)
        tok = lambda k: k
        close = lambda kl: cm.wrap(-np.sum(kl, 0))
        isnz = lambda k: True
        Zn = cm.ZLAT
    vals = []; t0 = time.time()
    with open(out, 'w') as fo:
        fo.write(f"# {' '.join(sys.argv[1:])}  Zn={Zn:.10g}\n"); fo.flush()
        for s in range(nsamp):
            ts = time.time()
            j = rng.integers(3); others = [samp() for _ in range(2)]
            kj = close(others)
            raw = others[:j] + [kj] + others[j:]
            eps = None
            if not isnz(kj):
                est = 0.0; s2 = 0.0; w = 0.0; sg = 0j
            else:
                kk = np.array([tok(x) for x in raw])
                w = 3*Zn**2/cm.khat2(kk).sum()
                eps = np.array([cm.pol(k, rng) if polm == 'gauss' else radpol(k, rng) for k in kk])
                sg = E.sigma(kk, eps); s2 = abs(sg)**2
                est = Q2*600*w*s2
            vals.append(est)
            kstr = ' '.join(f"{x:.10g}" for x in np.ravel(raw))
            fo.write(f"{est:+.10e} {s2:.10e} {w:.8e} {sg.real:+.10e} {sg.imag:+.10e} {kstr} {time.time()-ts:.1f}\n"); fo.flush()
            a = np.array(vals); m = a.mean(); e = a.std(ddof=1)/np.sqrt(len(a)) if len(a) > 1 else 0
            extra = f"  M3 = {m*V:.4g} +- {e*V:.2g}" if V else ""
            print(f"{s+1:5d}  M3/V = {m:.5e} +- {e:.2e}{extra}   [{time.time()-t0:.0f}s]", flush=True)
