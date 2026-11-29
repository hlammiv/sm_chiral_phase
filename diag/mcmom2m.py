"""[mcmom2m: mcmom2.py with the Wilson mass from env KC_M0, default -1]  [mcmom2: mcmom.py for the c5 term with per-sample momentum diagnostics; same sampler and estimator]
Output columns: est  s=sum khat^2  min khat^2  max khat^2  weight  |gamma|^2  then (lattice mode) the 20 integers n_i.

Diagrammatic <(4320 F5)^2> by Monte Carlo over PHOTON MOMENTA (no gauge-field configurations).

  <F5^2> = ||c5||^2 + ||c3||^2   (Wiener chaos; chaos-1 = 0 because the zero mode is removed)
  ||c5||^2 = 1/(5! V^5) sum_{k1..k5, sum=0, k_i!=0} E_eps |Ghat(k;eps)|^2 / prod khat_i^2
  ||c3||^2 = 600/V^3 sum_{k1..k3, sum=0} E_eps |T_C(k;eps)|^2 / prod khat_i^2,
             T_C = (1/V) sum_{q!=0} E_w Ghat(q,-q,k1,k2,k3; w, w*, eps1..3)/(120 qhat^2)
  Ghat = 5! x (symmetric multilinear tensor of F5) on plane waves = -i Chat (Re c5 = 0 identically on the lattice).
  eps_i = P_T(k_i) z_i (z real normal) reproduces the Landau-gauge propagator P_T/khat^2 of field().
Sampling: photon momenta from g(k) ~ 1/khat^2, channel mixture over which leg closes momentum conservation
(weight n Z^{n-1}/sum_j khat_j^2, bounded); q for the tadpole from g, two independent q for |T_C|^2.
Lattice mode ('L'): photon momenta on the periodic L-grid, fermion loop = exact sum over the L^4 grid
  (antiperiodic in axis 3) => unbiased estimate of the exact finite-volume number.
Infinite-volume mode ('inf'): continuous photon momenta, fermion loop = N^4 grid with a uniformly random offset
  (unbiased for the BZ integral); |gamma|^2 from two independent offsets (unbiased).
Outputs  M/V  (per-site density) and M  (for lattice mode) for 4320^2 x chaos term.
usage: python -I mcmom.py mode(L|inf) size(L or N) term(c5|c3) nsamp seed npole out
"""
import sys, time, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import gam5m as gam5; sys.modules["gam5"] = gam5      # Wilson mass from env KC_M0 (default -1)
import common as cm

mode, size, term = sys.argv[1], int(sys.argv[2]), sys.argv[3]
nsamp, seed, npole, out = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
rng = np.random.default_rng(seed)
POL = cm.pol_sphere if __import__('os').environ.get('KC_POL', 'gauss') == 'sphere' else cm.pol   # polarisation law (same covariance)
Q2 = 4320.0**2

if mode == 'L':
    L = size; dims = (L,)*4; V = L**4
    poles = gam5.poles_for(dims, npole)
    Pgrid = gam5.fermion_grid(dims)
    ng = np.stack(np.meshgrid(*[np.arange(L)]*4, indexing='ij'), -1).reshape(-1, 4)[1:]     # nonzero modes
    kg = 2*np.pi*ng/L; kh = cm.khat2(kg); gw = (1/kh)/(1/kh).sum(); Z = (1/kh).sum()       # Z_L = sum 1/khat^2
    def samp():
        i = rng.choice(len(ng), p=gw); return ng[i].copy()
    def tok(n): return 2*np.pi*n/L
    def close(nlist): return (-np.sum(nlist, 0)) % L
    def isnz(n): return np.any(n % L != 0)
    def gam(ks, eps):          # per-volume vertex gamma = Ghat/V  (exact lattice loop)
        return -1j*cm.chat(Pgrid, ks, eps, poles)/V
    def gam_pair(ks, eps):
        g = gam(ks, eps); return g, g    # exact: no quadrature noise
    Zn = Z/V                   # sum_k g-weight normalisation per volume: (1/V) sum 1/khat^2
else:
    N = size; V = None
    poles = gam5.poles_for(None, npole)
    base = gam5.fermion_grid((N,)*4, apbc=(0, 0, 0, 0))
    def samp(): return cm.sample_khat(rng)
    def tok(k): return k
    def close(klist): return cm.wrap(-np.sum(klist, 0))
    def isnz(k): return True
    def gam(ks, eps):
        P = base + rng.uniform(0, 2*np.pi/N, size=4)
        return -1j*cm.chat(P, ks, eps, poles)/N**4
    def gam_pair(ks, eps): return gam(ks, eps), gam(ks, eps)
    Zn = cm.ZLAT

def legs(n):
    """channel-mixture sample of n momenta summing to zero; returns list or None, and weight n Zn^{n-1}/sum khat^2"""
    j = rng.integers(n); others = [samp() for _ in range(n-1)]
    kj = close(others)
    if not isnz(kj):
        return None, 0.0
    ks = others[:j] + [kj] + others[j:]
    kk = np.array([tok(x) for x in ks])
    return kk, n*Zn**(n-1)/cm.khat2(kk).sum()

# Optional IR-emphasised momentum sampler for the c5 term (lattice mode), env KC_IR="gamma,s0,rho" (see common.ir_legs).
IR = __import__('os').environ.get('KC_IR')
if IR and mode == 'L' and term == 'c5':
    _draw = cm.ir_legs(L, rng, IR)
    def legs(n): return _draw()

vals = []; t0 = time.time()
with open(out, 'w') as fo:
    fo.write(f"# {' '.join(sys.argv[1:])}\n")
    for s in range(nsamp):
        if term == 'c5':
            kk, w = legs(5); diag = ''
            if kk is None:
                est = 0.0
            else:
                eps = np.array([POL(k, rng) for k in kk])
                g1, g2 = gam_pair(kk, eps)
                est = Q2/120*w*(g1*np.conj(g2)).real            # estimate of M5/V
                khs = cm.khat2(kk)
                diag = f" {khs.sum():.6e} {khs.min():.6e} {khs.max():.6e} {w:.6e} {(g1*np.conj(g2)).real:.6e}"
                if mode == 'L':
                    diag += ' ' + ' '.join(str(int(x)) for x in np.rint(kk*L/(2*np.pi)).astype(int).ravel() % L)
        else:
            kk, w = legs(3)
            if kk is None:
                est = 0.0
            else:
                eps = np.array([cm.pol(k, rng) for k in kk])
                gs = []
                for r in range(2):
                    q = tok(samp()); wq = cm.pol(q, rng)
                    ks5 = np.vstack([q, -q, kk]); e5 = np.vstack([wq, wq.conj(), eps])
                    gs.append(Zn*gam(ks5, e5)/120)                 # one-sample estimate of sigma = T_C/V
                est = Q2*600*w*(gs[0]*np.conj(gs[1])).real       # estimate of M3/V
        vals.append(est)
        fo.write(f"{est:+.8e}{diag if term == 'c5' else ''}\n"); fo.flush()
        if (s+1) % 25 == 0 or s == nsamp-1:
            a = np.array(vals); m, e = a.mean(), a.std(ddof=1)/np.sqrt(len(a))
            extra = f"  M = {m*V:.4g} +- {e*V:.2g}" if V else ""
            print(f"{s+1:5d}  M/V = {m:.5e} +- {e:.2e}{extra}   [{time.time()-t0:.0f}s]", flush=True)
