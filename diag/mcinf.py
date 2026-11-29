"""[mcinf] c5 = lim S5/V directly in INFINITE VOLUME, with an IR-emphasised sampler for continuous photon momenta.

  c5 = (Q^2/5!) int prod_{i=1..4} d^4k_i/(2pi)^4  E_eps |gamma(k; eps)|^2 / prod_{i=1..5} khat_i^2,   k5 = -(k1+..+k4)   (mcmom2.py, mode 'inf').
gamma: fermion loop on an N^4 grid with a uniformly random offset (unbiased for the Brillouin-zone integral for any N);
|gamma|^2 from two independent offsets (unbiased).  Base density p: channel mixture (four momenta from 1/(ZLAT khat^2),
the fifth closes, at a random slot), weight 5 ZLAT^4/s, s = sum_i khat_i^2 (bounded).
IR sampler (env KC_IR="gamma,s0,rho", as common.ir_legs on the lattice): q = (1-rho) p + rho p phi(s)/Z_phi, phi = (s+s0)^-gamma,
weight = [5 ZLAT^4/s]/((1-rho) + rho phi/Z_phi) <= base weight/(1-rho);  p phi/Z_phi by rejection from p, Z_phi = E_p[phi] by Monte Carlo.
usage: python -I mcinf.py N nsamp seed npole out        (python -I mcinf.py wtest nsamp seed: sampler check only, E[w] vs the exact value)
Output columns: est (c5 sample)  s  min khat^2  max khat^2  weight  Re(g1 conj g2)  |g1|^2  |g2|^2  [loop grid N if KC_FINE is set]"""
import sys, time, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get('KC_M0'):                 # Wilson mass other than -1: gam5m reads KC_M0 (as mcmom_m.py)
    import gam5m; sys.modules['gam5'] = gam5m
import common as cm
WTEST = sys.argv[1] == 'wtest'
N = 0 if WTEST else int(sys.argv[1]); nsamp, seed = int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed); Q2 = 4320.0**2; Zn = cm.ZLAT
DINF = 8.94759881e-05      # int prod_4 d^4k/(2pi)^4 1/prod_5 khat^2 = sum_x G(x)^5 (soft1_tests.py), for the sampler check

def khat_batch(m):
    """m momenta in [-pi,pi)^4 with density 1/(ZLAT khat^2) (vectorised version of common.sample_khat)"""
    out = np.empty((0, 4))
    while len(out) < m:
        n = int(2.2*(m - len(out))) + 64
        d = rng.normal(size=(n, 4)); k = (2*np.pi*np.sqrt(rng.random(n))/np.linalg.norm(d, axis=1))[:, None]*d
        k = k[np.abs(k).max(1) < np.pi]
        k = k[rng.random(len(k)) < 4*(k**2).sum(1)/(np.pi**2*cm.khat2(k))]
        out = np.vstack([out, k])
    return out[:m]
PERM = np.array([list(range(j)) + [4] + list(range(j, 4)) for j in range(5)])
def batch(m):
    o = khat_batch(4*m).reshape(m, 4, 4); c = cm.wrap(-o.sum(1)); j = rng.integers(5, size=m)
    full = np.concatenate([o, c[:, None, :]], 1)[np.arange(m)[:, None], PERM[j]]              # closure moved to slot j
    return full, cm.khat2(full).sum(1)

IR = os.environ.get('KC_IR')
if IR:
    GAM, S0, RHO = (float(x) for x in IR.split(',')); phimax = S0**-GAM; zz = []
    for _ in range(40):
        zz.append(((batch(250000)[1] + S0)**-GAM).mean())
    ZPHI = float(np.mean(zz)); buf = []
    print(f"# IR sampler (continuous) gamma={GAM} s0={S0} rho={RHO}: Z_phi = {ZPHI:.6e} (rel err {np.std(zz, ddof=1)/np.sqrt(40)/ZPHI:.1e}), acceptance {ZPHI/phimax:.1e}", flush=True)
    def draw():
        if rng.random() >= RHO:
            full, s = batch(1); kk, s = full[0], s[0]
        else:
            while not buf:
                full, s = batch(50000); acc = np.nonzero(rng.random(len(s)) < (s + S0)**-GAM/phimax)[0]
                buf.extend(zip(full[acc], s[acc]))
            kk, s = buf.pop()
        return kk, (5*Zn**4/s)/((1 - RHO) + RHO*(s + S0)**-GAM/ZPHI)
else:
    def draw():
        full, s = batch(1); return full[0], 5*Zn**4/s[0]

if WTEST:
    w = np.array([draw()[1] for _ in range(nsamp)])
    print(f"sampler check: E[w] = {w.mean():.6e} +- {w.std()/np.sqrt(nsamp):.1e};  exact {DINF:.6e};  pull {(w.mean() - DINF)/(w.std()/np.sqrt(nsamp)):+.1f};  max w / mean {w.max()/w.mean():.1f}")
    sys.exit()

import gam5
npole, out = int(sys.argv[4]), sys.argv[5]
POL = cm.pol_sphere if os.environ.get('KC_POL', 'gauss') == 'sphere' else cm.pol
poles = gam5.poles_for(None, npole); base = gam5.fermion_grid((N,)*4, apbc=(0, 0, 0, 0))
# KC_FINE="4:16,1:24": samples with s = sum khat^2 < 4 use a 16^4 loop grid, s < 1 a 24^4 grid (unbiased for any choice,
# since the choice depends on the photon momenta only; the 8^4 grid has very large quadrature noise when all photons are soft)
FINE = sorted((float(a), int(b)) for a, b in (t.split(':') for t in os.environ.get('KC_FINE', '').split(',') if t))
bases = {N: base}
def ngrid(s):
    for cut, n in FINE:
        if s < cut: return n
    return N
def gam(ks, eps, Ng=None):
    Ng = Ng or N; off = rng.uniform(0, 2*np.pi/Ng, size=4)
    if Ng == N:
        return -1j*cm.chat(base + off, ks, eps, poles)/N**4
    if Ng not in bases: bases[Ng] = gam5.fermion_grid((Ng,)*4, apbc=(0, 0, 0, 0))
    b = bases[Ng]
    return -1j*sum(cm.chat(c + off, ks, eps, poles) for c in np.array_split(b, max(1, len(b)//4096)))/Ng**4
vals = []; t0 = time.time()
with open(out, 'w') as fo:
    fo.write(f"# mcinf {' '.join(sys.argv[1:])}  KC_IR={IR} KC_POL={os.environ.get('KC_POL', 'gauss')} KC_M0={os.environ.get('KC_M0', '-1.0')} KC_FINE={os.environ.get('KC_FINE', '')}\n")
    for s_ in range(nsamp):
        kk, w = draw(); eps = np.array([POL(k, rng) for k in kk])
        khs = cm.khat2(kk); Ng = ngrid(khs.sum())
        g1, g2 = gam(kk, eps, Ng), gam(kk, eps, Ng); gg = (g1*np.conj(g2)).real
        est = Q2/120*w*gg; vals.append(est)
        fo.write(f"{est:+.8e} {khs.sum():.6e} {khs.min():.6e} {khs.max():.6e} {w:.6e} {gg:+.6e} {abs(g1)**2:.6e} {abs(g2)**2:.6e}" + (f" {Ng}" if FINE else "") + "\n"); fo.flush()
        if (s_+1) % 25 == 0 or s_ == nsamp-1:
            a = np.array(vals); m, e = a.mean(), a.std(ddof=1)/np.sqrt(len(a))
            print(f"{s_+1:5d}  c5 = {m*1e3:.4f} +- {e*1e3:.4f} e-3   n_eff {a.sum()**2/(a**2).sum():.0f}   [{time.time()-t0:.0f}s]", flush=True)
