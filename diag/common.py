"""helpers: F5 vertex from the holomorphic c5 vertex, transverse polarisations, 1/khat^2 sampler"""
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import gam5

ZLAT = 0.154933390231060   # int d^4k/(2pi)^4 1/khat^2 (lattice tadpole constant)

def khat2(k):
    return (4*np.sin(np.asarray(k)/2)**2).sum(-1)

def proj(k):
    f = np.exp(1j*np.asarray(k)) - 1
    return np.eye(4) - np.outer(f, f.conj())/np.vdot(f, f).real

def pol(k, rng):
    """eps = P_T(k) z, z real N(0,1): E[eps eps^dag] = P_T(k) (Landau-gauge transverse projector of field())"""
    return proj(k) @ rng.normal(size=4)

def pol_sphere(k, rng):
    """Fixed-norm polarisation with the covariance of pol(): P_T(k) = U P_r U^dag with U = diag(e^{i k/2}) and P_r the real
    projector transverse to khat_mu = 2 sin(k_mu/2).  eps = sqrt(3) U e, e uniform on the unit sphere of the real transverse
    3-space, so E[eps eps^dag] = P_T(k) and |eps|^2 = 3 exactly (smaller fourth moment of multilinear forms)."""
    k = np.asarray(k, float); kh = 2*np.sin(k/2)
    e = rng.normal(size=4); e = e - kh*(kh @ e)/(kh @ kh)
    return np.exp(0.5j*k)*(np.sqrt(3.0)*e/np.linalg.norm(e))

def ir_legs(L, rng, spec, nz=40, nb=500000):
    """IR-emphasised sampler of five photon momenta on the L^4 grid (sum = 0 mod L, all nonzero), spec = "gamma,s0,rho":
         q = (1-rho) p + rho p phi(s)/Z_phi,   phi = (s+s0)^-gamma,  s = sum_i khat_i^2,
    with p the channel mixture of mcmom (four legs from 1/khat^2, the fifth closes, at a uniformly random slot).
    Returns draw() -> (kk (5,4) momenta or None, weight) with weight = [5 Zn^4/s] / ((1-rho) + rho phi/Z_phi), so that
    E_q[weight h] = V^-4 sum_{k1..k4} h/prod khat^2 (defensive mixture: weight <= base weight/(1-rho)).  p phi/Z_phi is sampled
    by rejection from p in batches; Z_phi = E_p[phi] by Monte Carlo (relative error printed, ~3e-4)."""
    GAM, S0, RHO = (float(x) for x in spec.split(','))
    ng = np.stack(np.meshgrid(*[np.arange(L)]*4, indexing='ij'), -1).reshape(-1, 4)[1:]
    kh = khat2(2*np.pi*ng/L); gw = (1/kh)/(1/kh).sum(); Zn = (1/kh).sum()/L**4
    khg = np.concatenate([[0.0], kh]); mult = L**np.arange(3, -1, -1)       # khat^2 by flat index (0 = zero mode)
    perm = np.array([list(range(j)) + [4] + list(range(j, 4)) for j in range(5)])
    def batch(m):
        idx = rng.choice(len(ng), size=(m, 4), p=gw); o = ng[idx]
        c = (-o.sum(1)) % L; ok = c.any(1); j = rng.integers(5, size=m)
        full = np.concatenate([o, c[:, None, :]], 1)[np.arange(m)[:, None], perm[j]]   # closure moved to slot j
        return full, kh[idx].sum(1) + khg[c @ mult], ok
    phimax = (5*kh.min() + S0)**-GAM
    zz = []
    for _ in range(nz):
        _, s, ok = batch(nb); zz.append(np.where(ok, (s + S0)**-GAM, 0.0).mean())
    Z = float(np.mean(zz))
    print(f"# IR sampler gamma={GAM} s0={S0} rho={RHO}: Z_phi = {Z:.6e} (rel err {np.std(zz, ddof=1)/np.sqrt(nz)/Z:.1e}), acceptance {Z/phimax:.1e}", flush=True)
    buf = []
    def draw():
        if rng.random() >= RHO:
            full, s, ok = batch(1)
            if not ok[0]: return None, 0.0
            n, s = full[0], s[0]
        else:
            while not buf:
                full, s, ok = batch(20000)
                acc = np.nonzero(ok & (rng.random(len(s)) < (s + S0)**-GAM/phimax))[0]
                buf.extend(zip(full[acc], s[acc]))
            n, s = buf.pop()
        return 2*np.pi*n/L, (5*Zn**4/s)/((1 - RHO) + RHO*(s + S0)**-GAM/Z)
    return draw

def chat(P, ks, eps, poles):
    return gam5.chat_points(P, ks, eps, poles).sum()

def gamF(P, ks, eps, poles, P2=None):
    """5! x symmetric multilinear tensor of F5 = Im c5 on the plane waves eps_j e^{i k_j x}:
       (Chat(k; eps) - conj Chat(-k; conj eps)) / (2i).  P2: fermion points for the second term (default P)."""
    ks = np.asarray(ks, float); eps = np.asarray(eps, complex)
    a = chat(P, ks, eps, poles)
    b = chat(P if P2 is None else P2, -ks, eps.conj(), poles)
    return (a - np.conj(b))/(2j)

def sample_khat(rng):
    """k in [-pi,pi)^4 with density 1/(ZLAT khat^2) w.r.t. d^4k/(2pi)^4 (rejection from ~1/|k|^2 on the ball)"""
    while True:
        r = 2*np.pi*np.sqrt(rng.random())
        d = rng.normal(size=4); k = r*d/np.linalg.norm(d)
        if np.abs(k).max() >= np.pi:
            continue
        if rng.random() < 4*(k @ k)/(np.pi**2*khat2(k)):
            return k

def wrap(k):
    return (np.asarray(k) + np.pi) % (2*np.pi) - np.pi
