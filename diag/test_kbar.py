"""Dev tests for kbar.py (single thread, small L).  usage:
   OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 nice -n 15 python3 -I test_kbar.py toy  [ntrial=2] [seed=1]
   ... test_kbar.py real2 [seed]        order-2 negative control with the gam5g anomaly (L=4, ~1 min)
   ... test_kbar.py real4 [seed]        one order-4 kappa with the gam5g anomaly: identity (1), timing (~15-30 min)
   ... test_kbar.py real4L seed L       same momenta as the L = 4 run of this seed on an L^4 lattice (volume dependence)
   ... test_kbar.py real4gauge [seed] [leg]   gauge invariance of the real kappa in one leg (another ~15-30 min)
   ... test_kbar.py time L              one kappa evaluation at L (timing only)
TOY: N_toy = sum_l g_l(Q) kappa_toy_l with kappa_toy an (arbitrary) gauge-invariant analytic symmetric current;
it is exactly gauge invariant, analytic and topological for ANY (off-grid) momenta, so it tests the algebra of the
construction (Koszul homotopies, derivative limits, Lemma 6.1/6.2, symmetrisation, K-vertex) independently of
finite-volume effects.  N2_toy adds gamma eps F(x) F(x+mu+nu) (order-2 negative control)."""
import sys, os, time, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kbar import Kbar, Ften, EPS, g, u, fpure, Khol, gamma_K, anom_vertex

def kap_toy(ks, es):
    n = len(ks); out = np.zeros(4, complex)
    for p in itertools.permutations(range(n)):
        M = np.eye(4, dtype=complex)
        for a in p:
            M = M @ Ften(ks[a], es[a])
        v = np.exp(1j*ks[p[0]]) + 0.3*np.exp(-1j*ks[p[-1]])
        c = np.exp(1j*ks[p[1 % n]] @ np.array([1, 0, -1, 0.]))*(1 + 0.5*np.cos(ks[p[0]][2]))
        out += c*(M @ v)
    return out

def N_toy(ks, es):
    ks = np.asarray(ks, float); return g(ks.sum(0)) @ kap_toy(ks, es)

GAM_TOY = 0.7
def N2_toy(ks, es):
    ks = np.asarray(ks, float); out = g(ks.sum(0)) @ kap_toy(ks, es)
    for a, b in [(0, 1), (1, 0)]:
        ph = np.exp(1j*(ks[b][:, None] + ks[b][None, :]))
        out += GAM_TOY*np.einsum('mnrs,mn,rs,mn->', EPS, Ften(ks[a], es[a]), Ften(ks[b], es[b]), ph)
    return out

def moms(rng, L, n, closed=False):
    while True:
        m = rng.integers(0, L, size=(n, 4))
        if closed:
            m[-1] = (-m[:-1].sum(0)) % L
        if all(np.any(x % L) for x in m) and (closed or np.any(m.sum(0) % L)):
            return 2*np.pi*m/L

def cpol(rng, n):
    return rng.normal(size=(n, 4)) + 1j*rng.normal(size=(n, 4))

def rel(a, b):
    return np.abs(a - b).max()/max(np.abs(b).max(), 1e-300)

def toy(ntr, seed, L=4):
    rng = np.random.default_rng(seed)
    print("=== TOY (exact algebra), L-grid", L)
    for t in range(ntr):
        ks = moms(rng, L, 4); es = cpol(rng, 4); kb = Kbar(N_toy); kb.grid = L
        t0 = time.time(); kap = kb.kappa(ks, es); dt = time.time() - t0
        Nv = N_toy(ks, es)
        print(f"[1] trial {t} k={np.rint(ks*L/2/np.pi).astype(int).tolist()}  |g.kappa-N|/|N| = {abs(g(ks.sum(0))@kap-Nv)/abs(Nv):.2e}"
              f"   ({dt:.1f}s, {kb.ncall} distinct N, {kb.ncall_off} off-grid, {kb.nderiv} derivative limits)")
        for j in range(4):
            e2 = es.copy(); e2[j] = fpure(ks[j])
            print(f"[2]   pure-gauge leg {j}: |kappa|/|kappa_ref| = {np.abs(kb.kappa(ks, e2)).max()/np.abs(kap).max():.2e}")
        p = rng.permutation(4)
        print(f"[4]   permutation {p.tolist()}: rel diff = {rel(kb.kappa(ks[p], es[p]), kap):.2e}")
    # [3] locality / analyticity: one leg -> 0 and Q -> 0 along off-grid directions
    ks = moms(rng, L, 4); es = cpol(rng, 4); v = np.array([0.37, -0.81, 0.55, 0.23])
    print("[3] leg-0 momentum k0 = d*v -> 0 (off-grid): |kappa|/d should tend to a constant (F_0 ~ d)")
    for d in [1e-1, 1e-2, 1e-3]:
        k2 = ks.copy(); k2[0] = d*v; kb = Kbar(N_toy)
        print(f"      d={d:.0e}: |kappa|/d = {np.abs(kb.kappa(k2, es)).max()/d:.6e}")
    print("[3] total momentum Q = d*w -> 0 (leg 3 adjusted): kappa(Q) - kappa(Q=0) should be O(d), direction independent")
    k0 = ks.copy(); k0[3] = -k0[:3].sum(0); kb = Kbar(N_toy); kap0 = kb.kappa(k0, es)
    for w in [v, np.array([-0.2, 0.9, 0.1, -0.6])]:
        for d in [1e-1, 1e-2, 1e-3]:
            k2 = k0.copy(); k2[3] += d*w; kb = Kbar(N_toy); kd = kb.kappa(k2, es)
            nl = np.conj(g(k2.sum(0)))*N_toy(k2, es)/np.sum(np.abs(g(k2.sum(0)))**2)
            print(f"      dir {np.round(w,2).tolist()} d={d:.0e}: |kappa(Q)-kappa(0)|/|kappa(0)| = {rel(kd, kap0):.2e}"
                  f"   [nonlocal g*N/|g|^2 for comparison: {rel(nl, kap0):.2e}]")
    # [5] K-vertex Ward identity: Gamma_K(f(k1), e2..e5) = -0.1 * A(k2..k5; e2..e5)  (toy anomaly)
    for t in range(ntr):
        ks = moms(rng, L, 5, closed=True); es = cpol(rng, 5); es[0] = fpure(ks[0]); kb = Kbar(N_toy)
        gk = gamma_K(kb, ks, es)
        A = (N_toy(ks[1:], es[1:]) + np.conj(N_toy(-ks[1:], np.conj(es[1:]))))/2
        print(f"[5] trial {t}: Gamma_K(f(k1),..) = {gk:+.8e}  -0.1*A = {-0.1*A:+.8e}  rel = {abs(gk+0.1*A)/abs(A):.2e}")
    # [6] order-2 negative control
    for t in range(ntr):
        ks = moms(rng, L, 2); es = cpol(rng, 2); kb = Kbar(N2_toy)
        kap, pa = kb.kappa(ks, es, parts=True); Nv = N2_toy(ks, es); Q = ks.sum(0)
        print(f"[6] trial {t}: |N - g.kappa| = {abs(Nv-g(Q)@kap):.4e} (gamma-term {abs(pa['gamma_res']):.4e});"
              f" |N - g.kappa - gamma-term|/|N| = {abs(Nv-g(Q)@kap-pa['gamma_res'])/abs(Nv):.1e};"
              f"  gamma = -w0/4 = {(-np.array(pa['w0'])/4).real.round(10).tolist()} (input {GAM_TOY})")

def real2(seed, L=4):
    Nf, P, poles = anom_vertex(L, 12); rng = np.random.default_rng(seed)
    ks = moms(rng, L, 2); es = cpol(rng, 2); kb = Kbar(Nf); kb.grid = L
    t0 = time.time(); kap, pa = kb.kappa(ks, es, parts=True); dt = time.time() - t0
    Nv = kb.N(ks, es); Q = ks.sum(0)
    print(f"[6 real] L={L} k={np.rint(ks*L/2/np.pi).astype(int).tolist()} ({dt:.0f}s, {kb.ncall} distinct anom, {kb.ncall_off} off-grid)")
    print(f"   |N| = {abs(Nv):.4e}  |N - g.kappa| = {abs(Nv-g(Q)@kap):.4e}  gamma-term = {abs(pa['gamma_res']):.4e}"
          f"  |N - g.kappa - gamma-term| = {abs(Nv-g(Q)@kap-pa['gamma_res']):.2e}")
    print(f"   w0 = {pa['w0'][0]:.6f};  gamma(density a=-tr eps/2) = w0/(8V) = {pa['w0'][0].real/8/L**4:.6f}"
          f"   [1/(32 pi^2) = {1/(32*np.pi**2):.6f}]")
    for j in range(2):
        e2 = es.copy(); e2[j] = fpure(ks[j])
        print(f"   pure-gauge leg {j}: |kappa|/|kappa_ref| = {np.abs(kb.kappa(ks, e2)).max()/np.abs(kap).max():.2e}")

def real4(seed, L=4, gauge_leg=None, base=None):
    """base: draw the momenta on a base^4 grid (same physical momenta and polarisations as the L = base run of this seed)"""
    Nf, P, poles = anom_vertex(L, 12); rng = np.random.default_rng(seed)
    ks = moms(rng, base or L, 4); es = cpol(rng, 4)
    if gauge_leg is not None:
        es[gauge_leg] = fpure(ks[gauge_leg])
    kb = Kbar(Nf); kb.grid = L
    t0 = time.time(); kap, pa = kb.kappa(ks, es, parts=True); dt = time.time() - t0
    Nv = kb.N(ks, es); Q = ks.sum(0)
    print(f"[real4] L={L} k={np.rint(ks*L/2/np.pi).astype(int).tolist()} gauge_leg={gauge_leg}: {dt:.0f}s,"
          f" {kb.ncall} distinct anom ({kb.ncall_off} off-grid), {kb.nderiv} derivative limits")
    print(f"   |N| = {abs(Nv):.4e} |kappa| = {np.abs(kap).max():.4e} |h| = {np.abs(pa['h']).max():.4e}"
          f" |tF| = {np.abs(pa['tF']).max():.4e}  |g.kappa - N|/|N| = {abs(g(Q)@kap-Nv)/abs(Nv):.3e}  max|w0| = {np.abs(pa['w0']).max():.2e}")
    return kap

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "toy"
    a = [int(x) for x in sys.argv[2:]]
    if mode == "toy":
        toy(a[0] if a else 2, a[1] if len(a) > 1 else 1)
    elif mode == "real2":
        real2(a[0] if a else 1)
    elif mode == "real4":
        real4(a[0] if a else 1)
    elif mode == "real4gauge":
        real4(a[0] if a else 1, gauge_leg=a[1] if len(a) > 1 else 0)
    elif mode == "real4L":          # real4L seed L : momenta of the L = 4 run of this seed, on an L^4 lattice
        real4(a[0], L=a[1], base=4)
    elif mode == "time":
        real4(1, L=a[0] if a else 6)
