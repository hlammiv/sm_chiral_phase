"""checks of run2l.py / engine6l.py against run2s.py / engine6.py"""
import sys, os, time, numpy as np
_here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_here, '..')); sys.path.insert(0, _here)
import gam5, common as cm
from engine6 import Engine6
from engine6l import Engine6L
from run import radpol
what = sys.argv[1]
gam, s0, rho, mg = 0.0, 0.0, 0.7, 1.35
phi = lambda s: (s + s0)**(-gam)
def lean(L):
    V = L**4; ng = np.stack(np.meshgrid(*[np.arange(L)]*4, indexing='ij'), -1).reshape(-1, 4)
    khs = cm.khat2(2*np.pi*ng/L); idx = lambda X: np.ravel_multi_index(tuple((X % L).T), (L,)*4)
    def row(a):
        i3 = idx(-(ng[a][None, :] + ng)); kh1 = khs[a]; kh3 = khs[i3]
        valid = (kh1 > 1e-12) & (khs > 1e-12) & (kh3 > 1e-12)
        s_ = kh1 + khs + kh3
        P0 = np.where(valid, 1/np.where(valid, kh1*khs*kh3, 1.0), 0.0)
        Pg = P0*phi(np.where(valid, s_, 1.0))
        if mg:
            Pg = Pg*np.where(valid, np.minimum(np.minimum(kh1, khs), kh3), 1.0)**(-mg)
        return P0, Pg, s_, i3
    r0 = np.zeros(V); rg = np.zeros(V)
    for a in range(V):
        P0, Pg, _, _ = row(a); r0[a] = P0.sum(); rg[a] = Pg.sum()
    return ng, row, r0, rg
if what == 'pmf':          # elementwise comparison with the run2s.py arrays
    L = int(sys.argv[2]); V = L**4
    ng, row, r0, rg = lean(L); S0, Sg = r0.sum(), rg.sum()
    khs = cm.khat2(2*np.pi*ng/L); idx = lambda X: np.ravel_multi_index(tuple((X % L).T), (L,)*4)
    i3 = np.empty((V, V), np.int32)
    for a in range(V):
        i3[a] = idx(-(ng[a][None, :] + ng))
    kh1 = np.repeat(khs, V); kh2 = np.tile(khs, V); kh3 = khs[i3.ravel()]
    valid = (kh1 > 1e-12) & (kh2 > 1e-12) & (kh3 > 1e-12); s = kh1 + kh2 + kh3
    P0 = np.where(valid, 1/np.where(valid, kh1*kh2*kh3, 1.0), 0.0)
    khm = np.where(valid, np.minimum(np.minimum(kh1, kh2), kh3), 1.0)**(-mg)
    Pg = P0*phi(np.where(valid, s, 1.0))*khm
    q = (1 - rho)*P0/P0.sum() + rho*Pg/Pg.sum()
    ql = np.empty((V, V)); sl = np.empty((V, V)); P0l = np.empty((V, V)); i3l = np.empty((V, V), np.int64)
    for a in range(V):
        p0, pg, s_, j3 = row(a); ql[a] = (1 - rho)*p0/S0 + rho*pg/Sg; sl[a] = s_; P0l[a] = p0; i3l[a] = j3
    print(f"L={L}: sum P0 {P0.sum():.12e} vs {S0:.12e}; sum Pg {Pg.sum():.12e} vs {Sg:.12e}")
    print("max rel diff q", np.abs(ql.ravel() - q).max()/q.max(), " max |q diff|/q over nonzero", (np.abs(ql.ravel() - q)[q > 0]/q[q > 0]).max(),
          " zeros agree", np.array_equal(ql.ravel() == 0, q == 0), " s equal", np.abs(sl.ravel() - s).max(), " P0 equal", np.abs(P0l.ravel() - P0).max()/P0.max(),
          " i3 equal", np.array_equal(i3l.ravel(), i3.ravel()), " sum q", ql.sum(), " weight P0/q equal", np.abs((P0l.ravel()/np.where(q > 0, ql.ravel(), 1) - P0/np.where(q > 0, q, 1))[q > 0]).max())
elif what == 'sums':       # normalisation sums to compare with the headers of the production files
    L = int(sys.argv[2]); t = time.time(); ng, row, r0, rg = lean(L)
    print(f"lattice L={L}: sum 1/prod khat^2 = {r0.sum():.10e}, sum q_g-weight = {rg.sum():.10e}   [{time.time()-t:.0f}s]")
elif what == 'engine':     # same sigma from both engines
    L = int(sys.argv[2]); rng = np.random.default_rng(5)
    for dt in (np.complex128, np.complex64):
        A = Engine6(L, (0, 0, 0, np.pi/L), gam5.poles_for((L,)*4, 6), dtype=dt); B = Engine6L(L, (0, 0, 0, np.pi/L), gam5.poles_for((L,)*4, 6), dtype=dt)
        for it in range(3):
            n1 = rng.integers(L, size=4); n2 = rng.integers(L, size=4); raw = np.array([n1, n2, (-(n1 + n2)) % L]); kk = 2*np.pi*raw/L
            eps = np.array([radpol(k, rng) for k in kk])
            a = A.sigma(kk, eps); b = B.sigma(kk, eps)
            print(f"L={L} {dt.__name__} sample {it}: |sigma| {abs(a):.6e}  rel diff lean vs standard {abs(a-b)/abs(a):.1e}")
