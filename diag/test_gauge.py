"""Dev checks for gam5g (small L, single thread).
 1. WB part of gam5g == gam5m.chat_points (same algorithm, refactored).
 2. All five legs pure gauge (eps_j = f(k_j)): PT vertex vanishes, WB does not.
 3. One pure-gauge leg: Gamma_PT(f(k1), e2..e5) / A(k2..k5; e2..e5) = constant (predicted -c/2, c = +-1/5),
    where Gamma = (C(k,e) - conj C(-k,e*))/(2i) is the vertex of the real phase and
    A = (anom(k,e) + conj anom(-k,e*))/2 is the vertex of the real anomaly density (sum_p tr, no -1/2, no 1/V).
usage: OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python3 -I test_gauge.py [L=4] [ntrial=4] [seed=1]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gam5m, gam5g

L = int(sys.argv[1]) if len(sys.argv) > 1 else 4
ntr = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
dims = (L,)*4; P = gam5m.fermion_grid(dims); poles = gam5m.poles_for(dims, 6)
f = lambda k: np.exp(1j*np.asarray(k)) - 1

def moms(n):
    while True:
        ns = rng.integers(0, L, size=(n-1, 4)); last = (-ns.sum(0)) % L
        allk = np.vstack([ns, last])
        if all(np.any(x % L) for x in allk):
            return 2*np.pi*allk/L

def gam(ks, es, which):          # vertex of the real phase
    a = gam5g.chat_wbpt(P, ks, es, poles)[which]
    b = gam5g.chat_wbpt(P, -ks, np.conj(es), poles)[which]
    return (a - np.conj(b))/(2j)

def anomR(ks, es):
    return (gam5g.anom(P, ks, es, poles) + np.conj(gam5g.anom(P, -ks, np.conj(es), poles)))/2

print(f"L={L}")
for t in range(ntr):
    ks = moms(5); es = rng.normal(size=(5, 4)) + 1j*rng.normal(size=(5, 4))
    old = gam5m.chat_points(P, ks, es, poles).sum(); new = gam5g.chat_wbpt(P, ks, es, poles)[0]
    print(f"[1] trial {t}: |WB_new - WB_old| / |WB_old| = {abs(new-old)/abs(old):.2e}   (|WB| = {abs(old):.3e})")
for t in range(ntr):
    ks = moms(5); es = np.array([f(k) for k in ks])
    print(f"[2] trial {t}: all-gauge  Gamma_WB = {abs(gam(ks, es, 0)):.3e}   Gamma_PT = {abs(gam(ks, es, 1)):.3e}")
for t in range(ntr):
    ks = moms(5); es = rng.normal(size=(5, 4)) + 1j*rng.normal(size=(5, 4)); es[0] = f(ks[0])
    gp, gw = gam(ks, es, 1), gam(ks, es, 0); A = anomR(ks[1:], es[1:])
    print(f"[3] trial {t}: Gamma_PT = {gp:+.6e}  A = {A:+.6e}  ratio = {gp/A:+.8f}   (WB ratio {gw/A:+.4f})")
