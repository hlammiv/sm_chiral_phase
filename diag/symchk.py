import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import gam5, common as cm
rng = np.random.default_rng(3); poles = gam5.poles_for(None, 6)
for N, per in ((6, False), (5, True)):
    for t in range(2):
        if per:   # finite lattice N^4, apbc 0001, lattice momenta
            n = rng.integers(0, N, size=(5, 4)); n[4] = (-n[:4].sum(0)) % N; ks = 2*np.pi*n/N
            P = gam5.fermion_grid((N,)*4)
        else:
            ks = rng.uniform(-np.pi, np.pi, size=(5, 4)); ks[4] = -ks[:4].sum(0)
            P = gam5.fermion_grid((N,)*4, apbc=(0,0,0,0), offset=rng.uniform(0, 1, 4))
        eps = rng.normal(size=(5, 4)) + 1j*rng.normal(size=(5, 4))
        a = cm.chat(P, ks, eps, poles); b = cm.chat(P, -ks, eps.conj(), poles)
        print(f"N={N} lattice={per}: Chat(k,e)={a:+.6e}  conj Chat(-k,e*)={np.conj(b):+.6e}  ratio {(-np.conj(b))/a:+.3e}")
