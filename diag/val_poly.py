"""Validate gam5 (momentum-space ring code) against f5_fast by multilinear polarisation (31 evaluations).
usage: python -I val_poly.py L npole seed"""
import sys, time, itertools, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'route_c'))
sys.path.insert(1, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from f5_fast import PertFast
import gam5

L, npole, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
dims = (L,)*4; rng = np.random.default_rng(seed)
n = rng.integers(0, L, size=(5, 4)); n[4] = (-n[:4].sum(0)) % L
ks = 2*np.pi*n/L
eps = rng.normal(size=(5, 4)) + 1j*rng.normal(size=(5, 4))
X = np.stack(np.meshgrid(*[np.arange(L)]*4, indexing='ij'), 0)        # (4, dims)
waves = [eps[j][:, None, None, None, None]*np.exp(1j*np.tensordot(ks[j], X, 1))[None] for j in range(5)]
Pf = PertFast(dims, npole=npole)
t0 = time.time(); C = 0j
for r in range(1, 6):
    for S in itertools.combinations(range(5), r):
        A = sum(waves[j] for j in S)
        C += (-1)**(5-r)*Pf.logdet_coeffs(A, nb=16)[4]
t1 = time.time()
poles = gam5.poles_for(dims, npole)
assert np.allclose(np.array(poles), np.array(Pf.poles))
P = gam5.fermion_grid(dims)
gam5.chat_points(P[:2], ks, eps, poles)
t2 = time.time(); vals = gam5.chat_points(P, ks, eps, poles); t3 = time.time()
Cm = vals.sum()
print(f"L={L} n={n.tolist()}\n polarisation f5_fast: {C:+.12e}  [{t1-t0:.1f}s]\n momentum ring       : {Cm:+.12e}  [{t3-t2:.2f}s, {len(P)} p]\n rel diff {abs(C-Cm)/abs(C):.2e}")
