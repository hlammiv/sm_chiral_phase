"""Order-5 lattice phase (WB and PT, unit charge) for Misumi's Abelian background (arXiv:2611.27307, eq:abelian_background),
on an L^4 lattice of period 1 (spacing 1/L), fermions antiperiodic in all four directions (Misumi's spin structure).
Axes (0,1,2,3) = (x, y, z, w).  Continuum field: a_x = u cos(2 pi k z), a_w = v sin(2 pi k z), A_y = h (constant holonomy).
Link fields (exact link integrals for this background): A_x = u cos(.)/L, A_w = v sin(.)/L, A_y = h/L.
theta5 = sum over multisets of plane-wave species, prod alpha^m/m!, times the 5-leg vertex of the real phase
(Gamma = (C(k,e) - conj C(-k,e*))/(2i)), using diag/gam5g.chat_wbpt.  Misumi's multiplet phase at 5th order = 240 * theta5
(sum n q^5 = 240 for 10+5bar with Y = diag(1,1,1,1,-4)); compare with his weak-field data (text after tab:fourD).
usage: OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python3 -I misumi_check.py L [u v h k] [npole=8]"""
import sys, os, itertools, time, numpy as np
from math import factorial
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gam5m, gam5g

L = int(sys.argv[1])
u, v, h, kk = (float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0.2, 0.3, 0.17, 1)
npole = int(sys.argv[6]) if len(sys.argv) > 6 else 8
dims = (L,)*4; ap = (1, 1, 1, 1)
P = gam5m.fermion_grid(dims, apbc=ap); poles = gam5m.poles_for(dims, npole, apbc=ap)
kz = 2*np.pi*kk/L; ez = np.array([0, 0, 1., 0])
E = np.eye(4)
# species: name -> (alpha, polarisation, momentum)
SP = {'x+': (u/(2*L), E[0], kz*ez), 'x-': (u/(2*L), E[0], -kz*ez),
      'w+': (v/(2j*L), E[3], kz*ez), 'w-': (-v/(2j*L), E[3], -kz*ez),
      'y0': (h/L, E[1], 0*ez)}

def vertex(names):
    ks = np.array([SP[n][2] for n in names]); es = np.array([SP[n][1] for n in names], complex)
    a = gam5g.chat_wbpt(P, ks, es, poles); b = gam5g.chat_wbpt(P, -ks, np.conj(es), poles)
    return [(a[i] - np.conj(b[i]))/(2j) for i in (0, 1)]

t0 = time.time(); tot = np.zeros(2, complex); nterm = 0
for ms in itertools.combinations_with_replacement(sorted(SP), 5):
    npl = sum(n.endswith('+') for n in ms); nmi = sum(n.endswith('-') for n in ms)
    if npl != nmi or nmi == 0:
        continue
    w = np.prod([SP[n][0] for n in ms])/np.prod([factorial(ms.count(s)) for s in set(ms)])
    g = vertex(ms); tot += w*np.array(g); nterm += 1
print(f"L={L} (u,v,h,k)=({u},{v},{h},{kk}) npole={npole} terms={nterm}  theta5_unit: WB={tot[0].real:+.10e} (im {tot[0].imag:.1e})"
      f"  PT={tot[1].real:+.10e} (im {tot[1].imag:.1e})   x240: WB={240*tot[0].real:+.6e} PT={240*tot[1].real:+.6e}  [{time.time()-t0:.0f}s]", flush=True)
