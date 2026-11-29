"""Five-photon component S5 of the variance for two phase prescriptions on the SAME samples (lattice mode):
WB (fixed free reference basis) and PT (parallel transport along tA), with the vertices of gam5g.chat_wbpt.
Sampler as in mcmom.py: four photon momenta from 1/khat^2, the fifth closes; weight 5 Zn^4 / sum khat^2
(env KC_IR="gamma,s0,rho": IR-emphasised defensive mixture, common.ir_legs; env KC_POL=sphere: fixed-norm polarisations).
Vertex of the real phase: Gamma = (C(k, e) - conj C(-k, e*)) / (2i), per volume.
Output columns: est_WB  est_PT  est_cross = Q5^2/120 w Re(Gamma_WB conj Gamma_PT)   (all estimates of S5/V), then sum khat^2.
The ratio <est_PT>/<est_WB> is a paired comparison of the two prescriptions.   Wilson mass from env KC_M0 (default -1).
usage: python -I mcmom_pt.py L nsamp seed npole out"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gam5m as gam5; sys.modules["gam5"] = gam5
import gam5g, common as cm

L, nsamp, seed, npole, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rng = np.random.default_rng(seed); Q2 = 4320.0**2
POL = cm.pol_sphere if os.environ.get('KC_POL', 'gauss') == 'sphere' else cm.pol   # polarisation law (same covariance)
dims = (L,)*4; V = L**4
poles = gam5.poles_for(dims, npole); Pgrid = gam5.fermion_grid(dims)
ng = np.stack(np.meshgrid(*[np.arange(L)]*4, indexing='ij'), -1).reshape(-1, 4)[1:]
kh = cm.khat2(2*np.pi*ng/L); gw = (1/kh)/(1/kh).sum(); Zn = (1/kh).sum()/V

def vertex(kk, eps):
    a = gam5g.chat_wbpt(Pgrid, kk, eps, poles); b = gam5g.chat_wbpt(Pgrid, -kk, np.conj(eps), poles)
    return [(a[i] - np.conj(b[i]))/(2j*V) for i in (0, 1)]

DRAW = cm.ir_legs(L, rng, os.environ['KC_IR']) if os.environ.get('KC_IR') else None   # IR-emphasised momenta (common.ir_legs)
vals = []; t0 = time.time()
with open(out, 'w') as fo:
    fo.write(f"# mcmom_pt {' '.join(sys.argv[1:])} m0={gam5.M0} pol={os.environ.get('KC_POL', 'gauss')}\n")
    for s in range(nsamp):
        if DRAW:
            kk, w = DRAW()
        else:
            j = rng.integers(5); others = [ng[rng.choice(len(ng), p=gw)].copy() for _ in range(4)]
            nj = (-np.sum(others, 0)) % L
            kk = 2*np.pi*np.array(others[:j] + [nj] + others[j:])/L if np.any(nj) else None
            w = 5*Zn**4/cm.khat2(kk).sum() if kk is not None else 0.0
        if kk is None:
            est = (0.0, 0.0, 0.0); ssum = 0.0
        else:
            ssum = cm.khat2(kk).sum()
            eps = np.array([POL(k, rng) for k in kk])
            gwb, gpt = vertex(kk, eps)
            est = (Q2/120*w*abs(gwb)**2, Q2/120*w*abs(gpt)**2, Q2/120*w*(gwb*np.conj(gpt)).real)
        vals.append(est); fo.write(f"{est[0]:+.8e} {est[1]:+.8e} {est[2]:+.8e} {ssum:.6e}\n"); fo.flush()
        if (s+1) % 25 == 0 or s == nsamp-1:
            a = np.array(vals); m = a.mean(0); e = a.std(0, ddof=1)/np.sqrt(len(a))
            print(f"{s+1:5d}  S5(WB) = {m[0]*V:.4g} +- {e[0]*V:.2g}  S5(PT) = {m[1]*V:.4g} +- {e[1]*V:.2g}  PT/WB = {m[1]/m[0]:.4f}  [{time.time()-t0:.0f}s]", flush=True)
