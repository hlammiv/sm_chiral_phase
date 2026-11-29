"""[run2l: run2s.py with O(V) memory -- hierarchical lattice pmf, lean engine setup; same law and estimator]
run2.py plus an optional emphasis on the softest photon leg (env KC_S3MIN=p: q_g ~ P0 phi(s) (min_i khat_i^2)^-p;
the estimate stays exactly unbiased because the pmf q is exact).  Otherwise identical to run2.py:
run.py with an IR-emphasising outer sampler (the integrand |sigma|^2/prod khat^2 is concentrated at small
s = sum_i khat_i^2; |sigma|^2 ~ s^-2..-3.6 in the pilot data).
Lattice mode: exact pmf over all ordered pairs (k1,k2) (k3 = -k1-k2, all nonzero):
   q = (1-rho) q0 + rho q_g,  q0 ~ 1/prod khat^2,  q_g ~ (s+s0)^-gamma / prod khat^2
   estimate of M3/V = 4320^2 * 600 * |sigma|^2 / (V^2 prod khat^2 q)        (exactly unbiased)
Inf mode: base sampler p_mix of mcmom (channel mixture, weight w = 3 Zlat^2/s), defensive mixture
   q = (1-rho) p_mix + rho p_mix phi(s)/Z_phi,  phi = (s+s0)^-gamma (rejection from p_mix),
   estimate = 4320^2*600*w*|sigma|^2 / ((1-rho) + rho phi(s)/Z_phi),  Z_phi = E_pmix[phi] by vectorised MC
   (its relative error is printed; ~1e-4, negligible).
usage: python -I run2.py mode size nsamp seed npole out tw pol dtype gamma s0 rho
Output columns: est |sigma|^2 s sigma.re sigma.im n/k (12) seconds"""
import sys, os, time, numpy as np
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..')); sys.path.insert(0, _here)
import gam5, common as cm
from engine6l import Engine6L as Engine6
from run import radpol, twist, Q2

def khat_batch(rng, n):
    """vectorised common.sample_khat: n samples with density 1/(ZLAT khat^2) on the BZ"""
    out = []; got = 0
    while got < n:
        m = 4*(n - got) + 1000
        r = 2*np.pi*np.sqrt(rng.random(m)); d = rng.normal(size=(m, 4))
        k = r[:, None]*d/np.linalg.norm(d, axis=1)[:, None]
        ok = np.abs(k).max(1) < np.pi
        k = k[ok]
        acc = rng.random(len(k)) < 4*(k*k).sum(1)/(np.pi**2*cm.khat2(k))
        k = k[acc]; out.append(k); got += len(k)
    return np.concatenate(out)[:n]

def pmix_batch(rng, n):
    j = rng.integers(3, size=n); a = khat_batch(rng, n); b = khat_batch(rng, n)
    c = cm.wrap(-(a + b))
    K = np.empty((n, 3, 4))
    for jj in range(3):
        sel = j == jj; others = [x for x in range(3) if x != jj]
        K[sel, others[0]] = a[sel]; K[sel, others[1]] = b[sel]; K[sel, jj] = c[sel]
    return K

if __name__ == '__main__':
    mode, size = sys.argv[1], int(sys.argv[2])
    nsamp, seed, npole, out = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    tw, polm, dtn = sys.argv[7], sys.argv[8], sys.argv[9]
    gam, s0, rho = float(sys.argv[10]), float(sys.argv[11]), float(sys.argv[12])
    dt = {'c128': np.complex128, 'c64': np.complex64}[dtn]
    rng = np.random.default_rng(seed)
    phi = lambda s: (s + s0)**(-gam)
    if mode == 'L':
        L = size; V = L**4
        E = Engine6(L, (0, 0, 0, np.pi/L), gam5.poles_for((L,)*4, npole), dtype=dt)
        ng = np.stack(np.meshgrid(*[np.arange(L)]*4, indexing='ij'), -1).reshape(-1, 4)
        # hierarchical pmf over ordered pairs (i1, i2), k3 = -k1-k2: same q as run2s.py, O(V) memory.
        #   q = (1-rho) P0/sum(P0) + rho Pg/sum(Pg);  i1 from the row sums, i2 from the row computed on the fly.
        khs = cm.khat2(2*np.pi*ng/L)
        idx = lambda X: np.ravel_multi_index(tuple((X % L).T), (L,)*4)
        mg = float(os.environ.get('KC_S3MIN', 0))      # emphasis on the softest leg: q_g ~ P0 phi(s) (min_i khat_i^2)^-mg
        def row(a):
            """P0[a,:], Pg[a,:], s[a,:], i3[a,:]"""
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
        S0, Sg = r0.sum(), rg.sum()
        cm1 = np.cumsum((1 - rho)*r0/S0 + rho*rg/Sg); cm1 /= cm1[-1]
        hdr = f"lattice L={L}: sum 1/prod khat^2 = {S0:.10e}, sum q_g-weight = {Sg:.10e}" + (f", softest-leg power {mg}" if mg else "")
        def qrow(a):
            P0, Pg, s_, i3 = row(a); return P0, (1 - rho)*P0/S0 + rho*Pg/Sg, s_, i3
        def draw():
            a = int(np.searchsorted(cm1, rng.random()))
            P0, q, s_, i3 = qrow(a); cq = np.cumsum(q)
            b = int(np.searchsorted(cq, rng.random()*cq[-1]))
            raw = np.array([ng[a], ng[b], ng[i3[b]]]); kk = 2*np.pi*raw/L
            return raw, kk, Q2*600*P0[b]/(V**2*q[b]), s_[b]
    else:
        N = size; V = None
        E = Engine6(N, twist(tw, N), gam5.poles_for(None, npole), dtype=dt)
        rz = np.random.default_rng(seed + 10**6); acc = []
        for _ in range(200):
            K = pmix_batch(rz, 200_000); acc.append(phi(cm.khat2(K).sum(1)).mean())
        Zphi = np.mean(acc); dZ = np.std(acc)/np.sqrt(len(acc))
        hdr = f"inf N={N}: Z_phi = {Zphi:.8e} +- {dZ:.1e} (rel {dZ/Zphi:.1e})"
        phimax = phi(0.0)
        def draw():
            if rng.random() < rho:
                while True:
                    K = pmix_batch(rng, 1)[0]
                    if rng.random() < phi(cm.khat2(K).sum())/phimax:
                        break
            else:
                K = pmix_batch(rng, 1)[0]
            ss = cm.khat2(K).sum(); w = 3*cm.ZLAT**2/ss
            return K, K, Q2*600*w/((1 - rho) + rho*phi(ss)/Zphi), ss
    print(hdr, flush=True)
    vals = []; t0 = time.time()
    with open(out, 'w') as fo:
        fo.write(f"# {' '.join(sys.argv[1:])}\n# {hdr}\n"); fo.flush()
        for it in range(nsamp):
            ts = time.time()
            raw, kk, fac, ss = draw()
            eps = np.array([cm.pol(k, rng) if polm == 'gauss' else radpol(k, rng) for k in kk])
            sg = E.sigma(kk, eps); s2 = abs(sg)**2; est = fac*s2
            vals.append(est)
            kstr = ' '.join(f"{x:.10g}" for x in np.ravel(raw))
            fo.write(f"{est:+.10e} {s2:.10e} {ss:.6f} {sg.real:+.10e} {sg.imag:+.10e} {kstr} {time.time()-ts:.1f}\n"); fo.flush()
            a = np.array(vals); m = a.mean(); e = a.std(ddof=1)/np.sqrt(len(a)) if len(a) > 1 else 0
            extra = f"  M3 = {m*V:.4g} +- {e*V:.2g}" if V else ""
            print(f"{it+1:5d}  M3/V = {m:.5e} +- {e:.2e}{extra}   [{time.time()-t0:.0f}s]", flush=True)
