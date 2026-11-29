"""Route C: fifth-order (in A) WB phase of the overlap chiral determinant by perturbation theory
around the free field, with the exact trace obtained by probing all 2V momentum basis vectors of the
free eps=+1 subspace.  Conventions identical to topic4/code/phase_run.py (Wilson m0=-1, r=1,
antiperiodic in direction 4 (axis 3), D = 1 + g5 eps(g5 D_W), rows g5=+1, V_ref = free eps=+1 basis).

  theta_1(sA) = Im log det(1 + X(s)),   X(s) = (2 P V)^-1 P [eps(H(sA)) - eps(H0)] V   on C^{2V}
  log det(1+X) = sum_k (-1)^{k+1}/k Tr X^k,  everything as truncated power series in s (orders <= 5)
  eps(H) = H (H^2)^-1/2,  (H^2)^-1/2 = sum_j w_j (H^2 + sig_j)^-1   (elliptic-substitution midpoint rule,
            Zolotarev-quality: 12 poles give 3e-14 on the free spectrum)
  (H(s)^2 + sig)^-1 v(s) by the truncated Neumann recursion in s; H0^2 = om2(p) is a scalar per momentum,
  so the free resolvent is one FFT pair; vertices h_k (order k of e^{isA} in the links) are local stencils.
Returns complex coefficients c_1..c_5 of log det(1+X(s)); theta_1 coefficients = Im c_m;  F5 = Im c_5,
anomaly-free theta(gA) = 4320 F5 g^5 + O(g^7).   Layout: fields (spin=4, nbatch, L0, L1, L2, L3).
"""
import numpy as np, time
from math import factorial
import scipy.fft as sfft
from scipy.special import ellipj, ellipk
import os
B0 = 4.0 + float(os.environ.get('KC_M0', '-1.0'))      # 4 + m0 (r = 1); default m0 = -1

MAXORD = 5
AX = (2, 3, 4, 5)

def gammas():
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
    Z = np.zeros((2, 2), complex); I2 = np.eye(2)
    gam = [np.block([[Z, -1j*s[k]], [1j*s[k], Z]]) for k in range(3)] + [np.block([[Z, I2], [I2, Z]])]
    return gam, np.array([1, 1, -1, -1], float)

def inv_sqrt_poles(a, b, N):
    """x^-1/2 ~ sum w_j/(x+sig_j) on [a,b]: t = sqrt(a) sc(u|k^2), k^2 = 1-a/b, midpoint rule in u."""
    k2 = 1 - a/b; K = ellipk(k2); u = (np.arange(N)+0.5)*K/N
    sn, cn, dn, _ = ellipj(u, k2)
    return list(zip((2/np.pi)*np.sqrt(a)*dn/cn**2*K/N, a*(sn/cn)**2))

class Pert:
    def __init__(self, dims, npole=12, apbc=(0, 0, 0, 1), maxord=MAXORD, workers=1):
        self.dims = dims = tuple(dims); self.V = V = int(np.prod(dims)); self.maxord = maxord; self.workers = workers
        gam, self.g5 = gammas(); E = np.eye(4)
        self.perm = [np.argmax(abs(g), 1) for g in gam]
        self.ph = [g[np.arange(4), pr].reshape(4, 1, 1, 1, 1, 1) for g, pr in zip(gam, self.perm)]
        self.bc = []; tw = np.ones(dims, complex)
        for m in range(4):
            b = np.ones(dims)
            if apbc[m]:
                sl = [slice(None)]*4; sl[m] = dims[m]-1; b[tuple(sl)] = -1
                x = np.arange(dims[m]).reshape([-1 if k == m else 1 for k in range(4)])
                tw = tw*np.exp(-1j*np.pi*x/dims[m])
            self.bc.append(b)
        self.tw = tw; self.twc = np.conj(tw)
        pm = np.meshgrid(*[2*np.pi*np.arange(L)/L + (np.pi/L if apbc[m] else 0) for m, L in enumerate(dims)], indexing='ij')
        b = B0 - sum(np.cos(p) for p in pm)
        DW = b[..., None, None]*E + sum(1j*np.sin(p)[..., None, None]*g for p, g in zip(pm, gam))
        H0 = self.g5[:, None]*DW                                          # (dims,4,4)
        w, v = np.linalg.eigh(H0)
        assert (w[..., :2] < 0).all() and (w[..., 2:] > 0).all()
        self.om2 = b**2 + sum(np.sin(p)**2 for p in pm)                  # H0^2 = om2 (scalar per p)
        assert np.allclose(w[..., 2]**2, self.om2)
        Vp = v[..., 2:]                                                   # free eps=+1 basis (dims,4,2)
        Kinv = np.linalg.inv(2*Vp[..., :2, :])                           # (2 P V(p))^-1; g5=+1 rows = spin 0,1
        self.poles = inv_sqrt_poles(0.7*self.om2.min(), 1.3*max(self.om2.max(), 49.0), npole)
        r = sum(wj/(self.om2 + sj) for wj, sj in self.poles)
        self.ratErr = np.abs(r*np.sqrt(self.om2) - 1).max()
        mv = lambda M: np.moveaxis(np.moveaxis(M, -1, 0), -1, 0)         # (dims,a,b) -> (a,b,dims)
        self.Vp, self.Kinv, self.E0 = mv(Vp), mv(Kinv), mv(H0*r[..., None, None])
        self.G = [(wj, 1.0/(self.om2 + sj)) for wj, sj in self.poles]

    # ---- transforms (spin, nb, dims) position <-> momentum (antiperiodic twist)
    def to_mom(self, psi):
        return sfft.fftn(psi*self.tw, axes=AX, norm='ortho', workers=self.workers)
    def to_pos(self, pt):
        return sfft.ifftn(pt, axes=AX, norm='ortho', workers=self.workers)*self.twc

    def set_field(self, A):
        """stencil coefficients for order k of the links: cp = -1/2 bc (iA)^k/k!, cm = -1/2 bc (-iA)^k/k!"""
        self.cp = [[-0.5*self.bc[m]*(1j*A[m])**k/factorial(k) for m in range(4)] for k in range(self.maxord+1)]
        self.cm = [[-0.5*self.bc[m]*(-1j*A[m])**k/factorial(k) for m in range(4)] for k in range(self.maxord+1)]

    def proj(self, psi):
        Sp, Sm = [], []
        for m in range(4):
            r = np.roll(psi, -1, axis=m+2)
            Sp.append(r - self.ph[m]*r[self.perm[m]])                    # (1-g_m) psi(x+m)
            Sm.append(psi + self.ph[m]*psi[self.perm[m]])                # (1+g_m) psi(x)
        return psi, Sp, Sm

    def hk(self, pr, k):
        """order-k piece h_k of H(sA) = g5 D_W applied to the field with projections pr"""
        psi, Sp, Sm = pr
        out = B0*psi if k == 0 else 0
        for m in range(4):
            out = out + self.cp[k][m]*Sp[m] + np.roll(self.cm[k][m]*Sm[m], 1, axis=m+2)
        out[2:] *= -1
        return out

    def eps_series(self, v, lo):
        """v: dict order->position field (orders lo..M).  returns [eps(H(s)) - eps0] v(s), orders lo+1..M"""
        M = self.maxord
        acc = {m: 0 for m in range(lo, M+1)}
        for wj, G in self.G:
            py, pz = {}, {}
            for m in range(lo, M+1):
                rhs = v.get(m, 0)
                if m > lo:
                    zp = 0
                    for bo in range(1, m-lo+1):
                        zp = zp + self.hk(py[m-bo], bo)
                    rhs = rhs - self.hk(self.proj(zp), 0)
                    for a in range(1, m-lo+1):
                        rhs = rhs - self.hk(pz[m-a], a)
                else:
                    zp = 0
                y = self.to_pos(self.to_mom(rhs)*G)
                acc[m] = acc[m] + wj*y
                if m < M:
                    py[m] = self.proj(y)
                    pz[m] = self.proj(zp + self.hk(py[m], 0))
        pa = {m: self.proj(acc[m]) for m in acc}
        out = {}
        for m in range(lo+1, M+1):
            o = 0
            for a in range(0, m-lo+1):
                o = o + self.hk(pa[m-a], a)
            if m in v:   # subtract eps0 v_m (same rational approx)
                o = o - self.to_pos(np.einsum('ab...,bn...->an...', self.E0, self.to_mom(v[m])))
            out[m] = o
        return out

    def X(self, cser, lo):
        """cser: dict order->coefficients (2,nb,dims) in the free eps=+1 basis -> X cser, orders lo+1..M"""
        v = {m: self.to_pos(self.Vp[:, 0, None]*c[0] + self.Vp[:, 1, None]*c[1]) for m, c in cser.items()}
        e = self.eps_series(v, lo)
        res = {}
        for m, f in e.items():
            ft = self.to_mom(f[:2])
            res[m] = self.Kinv[:, 0, None]*ft[0] + self.Kinv[:, 1, None]*ft[1]
        return res

    def logdet_coeffs(self, A, nb=32, probes=None, verbose=False):
        """complex coefficients c_1..c_M of log det(1+X(s)).  probes: optional subset of the 2V basis indices
        (index = 2*p_flat + a) for splitting the trace over processes; default all."""
        self.set_field(A)
        V, M = self.V, self.maxord
        probes = np.arange(2*V) if probes is None else np.asarray(probes)
        coef = np.zeros(M+1, complex); t0 = time.time()
        for start in range(0, len(probes), nb):
            idx = probes[start:start+nb]; n = len(idx); pf, aa = idx//2, idx % 2
            c0 = np.zeros((2, n, V), complex); c0[aa, np.arange(n), pf] = 1
            cur = {0: c0.reshape((2, n)+self.dims)}
            for k in range(1, M+1):
                cur = self.X(cur, k-1)
                for m, c in cur.items():
                    coef[m] += (-1)**(k+1)/k*c.reshape(2, n, V)[aa, np.arange(n), pf].sum()
            if verbose:
                print(f"  probes {start+n}/{len(probes)}  [{time.time()-t0:.1f}s]", flush=True)
        return coef[1:]
