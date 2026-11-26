# engine6 on engine3m (Wilson mass from env KC_M0)
"""Production engine: algorithm of engine3/4 (momentum-diagonal propagation + position-space a-vertex bilinears,
right vectors shared across mu), data layout (k, V, 32) so that every per-site sector(8) x spin(4) vector is
contiguous (memory-bandwidth friendly on a loaded machine).  Same quantity/conventions as engine.py (reference).
dtype: complex128 (default) or complex64 for the propagated vectors / FFTs / contractions."""
import os, sys, numpy as np, numba as nb, scipy.fft as sfft
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..')); sys.path.insert(0, _here)
from engine3m import Engine3, GAM, G5, PERM, PH, D, alpha, beta, popc

BLK = np.array([[1 if (s & ~s2) == 0 else 0 for s in range(8)] for s2 in range(8)], np.int64)  # BLK[out,in]


@nb.njit(cache=True)
def _mvs(out, M, x, trans, blk):
    """out[k,v,:] = M[v] @ x[k,v,:]  (trans=1: M[v]^T)"""
    nk = x.shape[0]; V = x.shape[1]
    for v in range(V):
        Mv = M[v]
        for k in range(nk):
            xv = x[k, v]; ov = out[k, v]
            for j in range(32):
                ov[j] = 0
            for so in range(8):
                for s in range(8):
                    if trans == 0:
                        if blk[so, s] == 0:
                            continue
                        for a in range(4):
                            acc = ov[4*so+a]
                            for c in range(4):
                                acc += Mv[4*so+a, 4*s+c]*xv[4*s+c]
                            ov[4*so+a] = acc
                    else:
                        if blk[s, so] == 0:
                            continue
                        for a in range(4):
                            acc = ov[4*so+a]
                            for c in range(4):
                                acc += Mv[4*s+c, 4*so+a]*xv[4*s+c]
                            ov[4*so+a] = acc


@nb.njit(cache=True)
def _cons(Lh, Bp, a, cf, cb, valid, xp, xm, perm, ph, g5):
    """out[k] = sum_x sum_{S subset S2} sum_m Lh[k,x,S2,:] . g5 [ cf[S,S2,m] a[m,x] (1-g_m) Bp[k,x+m,S,:]
                                                              + cb[S,S2,m] a[m,x-m] (1+g_m) Bp[k,x-m,S,:] ]"""
    nk = Lh.shape[0]; V = Lh.shape[1]
    out = np.zeros(nk, np.complex128)
    F = np.empty(32, np.complex128); Bk = np.empty(32, np.complex128)
    for k in range(nk):
        acc = 0j
        for x in range(V):
            Lx = Lh[k, x]
            for m in range(4):
                y = xp[m, x]; z = xm[m, x]
                By = Bp[k, y]; Bz = Bp[k, z]
                am = a[m, x]; az = a[m, z]
                for j in range(32):
                    F[j] = 0; Bk[j] = 0
                for S in range(8):
                    for S2 in range(8):
                        if not valid[S, S2]:
                            continue
                        c1 = cf[S, S2, m]*am; c2 = cb[S, S2, m]*az
                        for i in range(4):
                            F[4*S2+i] += c1*By[4*S+i]; Bk[4*S2+i] += c2*Bz[4*S+i]
                for S2 in range(8):
                    for i in range(4):
                        pi = perm[m, i]; g = ph[m, i]
                        acc += g5[i]*Lx[4*S2+i]*((F[4*S2+i] - g*F[4*S2+pi]) + (Bk[4*S2+i] + g*Bk[4*S2+pi]))
        out[k] = acc
    return out


class Engine6(Engine3):
    def __init__(self, N, theta, poles, dtype=np.complex128):
        Engine3.__init__(self, N, theta, poles)
        self.dt = dtype

    def setup(self, ks, eps):
        Engine3.setup(self, ks, eps)
        del self.GT, self.ZT
        self.G = self.G.astype(self.dt); self.Z = self.Z.astype(self.dt)
        V = self.V; N = self.N; th = self.thS
        self.Ic = np.zeros((16, V, D), complex); self.Is = np.zeros((16, V, D), complex)
        self.comb = np.zeros((16, 4), complex); self.back = np.zeros(16, bool)
        for mu in range(4):
            evm, Um = np.linalg.eigh(self.Pm[mu]/2); evp, Up = np.linalg.eigh(self.Pp[mu]/2)
            em = Um[:, evm > 0.5].T; ep = Up[:, evp > 0.5].T
            nmu = self.n[:, mu]; amu0 = self.aD[mu, mu, 0]
            for r in range(4):
                k16 = mu*4 + r
                if r < 2:
                    self.comb[k16] = G5*em[r]
                else:
                    self.comb[k16] = G5*ep[r-2]; self.back[k16] = True
                for U in range(8):
                    TW = 7 ^ U; c = 1.0 + 0j
                    for j in range(3):
                        if TW >> j & 1:
                            c *= self.eps[j][mu]
                    k = 1 + popc(TW)
                    if r < 2:
                        base = np.exp(1j*th[U, mu])*np.exp(2j*np.pi*nmu/N)/V
                        self.Ic[k16, :, 4*U:4*U+4] = 2*alpha(k)*c*base[:, None]*em[r].conj()[None, :]
                        self.Is[k16, :, 4*U:4*U+4] = 2*alpha(k+1)*c*amu0*base[:, None]*em[r].conj()[None, :]
                    else:
                        self.Ic[k16, :, 4*U:4*U+4] = (2*beta(k)*c/V)*ep[r-2].conj()[None, :]
                        self.Is[k16, :, 4*U:4*U+4] = (2*beta(k+1)*c*amu0/V)*ep[r-2].conj()[None, :]
        self.Ic = self.Ic.astype(self.dt)
        self.backph = np.array([np.exp(-2j*np.pi*self.n[:, mu]/N)*np.exp(-1j*self.theta[mu]) for mu in range(4)])
        self.cf = self.cf.astype(complex); self.cb = self.cb.astype(complex)
        self.a_mu = [np.ascontiguousarray(self.aD[mu].astype(self.dt)) for mu in range(4)]

    def mv(self, M, x, trans):
        out = np.empty_like(x); _mvs(out, M, x, trans, BLK); return out

    def topos(self, X, forward):
        nk = X.shape[0]
        A = X.reshape((nk,) + self.dims + (D,))
        A = sfft.fftn(A, axes=(1, 2, 3, 4)) if forward else sfft.ifftn(A, axes=(1, 2, 3, 4))
        return A.reshape(nk, self.V, D)

    def right16(self, bpos):
        """(4,V,32) position-space b for the site-0 spinor basis -> (16,V,32) for all (mu,r)"""
        out = np.einsum('ks,svj->kvj', self.comb.astype(self.dt), bpos)
        for mu in range(4):
            for r in (2, 3):
                k = mu*4 + r
                out[k] = np.exp(-1j*self.theta[mu])*np.roll(out[k].reshape(self.dims + (D,)), 1, axis=mu).reshape(self.V, D)
        return out

    def con(self, Lh, Bp, mu):
        return _cons(Lh, Bp, self.a_mu[mu], self.cf, self.cb, self.valid, self.xp, self.xm, PERM, PH, G5).sum()

    def C_all(self):
        nc = self.nc; wc = self.wc; V = self.V
        e = np.zeros((4, V, D), self.dt)
        for s in range(4):
            e[s, :, s] = 1.0
        Cm = np.zeros(4, complex); self.parts = np.zeros((3, 4), complex)
        for c in range(nc):
            beta_ = self.mv(self.G[c], e, 0); alph_ = self.mv(self.G[c], self.Ic, 1)
            ZB = self.mv(self.Z, beta_, 0); ZA = self.mv(self.Z, alph_, 1)
            betap = self.right16(self.topos(beta_, False)); alphh = self.topos(alph_, True)
            for c2 in range(nc):
                Bc = self.mv(self.G[c2], ZB, 0); Lc = self.mv(self.G[c2], ZA, 1)
                if c2 == c:
                    Bm = np.einsum('ks,svj->kvj', self.comb, Bc)
                    for k in range(16):
                        if self.back[k]:
                            Bm[k] *= self.backph[k // 4][:, None]
                    sg = np.einsum('kvj,kvj->k', self.Is, Bm)
                Bp = self.right16(self.topos(Bc, False)); Lh = self.topos(Lc, True)
                for mu in range(4):
                    sl = slice(4*mu, 4*mu+4)
                    tB = -wc[c]*wc[c2]*self.con(Lh[sl], Bp[sl], mu)
                    Cm[mu] += tB; self.parts[1, mu] += tB
                    if c2 == c:
                        tA = wc[c]*(self.con(Lh[sl], betap[sl], mu) + self.con(alphh[sl], Bp[sl], mu))
                        tS = -wc[c]*sg[sl].sum()
                        Cm[mu] += tA + tS; self.parts[0, mu] += tA; self.parts[2, mu] += tS
        return Cm

    def sigma(self, ks, eps):
        self.setup(ks, eps)
        return -1j*self.C_all().sum()/120
