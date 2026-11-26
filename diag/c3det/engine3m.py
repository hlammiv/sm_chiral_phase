# engine3 with the Wilson mass from env KC_M0 (via gam5m.B0)
"""Fast exact chaos-3 tadpole: same quantity as engine.py / engine2.py, reorganised as momentum-diagonal propagation
plus position-space bilinears.

  eps(H) = H sum_j w_j (H^2+s_j^2)^-1 = sum_c w_c G_c,  G_c = (H - z_c)^-1,  z_c = +- i s_j,  w_c = w_j/2   (exact)
With H = H_W (only the external plane-wave tags W1..W3: momentum-diagonal 32x32 sector(8) x spin(4) blocks per
momentum n), Z := V (1+X_W)^-1 Kinv P  (32x32 per n), and the two internal-photon ends delta (unit field on link
(0,mu)) and a (= a^(mu), the D-weighted field), the multilinear coefficient C_mu = d_a d_delta Tr log(1+X) is
  term A = sum_c w_c { Tr[h_d (G_c Z G_c) h_a G_c] + Tr[h_d G_c h_a (G_c Z G_c)] - Tr[h_ad G_c Z G_c] }
  term B = - sum_{c,c'} w_c w_c' Tr[h_d (G_c Z G_c') h_a (G_c' Z G_c)]
(from d^2 G = G h_a G h_d G + G h_d G h_a G - G h_ad G and d_a d_d Tr log(1+X) = Tr[Y d^2X] - Tr[Y d_aX Y d_dX]).
h_d = sum_r |o_r><i_r| has rank 4 (sites 0 and mu^), so every trace is sum_r <l| h_a |b> with
  b = (momentum-diagonal operator) o_r,  l = (operator)^T i_r,
evaluated as sum_x fft(l)(x) . (h_a ifft(b))(x)  (h_a a local stencil with the field a^(mu)).  h_ad is local.
sigma = (-i/120) sum_mu C_mu  (see engine.py for the normalisation and the phi-representation conventions).
"""
import os, sys, numpy as np, numba as nb, scipy.fft as sfft
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..'))
import gam5m as gam5; sys.modules.setdefault("gam5", gam5)

GAM = np.ascontiguousarray(gam5.GAM)
G5 = gam5.G5.astype(float)
PERM = np.array([np.argmax(np.abs(GAM[m]), 1) for m in range(4)])
PH = np.array([GAM[m][np.arange(4), PERM[m]] for m in range(4)])
NSEC = 8; D = 32


def alpha(k): return -0.5*(1j)**k
def beta(k): return -0.5*(-1j)**k
def popc(x): return bin(x).count('1')


@nb.njit(cache=True)
def _contract(Lh, Bp, a, cf, cb, valid, xp, xm, perm, ph, g5):
    """out[k] = sum_x sum_{S subset S'} sum_m Lh[k,S',:,x] . g5 [ cf[S,S',m] a[m,x] (1-g_m) Bp[k,S,:,x+m]
                                                              + cb[S,S',m] a[m,x-m] (1+g_m) Bp[k,S,:,x-m] ]"""
    nk = Lh.shape[0]; V = Lh.shape[3]
    out = np.zeros(nk, np.complex128)
    F = np.empty((4, V), np.complex128); Bk = np.empty((4, V), np.complex128)
    for k in range(nk):
        acc = 0j
        for m in range(4):
            for S2 in range(8):
                any_ = False
                for i in range(4):
                    for x in range(V):
                        F[i, x] = 0; Bk[i, x] = 0
                for S in range(8):
                    if not valid[S, S2]:
                        continue
                    any_ = True
                    c1 = cf[S, S2, m]; c2 = cb[S, S2, m]
                    for i in range(4):
                        src = Bp[k, S, i]
                        for x in range(V):
                            F[i, x] += c1*src[x]; Bk[i, x] += c2*src[x]
                if not any_:
                    continue
                for i in range(4):
                    pi = perm[m, i]; g = ph[m, i]; s = g5[i]
                    L = Lh[k, S2, i]; Fi = F[i]; Fp = F[pi]; Bi = Bk[i]; Bq = Bk[pi]
                    for x in range(V):
                        y = xp[m, x]; z = xm[m, x]
                        acc += s*L[x]*(a[m, x]*(Fi[y] - g*Fp[y]) + a[m, z]*(Bi[z] + g*Bq[z]))
        out[k] = acc
    return out


class Engine3:
    def __init__(self, N, theta, poles):
        self.N = N; self.V = V = N**4; self.dims = (N,)*4
        self.theta = np.asarray(theta, float)
        w = np.array([a for a, b in poles]); sig = np.array([b for a, b in poles])
        self.zc = np.concatenate([1j*np.sqrt(sig), -1j*np.sqrt(sig)]); self.wc = np.concatenate([w/2, w/2])
        self.w = w; self.sig = sig; self.nc = len(self.zc)
        n = np.stack(np.meshgrid(*[np.arange(N)]*4, indexing='ij'), -1).reshape(-1, 4)
        self.n = n; self.pbase = 2*np.pi*n/N
        idx = np.arange(V).reshape(self.dims)
        self.xp = np.array([np.roll(idx, -1, axis=m).ravel() for m in range(4)])
        self.xm = np.array([np.roll(idx, 1, axis=m).ravel() for m in range(4)])
        q = self.pbase; f = np.exp(1j*q) - 1; qh2 = (np.abs(f)**2).sum(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            P = np.eye(4)[None] - f[:, :, None]*f.conj()[:, None, :]/qh2[:, None, None]
            F = P/qh2[:, None, None]
        F[0] = 0
        Fg = F.reshape(self.dims + (4, 4))
        aD = np.array([[sfft.fftn(Fg[..., m, v]).ravel()/V for v in range(4)] for m in range(4)])
        assert np.abs(aD.imag).max() < 1e-12*np.abs(aD).max()
        self.aD = np.ascontiguousarray(aD.real.astype(complex))
        E = np.eye(4); self.Pm = [E - GAM[m] for m in range(4)]; self.Pp = [E + GAM[m] for m in range(4)]

    def setup(self, ks, eps):
        ks = np.asarray(ks, float); eps = np.asarray(eps, complex); V = self.V
        K = np.zeros((8, 4))
        for s in range(8):
            for j in range(3):
                if s >> j & 1:
                    K[s] += ks[j]
        assert np.allclose(np.exp(1j*K[7]), 1), K[7]
        K[7] = 0
        self.thS = th = self.theta[None] + K
        Hm = np.zeros((V, D, D), complex); E0 = np.zeros((V, D, D), complex)
        Vm = np.zeros((V, D, 16), complex); KiP = np.zeros((V, 16, D), complex)
        r_err = 0
        for s in range(8):
            p = self.pbase + th[s]
            b = gam5.B0 - np.cos(p).sum(1); o2 = b**2 + (np.sin(p)**2).sum(1)
            H = (b[:, None, None]*np.eye(4)[None] + 1j*np.einsum('vm,mac->vac', np.sin(p), GAM))*G5[None, :, None]
            ev, U = np.linalg.eigh(H)
            vp = U[:, :, 2:]; Ki = np.linalg.inv(2*vp[:, :2, :])
            r = (self.w[None, :]/(o2[:, None] + self.sig[None, :])).sum(1)
            r_err = max(r_err, np.abs(r*np.sqrt(o2) - 1).max())
            sl = slice(4*s, 4*s+4); cs = slice(2*s, 2*s+2)
            Hm[:, sl, sl] = H; E0[:, sl, sl] = H*r[:, None, None]
            Vm[:, sl, cs] = vp; KiP[:, cs, 4*s:4*s+2] = Ki
        self.ratErr = r_err
        for s in range(8):
            for TW in range(1, 8):
                if TW & s:
                    continue
                k = popc(TW); so = s | TW
                c = np.ones(4, complex)
                for j in range(3):
                    if TW >> j & 1:
                        c = c*eps[j]
                pin = self.pbase + th[s]; pout = self.pbase + th[so]
                M = np.zeros((V, 4, 4), complex)
                for m in range(4):
                    cf = c[m]*alpha(k)*np.exp(1j*pin[:, m]); cb = c[m]*beta(k)*np.exp(-1j*pout[:, m])
                    M += cf[:, None, None]*self.Pm[m][None] + cb[:, None, None]*self.Pp[m][None]
                Hm[:, 4*so:4*so+4, 4*s:4*s+4] = M*G5[None, :, None]
        I = np.eye(D)[None]
        self.G = np.array([np.linalg.inv(Hm - z*I) for z in self.zc])         # (nc,V,32,32)
        epsW = np.einsum('c,cvij->vij', self.wc, self.G)
        X = KiP @ (epsW - E0) @ Vm
        Y = np.linalg.inv(np.eye(16)[None] + X)
        self.Z = Vm @ Y @ KiP                                                  # (V,32,32)
        self.GT = np.ascontiguousarray(np.swapaxes(self.G, 2, 3)); self.ZT = np.ascontiguousarray(np.swapaxes(self.Z, 1, 2))
        # a-vertex coefficient tables  cf[S,S',m], cb[S,S',m] for S subset S'
        cf = np.zeros((8, 8, 4), complex); cb = np.zeros((8, 8, 4), complex); valid = np.zeros((8, 8), bool)
        for S in range(8):
            for S2 in range(8):
                if S & ~S2:
                    continue
                TW = S2 ^ S; k = 1 + popc(TW)
                c = np.ones(4, complex)
                for j in range(3):
                    if TW >> j & 1:
                        c = c*eps[j]
                cf[S, S2] = c*alpha(k)*np.exp(1j*th[S]); cb[S, S2] = c*beta(k)*np.exp(-1j*th[S2]); valid[S, S2] = True
        self.cf, self.cb, self.valid = cf, cb, valid
        self.eps = eps

    # vectors are (V, 32, nk) momentum-space; FFT helpers to/from (nk, 8, 4, V) position space
    def _pos(self, X, forward):
        V = self.V; nk = X.shape[2]
        A = np.ascontiguousarray(np.transpose(X, (2, 1, 0))).reshape((nk*D,) + self.dims)
        A = sfft.fftn(A, axes=(1, 2, 3, 4)) if forward else sfft.ifftn(A, axes=(1, 2, 3, 4))
        return np.ascontiguousarray(A.reshape(nk, 8, 4, V))

    def _ends(self, mu):
        V = self.V; N = self.N; th = self.thS
        evm, Um = np.linalg.eigh(self.Pm[mu]/2); evp, Up = np.linalg.eigh(self.Pp[mu]/2)
        em = Um[:, evm > 0.5].T; ep = Up[:, evp > 0.5].T
        nmu = self.n[:, mu]
        O = np.zeros((V, D, 4), complex)
        for r in range(4):
            if r < 2:
                O[:, 0:4, r] = (G5*em[r])[None, :]
            else:
                O[:, 0:4, r] = np.exp(-2j*np.pi*nmu/N)[:, None]*(np.exp(-1j*th[0, mu])*G5*ep[r-2])[None, :]
        Ic = np.zeros((V, D, 4), complex); Is = np.zeros((V, D, 4), complex)
        amu0 = self.aD[mu, mu, 0]
        for U in range(8):
            TW = 7 ^ U
            c = 1.0 + 0j
            for j in range(3):
                if TW >> j & 1:
                    c *= self.eps[j][mu]
            k = 1 + popc(TW)
            for r in range(4):
                if r < 2:
                    base = np.exp(1j*th[U, mu])*np.exp(2j*np.pi*nmu/N)[:, None]/V*em[r].conj()[None, :]
                    Ic[:, 4*U:4*U+4, r] = 2*alpha(k)*c*base; Is[:, 4*U:4*U+4, r] = 2*alpha(k+1)*c*amu0*base
                else:
                    base = np.ones(V)[:, None]/V*ep[r-2].conj()[None, :]
                    Ic[:, 4*U:4*U+4, r] = 2*beta(k)*c*base; Is[:, 4*U:4*U+4, r] = 2*beta(k+1)*c*amu0*base
        return O, Ic, Is

    def C_mu(self, mu):
        nc = self.nc; wc = self.wc
        O, Ic, Is = self._ends(mu)
        a = self.aD[mu]
        con = lambda Lh, Bp: _contract(Lh, Bp, a, self.cf, self.cb, self.valid, self.xp, self.xm, PERM, PH, G5)
        beta_ = np.concatenate([self.G[c] @ O for c in range(nc)], axis=2)      # (V,32,4nc), col = c*4+r
        alph_ = np.concatenate([self.GT[c] @ Ic for c in range(nc)], axis=2)
        ZB = self.Z @ beta_; ZA = self.ZT @ alph_
        betap = self._pos(beta_, False); alphh = self._pos(alph_, True)
        wk = np.repeat(wc, 4)
        tA = 0j; tB = 0j; tS = 0j
        for c2 in range(nc):
            Bc = self.G[c2] @ ZB; Lc = self.GT[c2] @ ZA
            sl = slice(4*c2, 4*c2+4)
            tS -= wc[c2]*np.einsum('vir,vir->', Is, Bc[:, :, sl])
            Bp = self._pos(Bc, False); Lh = self._pos(Lc, True)
            tB -= wc[c2]*(wk*con(Lh, Bp)).sum()
            tA += wc[c2]*(con(Lh[sl], betap[sl]).sum() + con(alphh[sl], Bp[sl]).sum())
        self.parts = (tA, tB, tS)
        return tA + tB + tS

    def sigma(self, ks, eps):
        self.setup(ks, eps)
        return -1j*sum(self.C_mu(mu) for mu in range(4))/120
