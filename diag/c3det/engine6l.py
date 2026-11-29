"""Engine6 with a memory-lean setup (same numbers; peak ~150 kB/site instead of ~550 kB/site):
the tables of the previous sample are freed first, G is filled pole by pole directly in the working dtype,
and the unused transposed copies GT, ZT of Engine3.setup are never built."""
import numpy as np
from engine3 import GAM, G5, D, alpha, beta, popc
from engine6 import Engine6


class Engine6L(Engine6):
    def setup(self, ks, eps):
        for nm in ('G', 'Z', 'Ic', 'Is'):
            if hasattr(self, nm):
                delattr(self, nm)
        # ---- Engine3.setup, lean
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
            b = 3.0 - np.cos(p).sum(1); o2 = b**2 + (np.sin(p)**2).sum(1)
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
        self.G = np.empty((self.nc, V, D, D), self.dt)
        epsW = -E0; del E0
        idg = np.arange(D)
        for c, z in enumerate(self.zc):
            Hm[:, idg, idg] -= z
            g = np.linalg.inv(Hm)
            Hm[:, idg, idg] += z
            epsW += self.wc[c]*g
            self.G[c] = g; del g
        del Hm
        X = KiP @ epsW @ Vm; del epsW
        Y = np.linalg.inv(np.eye(16)[None] + X); del X
        self.Z = (Vm @ Y @ KiP).astype(self.dt); del Vm, Y, KiP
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
        # ---- Engine6.setup tail (unchanged)
        N = self.N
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
