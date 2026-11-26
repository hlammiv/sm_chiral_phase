"""complex64 variant of f5_fast.PertFast (same algorithm; storage + arithmetic in single precision,
trace accumulation in complex128).  PertC64(dims, npole, ..., dtype=np.complex64)."""
import sys, os, numpy as np
import scipy.fft as sfft
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from f5_fast import PertFast, _csr_matvecs


class PertC64(PertFast):
    def __init__(self, dims, npole=12, apbc=(0, 0, 0, 1), maxord=5, workers=1, dtype=np.complex64):
        super().__init__(dims, npole=npole, apbc=apbc, maxord=maxord, workers=workers)
        self.dt = dt = np.dtype(dtype); rt = np.float32 if dt == np.complex64 else np.float64
        self.twN, self.twcN = self.twN.astype(dt), self.twcN.astype(dt)
        self.GN = [(rt(wj), G.astype(rt)) for wj, G in self.GN]
        self.VpN, self.KinvN, self.E0P = self.VpN.astype(dt), self.KinvN.astype(dt), self.E0P.astype(dt)

    def set_field(self, A):
        super().set_field(A)
        for H in self.H:
            H.data = H.data.astype(self.dt)

    def hacc(self, k, x, out, nrow=None):
        H = self.H[k]; nb = x.shape[-1]; nrow = self.N if nrow is None else nrow
        _csr_matvecs(nrow, self.N, nb, H.indptr, H.indices, H.data, x.reshape(-1), out.reshape(-1))

    def eps_series_P(self, v, vh, lo):
        M, dt = self.maxord, self.dt
        shp = v[lo].shape
        ACC = np.zeros((M+1,)+shp, dt)
        Y = np.zeros((M+1,)+shp, dt); Z = np.zeros((M+1,)+shp, dt)
        zp = np.zeros((1,)+shp, dt); t = np.zeros(shp, dt)
        for wj, G in self.GN:
            for m in range(lo, M+1):
                if m > lo:
                    zp[0] = 0
                    self.hs(Y, m, 1, m-lo, zp[0])
                    t[...] = 0
                    self.hs(zp, 0, 0, 0, t)
                    self.hs(Z, m, 1, m-lo, t)
                    rhs = v[m] - t if m in v else -t
                else:
                    zp[0] = 0; rhs = v[m]
                ym = self.to_pos(self.to_mom(rhs)*G)
                ACC[m] += wj*ym
                if m < M:
                    Y[m] = ym
                    Z[m] = zp[0]
                    self.hs(Y, m, 0, 0, Z[m])
        out = {}
        for m in range(lo+1, M+1):
            o = np.zeros(shp, dt)
            self.hs(ACC, m, 0, m-lo, o, ns=2)
            oh = self.to_mom(o[:2])
            if m in vh:
                oh -= np.einsum('ab...,b...->a...', self.E0P, vh[m])
            out[m] = oh
        return out

    def logdet_coeffs(self, A, nb=32, probes=None, verbose=False):
        self.set_field(A)
        V, M = self.V, self.maxord
        probes = np.arange(2*V) if probes is None else np.asarray(probes)
        coef = np.zeros(M+1, complex)
        for start in range(0, len(probes), nb):
            idx = probes[start:start+nb]; n = len(idx); pf, aa = idx//2, idx % 2
            c0 = np.zeros((2, V, n), self.dt); c0[aa, pf, np.arange(n)] = 1
            cur = {0: c0.reshape((2,)+self.dims+(n,))}
            for k in range(1, M+1):
                cur = self.X(cur, k-1)
                for m, c in cur.items():
                    coef[m] += (-1)**(k+1)/k*c.reshape(2, V, n)[aa, pf, np.arange(n)].astype(complex).sum()
        return coef[1:]
