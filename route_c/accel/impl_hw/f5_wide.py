"""Prototype: PertFast with (a) numba ELL kernel (kern.ell_r, re/im explicit on the float view) that vectorises
over a WIDE probe batch (nb = 32..64), (b) optional complex64 storage/arithmetic (trace accumulated in
complex128), (c) optional 4d DFT by per-axis dense matmuls with the antiperiodic twist folded into the axis-3
matrix (replaces pocketfft + two elementwise twist passes; good for small L).
Same algorithm and interface as f5_fast.PertFast:  PertWide(dims, npole, dtype=np.complex64, fft='dft')."""
import sys, os, numpy as np
import scipy.fft as sfft
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f5_c64 import PertC64
from kern import ell_r


class PertWide(PertC64):
    def __init__(self, dims, npole=12, apbc=(0, 0, 0, 1), maxord=5, workers=1, dtype=np.complex64, fft='dft'):
        super().__init__(dims, npole=npole, apbc=apbc, maxord=maxord, workers=workers, dtype=dtype)
        self.rt = np.float32 if self.dt == np.complex64 else np.float64
        self.fft = fft
        if fft == 'dft':
            Wf, Wb = [], []
            for m, L in enumerate(self.dims):
                W = np.exp(-2j*np.pi*np.outer(np.arange(L), np.arange(L))/L)/np.sqrt(L)
                tw = np.exp(-1j*np.pi*np.arange(L)/L) if apbc[m] else np.ones(L)
                Wf.append((W*tw[None, :]).astype(self.dt))              # F diag(tw)
                Wb.append((np.conj(tw)[:, None]*np.conj(W).T).astype(self.dt))   # diag(tw*) F^-1
            self.Wf, self.Wb = Wf, Wb

    def _dft(self, g, Ws):
        d = self.dims; ns, nb = g.shape[0], g.shape[-1]
        g = np.matmul(Ws[0], g.reshape(ns, d[0], -1))
        g = np.matmul(Ws[1], g.reshape(ns, d[0], d[1], -1))
        g = np.matmul(Ws[2], g.reshape(ns, d[0], d[1], d[2], -1))
        g = np.matmul(Ws[3], g.reshape(ns, d[0], d[1], d[2], d[3], nb))
        return g

    def to_mom(self, psi):
        if self.fft == 'dft':
            return self._dft(psi, self.Wf)
        return super().to_mom(psi)

    def to_pos(self, pt):
        if self.fft == 'dft':
            return self._dft(pt, self.Wb)
        return super().to_pos(pt)

    def set_field(self, A):
        super().set_field(A)
        self.ELL = []
        for H in self.H:
            nnz = np.diff(H.indptr); K = nnz.max()
            col = np.zeros((self.N, K), np.int32); val = np.zeros((self.N, K), self.dt)
            for i0 in range(K):           # pad rows with explicit zeros (col 0) if nnz not constant
                sel = nnz > i0
                col[sel, i0] = H.indices[H.indptr[:-1][sel] + i0]; val[sel, i0] = H.data[H.indptr[:-1][sel] + i0]
            self.ELL.append((col, val.real.astype(self.rt).copy(), val.imag.astype(self.rt).copy()))

    def hacc(self, k, x, out, nrow=None):
        col, vr, vi = self.ELL[k]; nb = x.shape[-1]; nrow = self.N if nrow is None else nrow
        assert x.flags.c_contiguous and out.flags.c_contiguous
        ell_r(nrow, col, vr, vi, x.reshape(self.N, nb).view(self.rt), out.reshape(-1, nb).view(self.rt))
