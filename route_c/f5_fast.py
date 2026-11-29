"""Fast drop-in variant of f5.Pert (same interface, same results to rounding).

Changes w.r.t. f5.py (the physics and the algorithm are unchanged):
 * set_field builds, once per configuration, the order-k vertex h_k (k = 0..maxord) of H(sA) = g5 D_W
   as a scipy.sparse CSR matrix on the flattened (spin, site) index, with the spin projections (1 +- g_mu),
   the shifts, the boundary signs and g5 folded in (17 nnz per row for k = 0, 16 for k >= 1).
 * Internal field layout is (spin=4, L0, L1, L2, L3, nb): the nb probe vectors are the trailing, contiguous
   axis, so one CSR x dense-block product (scipy's csr_matvecs, accumulating in place) applies h_k to all
   nb vectors with a single pass over the matrix.  proj() disappears.
 * Sums like sum_b h_b y_{m-b} are accumulated in place into one output buffer (no temporaries).
 * The final eps v only needs the P = (1+g5)/2 rows (spin 0,1): the last stage uses the first 2V rows of
   the CSR matrices only, and the eps0 subtraction is done directly in momentum space (where v already
   lives as Vp c), saving two 4-spinor FFTs per order.
FFTs are scipy.fft with workers as in Pert.  Memory: 6 CSR matrices, nnz = (17 + 5*16)*4V, 20 B each
(complex128 + int32): 31 MB at 8^4, 0.16 GB at 12^4 per process, plus the (3 x 6 + few) work fields.
Evaluated and rejected: numba stencil kernels (several layouts) were slower than CSR here.
"""
import numpy as np, time
import scipy.fft as sfft
import scipy.sparse as sp
from f5 import Pert, B0

try:
    from scipy.sparse._sparsetools import csr_matvecs as _csr_matvecs
except Exception:          # fallback: public API (one temporary per product)
    _csr_matvecs = None


class PertFast(Pert):
    def __init__(self, dims, npole=12, apbc=(0, 0, 0, 1), maxord=5, workers=1):
        super().__init__(dims, npole=npole, apbc=apbc, maxord=maxord, workers=workers)
        dims, V = self.dims, self.V
        self.AXF = (1, 2, 3, 4)
        self.twN, self.twcN = self.tw[..., None], self.twc[..., None]
        self.GN = [(wj, G[..., None]) for wj, G in self.G]
        self.VpN, self.KinvN = self.Vp[..., None], self.Kinv[..., None]
        self.E0P = self.E0[:2, ..., None]                                    # P rows of eps0 in momentum space
        site = np.arange(V).reshape(dims)
        self.fwd = [np.roll(site, -1, axis=m).ravel() for m in range(4)]    # x + m
        self.bwd = [np.roll(site, 1, axis=m).ravel() for m in range(4)]     # x - m
        self.N = 4*V

    # ---- transforms, layout (spin, dims, nb)
    def to_mom(self, psi):
        return sfft.fftn(psi*self.twN, axes=self.AXF, norm='ortho', workers=self.workers)
    def to_pos(self, pt):
        return sfft.ifftn(pt, axes=self.AXF, norm='ortho', workers=self.workers)*self.twcN

    def set_field(self, A):
        super().set_field(A)                     # cp, cm (kept for reference / cross-checks)
        V, N = self.V, self.N
        x = np.arange(V)
        self.H = []
        for k in range(self.maxord+1):
            rows, cols, vals = [], [], []
            for s in range(4):
                g = self.g5[s]
                if k == 0:
                    rows.append(s*V + x); cols.append(s*V + x); vals.append(np.full(V, B0*g, complex))
                for m in range(4):
                    ps, ph = self.perm[m][s], self.ph[m].ravel()[s]
                    cp = self.cp[k][m].ravel(); cm = self.cm[k][m].ravel()
                    xf, xb = self.fwd[m], self.bwd[m]
                    # cp(x) (1 - g_m) psi(x+m)
                    rows += [s*V + x, s*V + x]; cols += [s*V + xf, ps*V + xf]; vals += [g*cp, -g*ph*cp]
                    # cm(x-m) (1 + g_m) psi(x-m)
                    rows += [s*V + x, s*V + x]; cols += [s*V + xb, ps*V + xb]; vals += [g*cm[xb], g*ph*cm[xb]]
            H = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(N, N)).tocsr()
            H.sum_duplicates(); H.sort_indices()
            H.indptr = H.indptr.astype(np.int32); H.indices = H.indices.astype(np.int32)
            self.H.append(H)

    def hacc(self, k, x, out, nrow=None):
        """out += h_k x  (x, out: C-contiguous complex (4, dims, nb)); nrow < N: only the first nrow rows."""
        H = self.H[k]; nb = x.shape[-1]; nrow = self.N if nrow is None else nrow
        if _csr_matvecs is not None:
            _csr_matvecs(nrow, self.N, nb, H.indptr, H.indices, H.data, x.reshape(-1), out.reshape(-1))
        else:
            o = out.reshape(-1, nb); o[:nrow] += (H[:nrow] @ x.reshape(self.N, nb))

    def hs(self, F, m, a0, a1, out, ns=4):
        """out += sum_{a=a0}^{a1} h_a F[m-a]  (F stacked (n, 4, dims, nb); out C-contiguous (4, dims, nb));
        ns = 2: only the P rows (spin 0,1) of out are computed."""
        for a in range(a0, a1+1):
            self.hacc(a, F[m-a], out, nrow=ns*self.V)

    def eps_series_P(self, v, vh, lo):
        """v, vh: dicts order -> position / momentum field (orders lo..M).  Returns the P rows (spin 0,1) of
        [eps(H(s)) - eps0] v(s) in momentum space, orders lo+1..M."""
        M = self.maxord
        shp = v[lo].shape
        ACC = np.zeros((M+1,)+shp, complex)
        Y = np.zeros((M+1,)+shp, complex); Z = np.zeros((M+1,)+shp, complex)
        zp = np.zeros((1,)+shp, complex); t = np.zeros(shp, complex)
        for wj, G in self.GN:
            for m in range(lo, M+1):
                if m > lo:
                    zp[0] = 0
                    self.hs(Y, m, 1, m-lo, zp[0])                 # zp = sum_{b>=1} h_b y_{m-b}
                    t[...] = 0
                    self.hs(zp, 0, 0, 0, t)                        # h_0 zp
                    self.hs(Z, m, 1, m-lo, t)                      # + sum_{a>=1} h_a z_{m-a}
                    rhs = v[m] - t if m in v else -t
                else:
                    zp[0] = 0; rhs = v[m]
                ym = self.to_pos(self.to_mom(rhs)*G)
                ACC[m] += wj*ym
                if m < M:
                    Y[m] = ym
                    Z[m] = zp[0]
                    self.hs(Y, m, 0, 0, Z[m])                      # z_m = zp + h_0 y_m
        out = {}
        for m in range(lo+1, M+1):
            o = np.zeros(shp, complex)
            self.hs(ACC, m, 0, m-lo, o, ns=2)
            oh = self.to_mom(o[:2])
            if m in vh:
                oh -= np.einsum('ab...,b...->a...', self.E0P, vh[m])
            out[m] = oh
        return out

    def X(self, cser, lo):
        vh = {m: self.VpN[:, 0]*c[0] + self.VpN[:, 1]*c[1] for m, c in cser.items()}
        v = {m: np.ascontiguousarray(self.to_pos(f)) for m, f in vh.items()}
        e = self.eps_series_P(v, vh, lo)
        return {m: self.KinvN[:, 0]*ft[0] + self.KinvN[:, 1]*ft[1] for m, ft in e.items()}

    def logdet_coeffs(self, A, nb=32, probes=None, verbose=False):
        self.set_field(A)
        V, M = self.V, self.maxord
        probes = np.arange(2*V) if probes is None else np.asarray(probes)
        coef = np.zeros(M+1, complex); t0 = time.time()
        for start in range(0, len(probes), nb):
            idx = probes[start:start+nb]; n = len(idx); pf, aa = idx//2, idx % 2
            c0 = np.zeros((2, V, n), complex); c0[aa, pf, np.arange(n)] = 1
            cur = {0: c0.reshape((2,)+self.dims+(n,))}
            for k in range(1, M+1):
                cur = self.X(cur, k-1)
                for m, c in cur.items():
                    coef[m] += (-1)**(k+1)/k*c.reshape(2, V, n)[aa, pf, np.arange(n)].sum()
            if verbose:
                print(f"  probes {start+n}/{len(probes)}  [{time.time()-t0:.1f}s]", flush=True)
        return coef[1:]
