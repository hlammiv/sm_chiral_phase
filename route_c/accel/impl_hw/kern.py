"""numba ELL kernels for out[:nrow] += H x on the interleaved complex layout of PertFast (x: (N, nb) complex,
row-major, nb contiguous).  H has a constant 16 or 17 nnz per row (ELL = CSR reshaped).
ell_c: complex arithmetic with a per-row local accumulator (vectorises over nb when nb >= 16).
ell_r: same on the float view (N, 2nb) with explicit re/im (a+ib)(xr+ixi)."""
import numpy as np, numba as nbm


@nbm.njit(fastmath=True, boundscheck=False, cache=True)
def ell_c(nrow, col, val, x, out):
    k = col.shape[1]; m = x.shape[1]
    acc = np.empty(m, x.dtype)
    for i in range(nrow):
        for q in range(m):
            acc[q] = 0
        for j in range(k):
            c = col[i, j]; a = val[i, j]
            for q in range(m):
                acc[q] += a*x[c, q]
        for q in range(m):
            out[i, q] += acc[q]


@nbm.njit(fastmath=True, boundscheck=False, cache=True)
def ell_r(nrow, col, vr, vi, x, out):
    """x, out: float view (N, 2nb), interleaved re,im"""
    k = col.shape[1]; m = x.shape[1]//2
    ar = np.empty(m, x.dtype); ai = np.empty(m, x.dtype)
    for i in range(nrow):
        for q in range(m):
            ar[q] = 0; ai[q] = 0
        for j in range(k):
            c = col[i, j]; a = vr[i, j]; b = vi[i, j]
            for q in range(m):
                xr = x[c, 2*q]; xi = x[c, 2*q+1]
                ar[q] += a*xr - b*xi
                ai[q] += a*xi + b*xr
        for q in range(m):
            out[i, 2*q] += ar[q]; out[i, 2*q+1] += ai[q]
