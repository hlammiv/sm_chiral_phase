"""gam5 with the Wilson mass from env KC_M0 (default -1, identical to gam5.py); numba cache off."""
"""Momentum-space five-photon vertex of route C (same algorithm as f5.py / f5_fast.py, but for a field that is a
sum of 5 'tagged' complex plane waves  A(x) = sum_j t_j eps_j e^{i k_j x},  t_j^2 = 0).

The coefficient of t1 t2 t3 t4 t5 in c5[A] (c5 = order-5 coefficient of log det(1+X), holomorphic in A) is
   Chat(k; eps) = sum_p  loop(p; k, eps)      (sum over the 2 eps=+1 basis states at each fermion momentum p)
Everything is diagonal in momentum except the vertices, so each fermion probe momentum p only couples to the 32
momenta p + K_S (S subset of {1..5}, K_S = sum_{j in S} k_j); the multilinear (nilpotent-ring) algebra on these
32 'subset' components reproduces the s-series of f5.py exactly (order m <-> |S| = m).
Rational approximation of (H^2)^-1/2: same poles as f5.Pert (passed in).
"""
import numpy as np, numba as nb, sys, os
M0 = float(os.environ.get("KC_M0", "-1.0")); B0 = 4.0 + M0      # Wilson mass (r=1); B0 = 3 <-> m0 = -1
_CACHE = False
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'route_c'))
from f5 import gammas, inv_sqrt_poles

GAM, G5 = gammas()
GAM = np.array(GAM)                       # (4,4,4)
def _tabs(nw):
    NS = 1 << nw
    pop = np.array([bin(s).count('1') for s in range(NS)])
    order = np.array(sorted(range(NS), key=lambda s: (pop[s], s)), dtype=np.int64)
    return pop, order
POP, ORDER = _tabs(5)

def _pairs(nw=5):
    """for each target S: list of (Sprime, T) with T nonempty subset of S, Sprime = S minus T"""
    off = [0]; sp = []; tt = []
    for S in range(1 << nw):
        T = S
        while T:
            sp.append(S ^ T); tt.append(T)
            T = (T - 1) & S
        off.append(len(sp))
    return np.array(off), np.array(sp), np.array(tt)
OFF, SP, TT = _pairs()                    # 211 pairs
TABS = {nw: _tabs(nw) + _pairs(nw) for nw in range(1, 6)}

@nb.njit(cache=_CACHE)
def _h0(q, gam, g5):
    H = np.zeros((4, 4), np.complex128)
    b = B0
    for m in range(4):
        b -= np.cos(q[m])
    for a in range(4):
        H[a, a] += b
    for m in range(4):
        s = np.sin(q[m])
        for a in range(4):
            for c in range(4):
                H[a, c] += 1j*s*gam[m, a, c]
    for a in range(4):
        for c in range(4):
            H[a, c] *= g5[a]
    om2 = b*b
    for m in range(4):
        om2 += np.sin(q[m])**2
    return H, om2

@nb.njit(cache=_CACHE)
def _mv(M, x, out, sign):
    # out(4,2) += sign * M(4x4) @ x(4,2)  (or 2-row variants handled by caller)
    for a in range(M.shape[0]):
        for c in range(x.shape[1]):
            acc = 0j
            for b in range(M.shape[1]):
                acc += M[a, b]*x[b, c]
            out[a, c] += sign*acc

@nb.njit(cache=_CACHE)
def _loop_point(p, K, E, pop, order, off, sp, tt, gam, g5, w, sig):
    """value at one fermion momentum p of sum_k (-1)^{k+1}/k Tr X^k  restricted to the full subset (both probes)."""
    npo = w.shape[0]; NS = pop.shape[0]; nw = pop[NS-1]; FULL = NS - 1
    H0 = np.zeros((NS, 4, 4), np.complex128); om2 = np.zeros(NS)
    Vp = np.zeros((NS, 4, 2), np.complex128); Ki = np.zeros((NS, 2, 2), np.complex128)
    E0 = np.zeros((NS, 4, 4), np.complex128); eq = np.zeros((NS, 4), np.complex128)
    q = np.zeros(4)
    for S in range(NS):
        for m in range(4):
            q[m] = p[m] + K[S, m]
            eq[S, m] = np.exp(1j*q[m])
        H, o2 = _h0(q, gam, g5)
        H0[S] = H; om2[S] = o2
        ev, U = np.linalg.eigh(H)
        Vp[S, :, 0] = U[:, 2]; Vp[S, :, 1] = U[:, 3]
        a00 = 2*U[0, 2]; a01 = 2*U[0, 3]; a10 = 2*U[1, 2]; a11 = 2*U[1, 3]
        det = a00*a11 - a01*a10
        Ki[S, 0, 0] = a11/det; Ki[S, 0, 1] = -a01/det; Ki[S, 1, 0] = -a10/det; Ki[S, 1, 1] = a00/det
        r = 0.0
        for j in range(npo):
            r += w[j]/(o2 + sig[j])
        E0[S] = H*r
    # vertex matrices for pairs (S', T): g5 sum_mu E_T,mu [al e^{i q_S' mu}(1-g_mu) + be e^{-i q_{S' u T} mu}(1+g_mu)]
    npair = sp.shape[0]
    M = np.zeros((npair, 4, 4), np.complex128)
    for ip in range(npair):
        Spr = sp[ip]; T = tt[ip]; k = pop[T]
        al = -0.5*(1j)**k; be = -0.5*(-1j)**k
        St = Spr | T
        for m in range(4):
            e = E[T, m]
            if e == 0:
                continue
            cf = e*al*eq[Spr, m]; cb = e*be/eq[St, m]
            for a in range(4):
                M[ip, a, a] += (cf + cb)*g5[a]
                for c in range(4):
                    M[ip, a, c] += (-cf + cb)*gam[m, a, c]*g5[a]
    # ring X^k
    cur = np.zeros((NS, 2, 2), np.complex128)
    cur[0, 0, 0] = 1.0; cur[0, 1, 1] = 1.0
    total = 0j
    v = np.zeros((NS, 4, 2), np.complex128)
    y = np.zeros((NS, 4, 2), np.complex128); z = np.zeros((NS, 4, 2), np.complex128)
    acc = np.zeros((NS, 4, 2), np.complex128)
    zp = np.zeros((4, 2), np.complex128); t = np.zeros((4, 2), np.complex128)
    o = np.zeros((4, 2), np.complex128)
    for kk in range(1, nw+1):
        lo = kk - 1
        v[:] = 0
        for S in range(NS):
            if pop[S] >= lo:
                _mv(Vp[S], cur[S], v[S], 1.0)
        acc[:] = 0
        for j in range(npo):
            y[:] = 0; z[:] = 0
            for ii in range(NS):
                S = order[ii]
                if pop[S] < lo:
                    continue
                zp[:] = 0; t[:] = 0
                for ip in range(off[S], off[S+1]):
                    Spr = sp[ip]
                    if pop[Spr] < lo:
                        continue
                    _mv(M[ip], y[Spr], zp, 1.0)
                    _mv(M[ip], z[Spr], t, 1.0)
                _mv(H0[S], zp, t, 1.0)
                for a in range(4):
                    for c in range(2):
                        y[S, a, c] = (v[S, a, c] - t[a, c])/(om2[S] + sig[j])
                        acc[S, a, c] += w[j]*y[S, a, c]
                z[S] = zp
                _mv(H0[S], y[S], z[S], 1.0)
        new = np.zeros((NS, 2, 2), np.complex128)
        for S in range(NS):
            if pop[S] <= lo:
                continue
            o[:] = 0
            _mv(H0[S], acc[S], o, 1.0)
            for ip in range(off[S], off[S+1]):
                if pop[sp[ip]] >= lo:
                    _mv(M[ip], acc[sp[ip]], o, 1.0)
            _mv(E0[S], v[S], o, -1.0)
            for a in range(2):
                for c in range(2):
                    new[S, a, c] = Ki[S, a, 0]*o[0, c] + Ki[S, a, 1]*o[1, c]
        cur = new
        total += (-1.0)**(kk+1)/kk*(cur[FULL, 0, 0] + cur[FULL, 1, 1])
    return total

@nb.njit(parallel=True, cache=_CACHE)
def _loop_sum(P, K, E, pop, order, off, sp, tt, gam, g5, w, sig):
    n = P.shape[0]
    out = np.zeros(n, np.complex128)
    for i in nb.prange(n):
        out[i] = _loop_point(P[i], K, E, pop, order, off, sp, tt, gam, g5, w, sig)
    return out

def subset_data(ks, eps):
    """ks (nw,4) real momenta, eps (nw,4) complex polarisations -> K (2^nw,4), E (2^nw,4) = prod_{j in T} eps_j"""
    nw = len(ks); K = np.zeros((1 << nw, 4)); E = np.ones((1 << nw, 4), complex)
    for S in range(1 << nw):
        for j in range(nw):
            if S >> j & 1:
                K[S] += ks[j]; E[S] *= eps[j]
    E[0] = 0
    # total momentum must vanish mod 2pi; use exactly p for the full subset so the trace closes in the SAME
    # eigenbasis as the probe (the eps=+1 eigenspace is degenerate, eigh's basis is not continuous)
    assert np.allclose(np.exp(1j*K[-1]), 1), K[-1]
    K[-1] = 0
    return K, E

def chat_points(P, ks, eps, poles):
    """per-fermion-momentum loop values (complex array, len(P)); Chat = sum over a finite-L grid."""
    K, E = subset_data(np.asarray(ks, float), np.asarray(eps, complex))
    w = np.array([a for a, b in poles]); sig = np.array([b for a, b in poles])
    pop, order, off, sp, tt = TABS[len(ks)]
    return _loop_sum(np.ascontiguousarray(P, float), K, E, pop, order, off, sp, tt, GAM, G5.astype(float), w, sig)

def fermion_grid(dims, apbc=(0, 0, 0, 1), offset=None):
    ax = [2*np.pi*np.arange(L)/L + (np.pi/L if apbc[m] else 0) for m, L in enumerate(dims)]
    P = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 4)
    if offset is not None:
        P = P + offset
    return P

def poles_for(dims=None, npole=8, apbc=(0, 0, 0, 1)):
    """same poles as f5.Pert(dims) (if dims given), else the infinite-volume interval [0.7, 1.3*49]"""
    if dims is None:
        if M0 == -1.0:
            return inv_sqrt_poles(0.7*1.0, 1.3*49.0, npole)
        P = fermion_grid((24,)*4, (0, 0, 0, 0), offset=np.pi/48)
        b = B0 - np.cos(P).sum(1); om2 = b**2 + (np.sin(P)**2).sum(1)
        return inv_sqrt_poles(0.5*om2.min(), 1.3*max(om2.max(), 49.0), npole)
    P = fermion_grid(dims, apbc)
    b = B0 - np.cos(P).sum(1); om2 = b**2 + (np.sin(P)**2).sum(1)
    return inv_sqrt_poles(0.7*om2.min(), 1.3*max(om2.max(), 49.0), npole)
