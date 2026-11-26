"""Gauge-invariance machinery for the momentum-space vertex (dev; does not modify gam5/gam5m).

Same subset-ring algorithm and conventions as gam5.py (Wilson mass from env KC_M0 via gam5m), with the
"apply (eps(H) - eps0)" step factored out so that it can be composed:

  WB   : c^WB   = sum_k (-1)^{k+1}/k Tr X^k,          X = Ki P+ (eps - eps0) V        (as gam5._loop_point)
  PT   : theta_PT - theta_WB = int_0^1 dt Im Tr[(1+X_t)^-1 Y_t],  Y_t = 1/2 Ki P+ (d_t eps_t)(eps_t - eps0) V
         (from d theta/dt = Im Tr[d_t Phat G], G_PT = Phat V (P+ Phat V)^-1 P+, G_WB = V (P+ Phat V)^-1 P+).
         On the full subset of n legs the t-integral gives weight |T_d|/n, |T_d| = legs on the d_t eps factor:
         D = Tr[(1+X)^-1 Y_w] with Y_w = 1/2 Ki P+ W(eps - eps0)V, W(u) = pop*E(u) - E(pop*u);  c^PT = c^WB + D/n.
  ANOM : a(x) = -1/2 tr eps(x,x) (= -1/2 tr g5 D(x,x), D = 1 + g5 eps); its n-leg Fourier vertex at momentum
         Q = sum k_j:  (1/V) sum_p tr[eps_n(p+Q <- p)]  (returned without the -1/2 and 1/V).
Ki = (2 P+ V)^-1, so X = Ki (eps-eps0) V restricted to rows g5=+1 (indices 0,1), exactly as in gam5.
"""
import numpy as np, numba as nb, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gam5m as G
from gam5m import GAM, G5, TABS, _h0, _mv

@nb.njit(cache=False)
def _setup(p, K, E, pop, off, sp, tt, gam, g5, w, sig):
    NS = pop.shape[0]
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
        for j in range(w.shape[0]):
            r += w[j]/(o2 + sig[j])
        E0[S] = H*r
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
    return H0, om2, Vp, Ki, E0, M

@nb.njit(cache=False)
def _apply(vin, minpop, H0, om2, E0, M, pop, order, off, sp, w, sig):
    """(eps(H) - eps0) vin in the subset ring; vin (NS,4,nc) supported on pop >= minpop."""
    NS = pop.shape[0]; nc = vin.shape[2]
    acc = np.zeros((NS, 4, nc), np.complex128)
    y = np.zeros((NS, 4, nc), np.complex128); z = np.zeros((NS, 4, nc), np.complex128)
    zp = np.zeros((4, nc), np.complex128); t = np.zeros((4, nc), np.complex128)
    for j in range(w.shape[0]):
        y[:] = 0; z[:] = 0
        for ii in range(NS):
            S = order[ii]
            if pop[S] < minpop:
                continue
            zp[:] = 0; t[:] = 0
            for ip in range(off[S], off[S+1]):
                Spr = sp[ip]
                if pop[Spr] < minpop:
                    continue
                _mv(M[ip], y[Spr], zp, 1.0)
                _mv(M[ip], z[Spr], t, 1.0)
            _mv(H0[S], zp, t, 1.0)
            for a in range(4):
                for c in range(nc):
                    y[S, a, c] = (vin[S, a, c] - t[a, c])/(om2[S] + sig[j])
                    acc[S, a, c] += w[j]*y[S, a, c]
            z[S] = zp
            _mv(H0[S], y[S], z[S], 1.0)
    out = np.zeros((NS, 4, nc), np.complex128)
    o = np.zeros((4, nc), np.complex128)
    for S in range(NS):
        if pop[S] <= minpop:
            continue
        o[:] = 0
        _mv(H0[S], acc[S], o, 1.0)
        for ip in range(off[S], off[S+1]):
            if pop[sp[ip]] >= minpop:
                _mv(M[ip], acc[sp[ip]], o, 1.0)
        _mv(E0[S], vin[S], o, -1.0)
        out[S] = o
    return out

@nb.njit(cache=False)
def _lift(cur, Vp, minpop, pop):
    NS = pop.shape[0]; v = np.zeros((NS, 4, 2), np.complex128)
    for S in range(NS):
        if pop[S] >= minpop:
            _mv(Vp[S], cur[S], v[S], 1.0)
    return v

@nb.njit(cache=False)
def _proj(o, Ki, minpop, pop):
    NS = pop.shape[0]; new = np.zeros((NS, 2, 2), np.complex128)
    for S in range(NS):
        if pop[S] <= minpop:
            continue
        for a in range(2):
            for c in range(2):
                new[S, a, c] = Ki[S, a, 0]*o[S, 0, c] + Ki[S, a, 1]*o[S, 1, c]
    return new

@nb.njit(cache=False)
def _wbpt_point(p, K, E, pop, order, off, sp, tt, gam, g5, w, sig):
    """returns (c^WB loop value, D loop value) at fermion momentum p (full subset, closed loop)."""
    NS = pop.shape[0]; nw = pop[NS-1]; FULL = NS - 1
    H0, om2, Vp, Ki, E0, M = _setup(p, K, E, pop, off, sp, tt, gam, g5, w, sig)
    # WB: sum_k (-1)^{k+1}/k Tr X^k
    cur = np.zeros((NS, 2, 2), np.complex128); cur[0, 0, 0] = 1.0; cur[0, 1, 1] = 1.0
    wb = 0j; first = np.zeros((NS, 4, 2), np.complex128)
    for kk in range(1, nw+1):
        v = _lift(cur, Vp, kk-1, pop)
        o = _apply(v, kk-1, H0, om2, E0, M, pop, order, off, sp, w, sig)
        if kk == 1:
            first[:] = o                     # (eps - eps0) V  (reused by PT)
        cur = _proj(o, Ki, kk-1, pop)
        wb += (-1.0)**(kk+1)/kk*(cur[FULL, 0, 0] + cur[FULL, 1, 1])
    # PT correction: D = Tr[(1+X)^-1 Y_w]
    pw = first.copy()
    for S in range(NS):
        for a in range(4):
            for c in range(2):
                pw[S, a, c] *= pop[S]
    e1 = _apply(first, 1, H0, om2, E0, M, pop, order, off, sp, w, sig)
    e2 = _apply(pw, 1, H0, om2, E0, M, pop, order, off, sp, w, sig)
    yw = np.zeros((NS, 4, 2), np.complex128)
    for S in range(NS):
        for a in range(4):
            for c in range(2):
                yw[S, a, c] = pop[S]*e1[S, a, c] - e2[S, a, c]
    Z = _proj(yw, Ki, 1, pop)
    for S in range(NS):
        for a in range(2):
            for c in range(2):
                Z[S, a, c] *= 0.5
    d = Z[FULL, 0, 0] + Z[FULL, 1, 1]
    mp = 2
    while mp < nw:                           # Z supported on pop >= mp; X adds >= 1 leg
        v = _lift(Z, Vp, mp, pop)
        o = _apply(v, mp, H0, om2, E0, M, pop, order, off, sp, w, sig)
        Z = _proj(o, Ki, mp, pop)
        for S in range(NS):
            for a in range(2):
                for c in range(2):
                    Z[S, a, c] = -Z[S, a, c]
        d += Z[FULL, 0, 0] + Z[FULL, 1, 1]
        mp += 1
    return wb, d

@nb.njit(cache=False)
def _anom_point(p, K, E, pop, order, off, sp, tt, gam, g5, w, sig):
    """tr of the full-subset (all legs) coefficient of eps(H): map p -> p + K_FULL."""
    NS = pop.shape[0]; FULL = NS - 1
    H0, om2, Vp, Ki, E0, M = _setup(p, K, E, pop, off, sp, tt, gam, g5, w, sig)
    vin = np.zeros((NS, 4, 4), np.complex128)
    for a in range(4):
        vin[0, a, a] = 1.0
    o = _apply(vin, 0, H0, om2, E0, M, pop, order, off, sp, w, sig)
    return o[FULL, 0, 0] + o[FULL, 1, 1] + o[FULL, 2, 2] + o[FULL, 3, 3]

@nb.njit(parallel=True, cache=False)
def _wbpt_sum(P, K, E, pop, order, off, sp, tt, gam, g5, w, sig):
    n = P.shape[0]; a = np.zeros(n, np.complex128); b = np.zeros(n, np.complex128)
    for i in nb.prange(n):
        a[i], b[i] = _wbpt_point(P[i], K, E, pop, order, off, sp, tt, gam, g5, w, sig)
    return a.sum(), b.sum()

@nb.njit(parallel=True, cache=False)
def _anom_sum(P, K, E, pop, order, off, sp, tt, gam, g5, w, sig):
    n = P.shape[0]; a = np.zeros(n, np.complex128)
    for i in nb.prange(n):
        a[i] = _anom_point(P[i], K, E, pop, order, off, sp, tt, gam, g5, w, sig)
    return a.sum()

def subset_data(ks, eps, closed=True):
    nw = len(ks); K = np.zeros((1 << nw, 4)); E = np.ones((1 << nw, 4), complex)
    for S in range(1 << nw):
        for j in range(nw):
            if S >> j & 1:
                K[S] += ks[j]; E[S] *= eps[j]
    E[0] = 0
    if closed:
        assert np.allclose(np.exp(1j*K[-1]), 1), K[-1]
        K[-1] = 0
    return K, E

def _args(ks, eps, poles, closed):
    K, E = subset_data(np.asarray(ks, float), np.asarray(eps, complex), closed)
    w = np.array([a for a, b in poles]); sig = np.array([b for a, b in poles])
    pop, order, off, sp, tt = TABS[len(ks)]
    return K, E, pop, order, off, sp, tt, GAM, G5.astype(float), w, sig

def chat_wbpt(P, ks, eps, poles):
    """(Chat_WB, Chat_PT) summed over the fermion points P; Chat_PT = Chat_WB + D/n."""
    a, d = _wbpt_sum(np.ascontiguousarray(P, float), *_args(ks, eps, poles, True))
    return a, a + d/len(ks)

def anom(P, ks, eps, poles):
    """sum_p tr eps_n(p+Q <- p) for n legs (Q = sum ks); the anomaly vertex is -1/2 of this / V."""
    return _anom_sum(np.ascontiguousarray(P, float), *_args(ks, eps, poles, False))
