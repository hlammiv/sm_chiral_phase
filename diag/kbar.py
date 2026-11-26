"""Momentum-space, fixed-order implementation of Luscher's gauge-invariant current kbar (hep-lat/9808021 sec. 6)
for the abelian measure, and the resulting gauge-invariant order-5 phase vertex.  DEV code.

Conventions (all momentum-space, holomorphic multilinear coefficients of t1..tn, as gam5g.anom):
  u_r(k) = e^{i k_r} - 1   (forward difference acting on a leg  -> "y-variable" multiplier)
  g_r(Q) = 1 - e^{-i Q_r}  (backward divergence d*_r acting on the x-variable at total momentum Q)
  F[r,s](k,e) = u_r e_s - u_s e_r          (field tensor of a leg)
  Forms are full antisymmetric numpy arrays; form indices come FIRST; contraction iota_w X = sum_i w_i X[i, ...].
Koszul homotopy (= Poincare lemma in momentum space).  For a closed p-form X(z) (iota_w X = 0, p >= 1)
  X = iota_w hX,   (hX)[j, I] = D_j X_I  for j > max(I)   (I increasing), antisymmetrically completed,
  D_j f(z) = [f(pi_{j+1} z) - f(pi_j z)] / w(z_j),   pi_m z = z with components m..3 set to 0.
For p = 0: f(z) - f(0) = iota_w hf.  At z_j = 0 (mod 2pi) D_j is the derivative (limit), computed by a
Richardson central difference.  'y' homotopies (w = u) act on the momentum of one leg with all other legs
(momenta AND polarisations) fixed: Luscher's Poincare lemma in y with reference point x.  'x' homotopies (w = g)
act on the total momentum, realised by shifting the momentum of the leg whose F has been stripped off:
Luscher's Poincare lemma in x with reference point y.

Construction (n-leg anomaly vertex N, symmetric multilinear, gauge invariant in every leg, N(Q=0) = 0):
 Lemma 6.1 (special leg s, spectators = other legs; Euler weight 1/n):
   J_nu(k) = N(k, e_nu; spectators),  theta = h_y(J)  (J = iota_u theta)    => N = sum_s 1/(2n) theta^(s)(k_s).F(s)
   Phi(legs) = (1/n) theta(-K; legs)  [= 1/2 sum_z theta(z,x)],  eta(Q) = theta(Q-K_s) - theta(-K_s),
   tau = h_x(eta)  (0-form in Q).  iota_g Phi = 0.
 Lemma 6.2 on Phi (m = n-1 legs; for each leg s' with weight 1/m):
   Psi[r] = Phi(e_s' = e_r) ; Xi = h_y Psi ; Ups = iota_g(x-index mu) Xi ; Lam = h_y Ups ; X = iota_g Lam ;
   W = h_y X = w eps ; w0 = w(K = 0) ; Vv = h_x(w - w0) ; Lamhat = Lam - Vv (x) iota_u eps ;
   D = Lamhat - w0 e^{i z_nu} eps  (m = 1 only) ; Theta3 = h_x D ; Xihat = Xi - iota_u Theta3 ;
   Z = Xihat + w0 e^{i(z_mu+z_nu)} eps (m = 1 only) ; Y = h_x Z ;
   T[l,m,n] = sum_s' 1/m 1/2 Y^(s')[l,m,n,.,.].F(s') ;  gamma-term = -sum_s' 1/m 1/2 w0 e^{i(k_m+k_n)} eps[m,n,.,.].F(s')
   => Phi = iota_g T + gamma-term     (Luscher eq. 6.16; gamma-term = gamma eps F(x+mu+nu); 0 at degree 3)
 Current:  kappa_l = sum_s [ 1/2 e^{i k_{s,l}} T(rest_s)[l].F(s) + 1/(2n) tau^(s)[l].F(s) ]      (h + t F(x+l))
   => sum_l g_l(Q) kappa_l = N - sum_s 1/2 gamma-term(rest_s).F(s).
"""
import numpy as np, itertools, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TWOPI = 2*np.pi
EYE = np.eye(4)
def _perm_sign(p):
    s = 1; p = list(p)
    for i in range(len(p)):
        for j in range(i+1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s
EPS = np.zeros((4,)*4)
for _p in itertools.permutations(range(4)):
    EPS[_p] = _perm_sign(_p)

def u(z): return np.exp(1j*np.asarray(z)) - 1
def g(z): return 1 - np.exp(-1j*np.asarray(z))
def fpure(k): return np.exp(1j*np.asarray(k)) - 1          # pure-gauge polarisation f(k) (= u)
def Ften(k, e):
    uk = u(k); e = np.asarray(e, complex)
    return np.outer(uk, e) - np.outer(e, uk)
WFUN = {'y': u, 'x': g}

# (j, I) index lists for the homotopy p -> p+1
_HIDX = {}
def _hidx(p):
    if p not in _HIDX:
        out = []
        for C in itertools.combinations(range(4), p+1):
            j = C[-1]; I = C[:-1]
            ref = (j,) + I
            perms = []
            for q in itertools.permutations(range(p+1)):
                tgt = tuple(ref[a] for a in q)
                perms.append((tgt, _perm_sign(q)))
            out.append((j, I, perms))
        _HIDX[p] = out
    return _HIDX[p]

def _pi(z, m):
    z = np.array(z, float); z[m:] = 0.0; return z

def _key(z):
    r = np.mod(np.asarray(z, float), TWOPI)
    r = np.where(np.abs(r - TWOPI) < 1e-9, 0.0, r)
    return tuple(np.round(r, 11))

def _iszero(a):
    return abs(np.exp(1j*a) - 1) < 1e-9


class Kbar:
    """kappa (current vertex) and gamL for an anomaly-vertex callable N(ks, es) (symmetric multilinear).

    Lazy entries: every homotopy-level function is called as f(z, need) and only has to return correct form
    entries whose form indices are all < need (the outer D_j only reads entries [I] with max(I) < j).  This
    is what removes the 'structural' 0/0's of nested same-variable homotopies (an outer pi-point with trailing
    zeros never has its 0/0 entries read).  Remaining 0/0's are accidental zero components (lattice momenta);
    they use the derivative limit (Richardson central difference, step h)."""
    def __init__(self, N, h=2e-3):
        self.Nraw = N; self.h = h
        self.cache = {}; self.fcache = {}
        self.ncall = 0; self.ncall_off = 0; self.nderiv = 0; self.maxdepth = 0; self._depth = 0

    # ---------------- base vertex (memoised) ----------------
    def N(self, ks, es):
        ks = np.asarray(ks, float); es = np.asarray(es, complex)
        legs = sorted(zip((_key(k) for k in ks), (e.tobytes() for e in es), range(len(ks))))   # N is symmetric
        kk = tuple(a for a, b, c in legs); order = [c for a, b, c in legs]
        key = (kk, tuple(b for a, b, c in legs))
        v = self.cache.get(key)
        if v is None:
            v = self.Nraw(ks[order], es[order]); self.cache[key] = v; self.ncall += 1
            if self.grid is not None and not all(abs(np.exp(1j*self.grid*np.array(k)) - 1).max() < 1e-9 for k in kk):
                self.ncall_off += 1
        return v
    grid = None          # set to L to count off-grid base evaluations

    def _memo(self, tag, z, need, fn):
        key = (tag, _key(z))
        v = self.fcache.get(key)
        if v is not None and v[0] >= need:
            return v[1]
        val = fn(np.asarray(z, float), need); self.fcache[key] = (need, val)
        return val

    # ---------------- Koszul homotopy ----------------
    def D(self, f, z, j, kind):
        """D_j f(z); f is called with need = j (only entries with form indices < j are read)."""
        a = z[j]
        if not _iszero(a):
            return (f(_pi(z, j+1), j) - f(_pi(z, j), j))/WFUN[kind](a)
        self.nderiv += 1; self._depth += 1; self.maxdepth = max(self.maxdepth, self._depth)
        zb = _pi(z, j); h = self.h; e = np.zeros(4); e[j] = 1.0
        d = (8*(f(zb + h*e, j) - f(zb - h*e, j)) - (f(zb + 2*h*e, j) - f(zb - 2*h*e, j)))/(12*h)
        self._depth -= 1
        return d/1j            # w'(0) = i for both u and g

    def koszul(self, f, z, p, kind, need=4):
        """(h f)(z): entries with all form indices < need are correct (others 0).  f(z, need) -> array."""
        z = np.asarray(z, float)
        H = None
        idx = _hidx(p) if p > 0 else [(j, (), [((j,), 1)]) for j in range(4)]
        Dj = {}
        for j, I, perms in idx:
            if j >= need:
                continue
            if j not in Dj:
                Dj[j] = self.D(f, z, j, kind)
            if H is None:
                H = np.zeros((4,)*(p+1) + Dj[j].shape[p:], complex)
            val = Dj[j][I] if p > 0 else Dj[j]
            for tgt, sg in perms:
                H[tgt] = sg*val
        if H is None:                 # nothing needed
            H = np.zeros((4,)*(p+1) + np.shape(f(z, 0))[p:], complex)
        return H

    # ---------------- Lemma 6.1 ----------------
    def _ctx(self, legs_k, legs_e):
        return (tuple(_key(k) for k in legs_k), np.asarray(legs_e, complex).tobytes())

    def J(self, sk, se, k, need=4):
        out = np.zeros(4, complex)
        for n in range(min(need, 4)):
            out[n] = self.N(np.vstack([k, sk]), np.vstack([EYE[n], se]))
        return out

    def theta(self, sk, se, k, need=4):
        """y-homotopy of J in the special-leg momentum k (spectators sk, se fixed): J = iota_u theta  [r, nu]."""
        tag = ('theta', self._ctx(sk, se))
        return self._memo(tag, k, need, lambda z, nd: self.koszul(lambda y, n2: self.J(sk, se, y, n2), z, 1, 'y', nd))

    def Phi(self, lk, le, n):
        """Phi_{mu nu}(legs) = (1/n) theta(-K; legs)  (Luscher phi = 1/2 sum_z theta(z,x)); [mu, nu]."""
        lk = np.asarray(lk, float)
        return self.theta(lk, le, -lk.sum(0))/n

    # ---------------- Lemma 6.2 ----------------
    def lemma62(self, lk, le, n):
        """returns (T[l,m,n], gamma-term[m,n], w0's) for Phi(legs lk, le); m = len(legs), n = anomaly degree."""
        lk = np.asarray(lk, float); le = np.asarray(le, complex); m = len(lk)
        T = np.zeros((4, 4, 4), complex); gt = np.zeros((4, 4), complex); diag = {}
        for sp in range(m):
            ok = np.delete(lk, sp, 0); Ko = ok.sum(0)
            ctx = (self._ctx(lk, le), sp)
            def Psi(z, need):                                                          # [r, mu, nu]
                out = np.zeros((4, 4, 4), complex)
                for r in range(min(need, 4)):
                    kk = lk.copy(); ee = le.copy(); kk[sp] = z; ee[sp] = EYE[r]
                    out[r] = self.Phi(kk, ee, n)
                return out
            Xi = lambda z, nd: self._memo(('Xi', ctx), z, nd, lambda y, n2: self.koszul(Psi, y, 1, 'y', n2))  # [s,r,mu,nu]
            Ups = lambda z, nd: np.einsum('m,srmn->srn', g(z + Ko), Xi(z, nd))        # [s, r, nu]
            Lam = lambda z, nd: self._memo(('Lam', ctx), z, nd, lambda y, n2: self.koszul(Ups, y, 2, 'y', n2))  # [t,s,r,nu]
            Xf = lambda z, nd: np.einsum('n,tsrn->tsr', g(z + Ko), Lam(z, nd))        # [t, s, r]
            wf = lambda z: self._memo(('w', ctx), z, 4, lambda y, n2: self.koszul(Xf, y, 3, 'y', 4)[0, 1, 2, 3])
            w0 = wf(-Ko)
            Vv = lambda K, nd: self._memo(('Vv', ctx), K, nd,
                                          lambda KK, n2: self.koszul(lambda K2, n3: np.asarray(wf(K2 - Ko) - w0), KK, 0, 'x', n2))
            iue = lambda z: np.einsum('a,atsr->tsr', u(z), EPS)
            E4 = lambda z: EPS.transpose(1, 2, 3, 0)*np.exp(1j*z)[None, None, None, :]   # [t,s,r,nu]
            def Dfun(K, nd):                                                           # [nu, t, s, r]
                z = K - Ko
                v = Lam(z, 4) - iue(z)[..., None]*Vv(K, nd)[None, None, None, :]
                if m == 1:
                    v = v - w0*E4(z)
                return np.moveaxis(v, 3, 0)
            Th3 = lambda K, nd: self._memo(('Th3', ctx), K, nd, lambda KK, n2: self.koszul(Dfun, KK, 1, 'x', n2))  # [mu,nu,t,s,r]
            def Zf(K, nd):                                                             # [mu, nu, s, r]
                z = K - Ko
                xh = Xi(z, 4) - np.einsum('t,mntsr->srmn', u(z), Th3(K, nd))           # Xihat [s, r, mu, nu]
                v = xh.transpose(2, 3, 0, 1)
                if m == 1:
                    ph = np.exp(1j*(z[:, None] + z[None, :]))
                    v = v + w0*ph[:, :, None, None]*EPS
                return v
            Y = self.koszul(Zf, lk.sum(0), 2, 'x', 4)                                  # [l, mu, nu, s, r]
            Fs = Ften(lk[sp], le[sp])
            T += np.einsum('lmnsr,sr->lmn', Y, Fs)/(2*m)
            if m == 1:
                ph = np.exp(1j*(lk[sp][:, None] + lk[sp][None, :]))
                gt += -w0*ph*np.einsum('mnsr,sr->mn', EPS, Fs)/(2*m)
            diag[sp] = w0
        return T, gt, diag

    # ---------------- current vertex ----------------
    def kappa(self, ks, es, parts=False):
        """kappa_l(k1..kn; e1..en): sum_l g_l(Q) kappa_l = N - (gamma-term), gauge invariant, symmetric."""
        ks = np.asarray(ks, float); es = np.asarray(es, complex); n = len(ks); Q = ks.sum(0)
        kh = np.zeros(4, complex); kt = np.zeros(4, complex); gres = 0j; w0s = []
        for s in range(n):
            sk = np.delete(ks, s, 0); se = np.delete(es, s, 0); Ks = sk.sum(0)
            Fs = Ften(ks[s], es[s])
            th0 = self.theta(sk, se, -Ks)
            eta = lambda Qp, nd: self.theta(sk, se, Qp - Ks) - th0
            tau = self.koszul(eta, Q, 0, 'x')                                          # [l, r, nu]
            kh += np.einsum('lrn,rn->l', tau, Fs)/(2*n)
            T, gt, dg = self.lemma62(sk, se, n)
            kt += 0.5*np.exp(1j*ks[s])*np.einsum('lmn,mn->l', T, Fs)
            gres += 0.5*np.einsum('mn,mn->', gt, Fs)
            w0s += list(dg.values())
        if parts:
            return kh + kt, dict(h=kh, tF=kt, gamma_res=gres, w0=w0s)
        return kh + kt


# ---------------- anomaly vertex from gam5g ----------------
def anom_vertex(L, npole=12):
    import gam5m, gam5g
    dims = (L,)*4; P = gam5m.fermion_grid(dims); poles = gam5m.poles_for(dims, npole)
    return (lambda ks, es: gam5g.anom(P, ks, es, poles)), P, poles


def Khol(kb, ks, es):
    """holomorphic coefficient of K = -(1/5) sum_x A.kbar :  +(1/10) sum_j e_j . kappa(legs != j)  (n = 5)."""
    ks = np.asarray(ks, float); es = np.asarray(es, complex); n = len(ks); out = 0j
    for j in range(n):
        out += es[j] @ kb.kappa(np.delete(ks, j, 0), np.delete(es, j, 0))
    return out/(2*n)

def gamma_K(kb, ks, es):
    """real-field vertex of the real functional K: (Khol(k,e) + conj Khol(-k,e*))/2."""
    ks = np.asarray(ks, float); es = np.asarray(es, complex)
    return (Khol(kb, ks, es) + np.conj(Khol(kb, -ks, np.conj(es))))/2

def gamma_PT(P, poles, ks, es):
    import gam5g
    a = gam5g.chat_wbpt(P, ks, es, poles)[1]; b = gam5g.chat_wbpt(P, -np.asarray(ks), np.conj(es), poles)[1]
    return (a - np.conj(b))/(2j)

def gamL(kb, P, poles, ks, es):
    """gauge-invariant order-5 phase vertex Gamma_PT + Gamma_K (real-field vertex)."""
    gp = gamma_PT(P, poles, ks, es); gk = gamma_K(kb, ks, es)
    return gp + gk, gp, gk
