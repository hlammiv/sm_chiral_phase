"""helpers: F5 vertex from the holomorphic c5 vertex, transverse polarisations, 1/khat^2 sampler"""
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import gam5

ZLAT = 0.154933390231060   # int d^4k/(2pi)^4 1/khat^2 (lattice tadpole constant)

def khat2(k):
    return (4*np.sin(np.asarray(k)/2)**2).sum(-1)

def proj(k):
    f = np.exp(1j*np.asarray(k)) - 1
    return np.eye(4) - np.outer(f, f.conj())/np.vdot(f, f).real

def pol(k, rng):
    """eps = P_T(k) z, z real N(0,1): E[eps eps^dag] = P_T(k) (Landau-gauge transverse projector of field())"""
    return proj(k) @ rng.normal(size=4)

def chat(P, ks, eps, poles):
    return gam5.chat_points(P, ks, eps, poles).sum()

def gamF(P, ks, eps, poles, P2=None):
    """5! x symmetric multilinear tensor of F5 = Im c5 on the plane waves eps_j e^{i k_j x}:
       (Chat(k; eps) - conj Chat(-k; conj eps)) / (2i).  P2: fermion points for the second term (default P)."""
    ks = np.asarray(ks, float); eps = np.asarray(eps, complex)
    a = chat(P, ks, eps, poles)
    b = chat(P if P2 is None else P2, -ks, eps.conj(), poles)
    return (a - np.conj(b))/(2j)

def sample_khat(rng):
    """k in [-pi,pi)^4 with density 1/(ZLAT khat^2) w.r.t. d^4k/(2pi)^4 (rejection from ~1/|k|^2 on the ball)"""
    while True:
        r = 2*np.pi*np.sqrt(rng.random())
        d = rng.normal(size=4); k = r*d/np.linalg.norm(d)
        if np.abs(k).max() >= np.pi:
            continue
        if rng.random() < 4*(k @ k)/(np.pi**2*khat2(k)):
            return k

def wrap(k):
    return (np.asarray(k) + np.pi) % (2*np.pi) - np.pi
