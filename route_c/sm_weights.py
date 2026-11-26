"""Leading-order group weights for the full SM generation: five-boson exchange (S5-type) and tadpole (S3-type) sums.
S^{A1..A5} = sum_fields STr(T^{A1}..T^{A5}) with coupling-dressed generators; Sigma5 = sum_A (S^A)^2,
Sigma3 = sum_{BCD} (sum_A S^{AABCD})^2.  Normalised so that hypercharge alone gives g'^10 (4320/6^5)^2 for both.
<theta^2>/V = (c5 Sigma5 + c3 Sigma3)/4320^2 * 6^10 ... i.e. <theta^2>/V = (c5 Sigma5 + c3 Sigma3)/4320^2 (g = g_prime/6 convention of the paper).
usage: python3 -I sm_weights.py"""
import numpy as np, itertools
from math import factorial
s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
gm = np.zeros((8, 3, 3), complex)
gm[0][0, 1] = gm[0][1, 0] = 1; gm[1][0, 1] = -1j; gm[1][1, 0] = 1j; gm[2][0, 0] = 1; gm[2][1, 1] = -1
gm[3][0, 2] = gm[3][2, 0] = 1; gm[4][0, 2] = -1j; gm[4][2, 0] = 1j; gm[5][1, 2] = gm[5][2, 1] = 1; gm[6][1, 2] = -1j; gm[6][2, 1] = 1j
gm[7] = np.diag([1, 1, -2])/np.sqrt(3)
def gens(q, su2, su3, gp, g2, gs):
    d2 = 2 if su2 else 1; d3 = 3 if su3 else 1; I2 = np.eye(d2); I3 = np.eye(d3); out = [gp*q/6*np.kron(I2, I3)]
    for a in range(3): out.append(g2*np.kron(s[a]/2, I3) if su2 else np.zeros((d2*d3,)*2))
    for a in range(8):
        t = gm[a]/2 if su3 == 1 else (-gm[a].conj()/2 if su3 == -1 else None)
        out.append(gs*np.kron(I2, t) if su3 else np.zeros((d2*d3,)*2))
    return out
FIELDS = [(1, 1, 1), (-4, 0, -1), (2, 0, -1), (-3, 1, 0), (6, 0, 0)]
def sums(gp, g2, gs, which=range(12)):
    G = [gens(q, a, b, gp, g2, gs) for q, a, b in FIELDS]
    def S(idx):
        tot = 0; perms = set(itertools.permutations(idx))
        for T in G:
            acc = 0
            for p in perms:
                m = T[p[0]]
                for i in p[1:]: m = m @ T[i]
                acc += np.trace(m)
            tot += acc/len(perms)
        return tot
    cache = {}
    def Sc(idx):
        k = tuple(sorted(idx))
        if k not in cache: cache[k] = S(k)
        return cache[k]
    mult = lambda ms: factorial(len(ms))/np.prod([factorial(ms.count(i)) for i in set(ms)])
    s5 = sum(mult(ms)*abs(Sc(ms))**2 for ms in itertools.combinations_with_replacement(which, 5))
    s3 = sum(mult(ms)*abs(sum(Sc(ms + (a, a)) for a in which))**2 for ms in itertools.combinations_with_replacement(which, 3))
    return s5, s3
if __name__ == '__main__':
    c5, c3 = 2.373e-3, 0.813e-3; N = (4320/6**5)**2
    gp = np.sqrt(4*np.pi/100); g2 = np.sqrt(4*np.pi/30)
    a, b = sums(1, 0, 0); print(f"check hypercharge only, g'=1: Sigma5 = {a:.6f}, Sigma3 = {b:.6f}, (5/9)^2 = {N:.6f}")
    for lab, gs in (('alpha_s=0.1', np.sqrt(4*np.pi*0.1)), ('alpha_s=0.3', np.sqrt(4*np.pi*0.3)), ('g_s^2=1 (beta=6)', 1.0)):
        s5, s3 = sums(gp, g2, gs); h5, h3 = sums(gp, 0, 0)
        v = (c5*s5 + c3*s3)/N/6**10; vh = (c5*h5 + c3*h3)/N/6**10
        print(f"{lab}: Sigma5 = {s5:.4e} Sigma3 = {s3:.4e} (ratio S3/S5 weights {s3/s5:.2f});  <theta^2>/V = {v:.2e} (hypercharge alone {vh:.2e});"
              f"  L(theta_rms=1) = {v**-0.25:.0f}, three generations {(9*v)**-0.25:.0f}")
