"""Independent implementation of Misumi's continuum 4D phase benchmark (arXiv:2611.27307 eqs. kk, eta_finite, fourD_benchmark)
for the Abelian background a_x = u cos(2 pi k z), a_w = v sin(2 pi k z), A_y = h on the unit T^4, antiperiodic everywhere.
Theta_4D = sum_q n_q sum_lambda [ arctan(tan(qh/2) tanh(lambda/2)) - (qh/2) sgn(lambda) ],  lambda = eigenvalues of
H3 = s_x (p_x + q a_x) + s_z p_z + s_w (p_w + q a_w)   (s = Pauli 1,2,3; p = 2 pi (n + 1/2)).
Blocks labelled by (n_x, n_w); z modes |n_z| <= Kz coupled by the background.  Charges (2,-3,-1,4), multiplicities (6,4,4,1).
Prints Theta(t) for (u,v,h) = t (u0,v0,h0) and the order-5 coefficient from a fit Theta = c5 t^5 + c7 t^7 + c9 t^9.
usage: python3 -I misumi_cont.py [u0 v0 h0 k] [N=5] [Kz=8]"""
import sys, numpy as np
u0, v0, h0, kk = (float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0.2, 0.3, 0.17, 1)
N = int(sys.argv[5]) if len(sys.argv) > 5 else 5; Kz = int(sys.argv[6]) if len(sys.argv) > 6 else 8
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.array([[1, 0], [0, -1]], complex)
CH = [(2, 6), (-3, 4), (-1, 4), (4, 1)]
nz = np.arange(-Kz, Kz+1); M = len(nz)
def p(n): return 2*np.pi*(n + 0.5)

def theta(u, v, h):
    tot = 0.0
    for q, nq in CH:
        # cos(2 pi k z) = (e^{i kappa z} + e^{-i kappa z})/2 couples n_z -> n_z +- k ; sin = (e^+ - e^-)/(2i)
        C = np.zeros((M, M), complex); S = np.zeros((M, M), complex)
        for i in range(M):
            for j in range(M):
                if nz[i] - nz[j] == kk:
                    C[i, j] += 0.5; S[i, j] += 0.5/1j
                if nz[i] - nz[j] == -kk:
                    C[i, j] += 0.5; S[i, j] -= 0.5/1j
        Pz = np.diag(p(nz))
        part = 0.0
        for nx in range(-N, N):
            for nw in range(-N, N):
                H = (np.kron(p(nx)*np.eye(M) + q*u*C, s1) + np.kron(Pz, s2) + np.kron(p(nw)*np.eye(M) + q*v*S, s3))
                lam = np.linalg.eigvalsh(H)
                part += np.sum(np.arctan(np.tan(q*h/2)*np.tanh(lam/2)) - (q*h/2)*np.sign(lam))
        tot += nq*part
    return tot

print(f"(u0,v0,h0,k)=({u0},{v0},{h0},{kk})  N={N} (n_x,n_w in [-N,N-1])  Kz={Kz}")
ts = [0.15, 0.25, 0.35, 0.5]
th = []
for t in ts:
    th.append(theta(t*u0, t*v0, t*h0)); print(f"  t={t:.2f}: Theta = {th[-1]:+.12e}", flush=True)
X = np.array([[t**5, t**7, t**9] for t in ts]); c = np.linalg.lstsq(X, np.array(th), rcond=None)[0]
print(f"  fit: c5 = {c[0]:+.8e}  c7 = {c[1]:+.4e}  c9 = {c[2]:+.3e}   (unit-charge-normalised c5/240 = {c[0]/240:+.8e})")
if len(sys.argv) <= 4:
    print(f"  check vs paper: (u,v,h)=(0.4,0.6,0.34) Theta = {theta(0.4, 0.6, 0.34):+.12e}  (paper 1.483354397942e-03)")
