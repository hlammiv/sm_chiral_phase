"""Exact Wiener-chaos split of M = <(4320 F5)^2> via the Malliavin number operator, on production configurations.
F = 4320 F5 is a degree-5 polynomial in the iid Gaussian noise xi of field() (field is linear in xi), with chaos parts
c5, c3 (c1 = 0, zero mode removed).  Then
    M = E[F^2]            = S5 + S3
    D = E[(d_zeta F)^2]   = E[|grad_xi F|^2] = 5 S5 + 3 S3      (zeta fresh iid N(0,1), same shape as xi)
so  S5 = (D - 3M)/2,  S3 = (5M - D)/2.
d_zeta F = d/dh F[A + h B] at h=0 with B = field(zeta), by the symmetric difference (F(A+hB) - F(A-hB))/(2h);
error O(h^2) relative (h = 1e-3 default).  F(A) = even part, reproduces production to O(h^2).
usage: OMP_NUM_THREADS=1 python3 -I chaos_split.py L0 L1 L2 L3 nconf seed nproc [npole=6] [h=1e-3]
Configurations are the production ones (same seed => same A, same order as f5_fast_run.py); zeta from seed+777777.
Output per config: conf c: F= dF= (columns for M and D)."""
import sys, os, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f5_fast import PertFast as Pert

dims = tuple(int(a) for a in sys.argv[1:5]); nconf, seed, nproc = (int(a) for a in sys.argv[5:8])
npole = int(sys.argv[8]) if len(sys.argv) > 8 else 6; h = float(sys.argv[9]) if len(sys.argv) > 9 else 1e-3
V = int(np.prod(dims))
p = np.meshgrid(*[2*np.pi*np.fft.fftfreq(d) for d in dims], indexing='ij')
fvec = np.array([np.exp(1j*pm)-1 for pm in p]); p2 = sum(4*np.sin(pm/2)**2 for pm in p); p2[(0,)*4] = 1
def field(rng):          # identical to f5_fast_run.field
    Ak = np.array([np.fft.fftn(rng.normal(size=dims)) for m in range(4)])/np.sqrt(p2)
    Ak[(slice(None),)+(0,)*4] = 0
    Ak = Ak - fvec*(np.conj(fvec)*Ak).sum(0)/p2
    return np.array([np.fft.ifftn(Ak[m]).real for m in range(4)])

_P = None
def work(args):
    global _P
    A, probes = args
    if _P is None:
        _P = Pert(dims, npole=npole)
    return _P.logdet_coeffs(A, nb=8, probes=probes)

if __name__ == '__main__':
    rng = np.random.default_rng(seed); rz = np.random.default_rng(seed + 777777); t0 = time.time()
    chunks = np.array_split(np.random.default_rng(0).permutation(2*V), 4*nproc)
    print(f"# chaos_split dims={dims} seed={seed} npole={npole} h={h}", flush=True)
    F2, D2 = [], []
    with Pool(nproc) as pool:
        for c in range(nconf):
            A = field(rng); B = field(rz); t1 = time.time()
            fp = 4320*sum(pool.map(work, [(A + h*B, ch) for ch in chunks]))[4].imag
            fm = 4320*sum(pool.map(work, [(A - h*B, ch) for ch in chunks]))[4].imag
            F = 0.5*(fp + fm); dF = (fp - fm)/(2*h); F2.append(F*F); D2.append(dF*dF)
            M, D = np.mean(F2), np.mean(D2)
            print(f"conf {c}: F={F:+.8e} dF={dF:+.8e} | running M={M:.4g} D={D:.4g} S5={(D-3*M)/2:.4g} S3={(5*M-D)/2:.4g}"
                  f"  [{time.time()-t1:.0f}s, total {time.time()-t0:.0f}s]", flush=True)
