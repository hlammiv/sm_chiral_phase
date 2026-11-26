"""Production driver for route C (fast CSR stencil, f5_fast.PertFast; otherwise identical to f5_run.py): F5[A] (g->0 limit, theta = 4320 F5 g^5) for Gaussian Landau-gauge fields
generated exactly as in topic4/code/phase_run.py (same seed -> same configurations, same order).
usage: OMP_NUM_THREADS=1 python3 -I f5_fast_run.py L0 L1 L2 L3 nconf seed nproc [npole=8] [nb=8]
The 2V-probe trace is split over nproc worker processes (embarrassingly parallel)."""
import sys, os, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f5_fast import PertFast as Pert

dims = tuple(int(a) for a in sys.argv[1:5]); nconf, seed, nproc = (int(a) for a in sys.argv[5:8])
npole = int(sys.argv[8]) if len(sys.argv) > 8 else 8; nb = int(sys.argv[9]) if len(sys.argv) > 9 else 8
V = int(np.prod(dims))
p = np.meshgrid(*[2*np.pi*np.fft.fftfreq(d) for d in dims], indexing='ij')
fvec = np.array([np.exp(1j*pm)-1 for pm in p]); p2 = sum(4*np.sin(pm/2)**2 for pm in p); p2[(0,)*4] = 1
def field(rng):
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
    return _P.logdet_coeffs(A, nb=nb, probes=probes)

if __name__ == '__main__':
    rng = np.random.default_rng(seed); t0 = time.time()
    chunks = np.array_split(np.random.default_rng(0).permutation(2*V), 4*nproc)
    with Pool(nproc) as pool:
        for c in range(nconf):
            A = field(rng); t1 = time.time()
            cf = sum(pool.map(work, [(A, ch) for ch in chunks]))
            print(f"conf {c}: F5={cf[4].imag:+.10e} 4320*F5={4320*cf[4].imag:+.8e} | Im c1..c4 = " + " ".join(f"{x:+.3e}" for x in cf[:4].imag)
                  + f" | Re c2 c4 = {cf[1].real:+.4e} {cf[3].real:+.4e}  [{time.time()-t1:.0f}s, total {time.time()-t0:.0f}s]", flush=True)
