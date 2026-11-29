"""Single-F production (phi=0 only) using the circle machinery; prints production-format 4320*F5= lines.
Based on: Production circle (Mehler) chaos split: PertWide kernel + Kramers half-probe set + 6 real angles.
Same fields as chaos_split.py / circle_split.py: A_c from default_rng(seed), B_c from default_rng(seed+777777),
generated sequentially in the parent, so pair c here is pair c of chaos_split (paired comparison).
f(phi_j) = F(cos phi_j A + sin phi_j B), phi_j = j pi/6, F = 4320 * 2 * Im c5(half probes).
Per pair: S5h = 32|a5|^2, S3h(a=0) = 8|a3|^2 - 40|a5|^2, S3h(a=2) = 2(|a1|^2+|a3|^2) - 30|a5|^2 (uses S1 = 0),
          M_circle = 2 sum |a_m|^2.  (a=2 is P1+P3-15P5 with P_m = 2|a_m|^2.)
One pair per worker process (no barriers).  Output lines are unordered; each carries its pair index.
usage: OMP_NUM_THREADS=1 python3 -I circle_fast.py L0 L1 L2 L3 c_start c_end seed nproc [npole=6] [dtype=c64] [nb=64] [extra=0]
extra=1 also evaluates phi = pi/12 and prints the prediction residual (validation)."""
import sys, os, time, numpy as np
from multiprocessing import Pool
here = os.path.dirname(os.path.abspath(__file__))
for d in ('../impl_hw', '../algebraic', '../..'):
    sys.path.insert(0, os.path.normpath(os.path.join(here, d)))
from f5_wide import PertWide
from kramers import half_probes

dims = tuple(int(a) for a in sys.argv[1:5]); c0, c1, seed, nproc = (int(a) for a in sys.argv[5:9])
npole = int(sys.argv[9]) if len(sys.argv) > 9 else 6
dt = {'c64': np.complex64, 'c128': np.complex128}[sys.argv[10] if len(sys.argv) > 10 else 'c64']
nb = int(sys.argv[11]) if len(sys.argv) > 11 else 64
extra = int(sys.argv[12]) if len(sys.argv) > 12 else 0
V = int(np.prod(dims))
p = np.meshgrid(*[2*np.pi*np.fft.fftfreq(d) for d in dims], indexing='ij')
fvec = np.array([np.exp(1j*pm)-1 for pm in p]); p2 = sum(4*np.sin(pm/2)**2 for pm in p); p2[(0,)*4] = 1
DROP = int(os.environ.get('KC_DROP_NSQ', '0'))   # diagnostic: remove photon modes with integer momentum n^2 <= DROP (0 = off)
nsq = sum(n**2 for n in np.meshgrid(*[np.rint(np.fft.fftfreq(d)*d) for d in dims], indexing='ij'))
def field(rng):          # identical to f5_fast_run.field / chaos_split.field (when DROP = 0)
    Ak = np.array([np.fft.fftn(rng.normal(size=dims)) for m in range(4)])/np.sqrt(p2)
    Ak[(slice(None),)+(0,)*4] = 0
    if DROP:
        Ak[:, nsq <= DROP] = 0
    Ak = Ak - fvec*(np.conj(fvec)*Ak).sum(0)/p2
    return np.array([np.fft.ifftn(Ak[m]).real for m in range(4)])

PHI = np.arange(6)*np.pi/6
def harmonics(f6):
    phi = np.concatenate([PHI, PHI + np.pi]); f = np.concatenate([f6, -np.asarray(f6)])
    return {m: (f*np.exp(-1j*m*phi)).mean() for m in (1, 3, 5)}
def evalf(a, ph):
    return sum(2*(a[m]*np.exp(1j*m*ph)).real for m in a)

_P = None; HP = half_probes(dims); assert len(HP) == V
def F(W):
    return 4320*2*_P.logdet_coeffs(W, nb=nb, probes=HP)[4].imag
def work(args):
    global _P
    c, A, B = args
    if _P is None:
        _P = PertWide(dims, npole=npole, dtype=dt)
    t1 = time.time(); f = F(A)
    return f"conf {c}: F5={f/4320:+.10e} 4320*F5={f:+.8e}  [{time.time()-t1:.0f}s]"

if __name__ == '__main__':
    rng = np.random.default_rng(seed); rz = np.random.default_rng(seed + 777777); t0 = time.time()
    print(f"# f_single dims={dims} pairs {c0}..{c1-1} seed={seed} npole={npole} dtype={dt.__name__} nb={nb} nproc={nproc} drop_nsq={DROP}", flush=True)
    jobs = []
    for c in range(c1):
        A = field(rng); B = field(rz)
        if c >= c0:
            jobs.append((c, A, B))
    with Pool(nproc) as pool:
        for s in pool.imap_unordered(work, jobs):
            print(s + f" total {time.time()-t0:.0f}s", flush=True)
