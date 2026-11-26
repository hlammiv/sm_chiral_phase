"""M(L) = <(4320 F5)^2> vs volume, all data (11-24). Inputs in route_c/data/ (copied from lenore/loranne/laptop).
L=4: chaos_split (hardcoded); L=5,6: circle Mc (lenore+loranne pair files, deduplicated by pair index); L>=7: single-F configs
(production f5/f5fast + f_single), F^2 averaged.  S3 from the deterministic tadpole code (hardcoded, topic4_plan.md); c5_inf from diag/out.
usage: python3 -I fitM4.py"""
import re, glob, os, numpy as np
here = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(here, 'data')
rng = np.random.default_rng(7)
def boot(x, n=10000): return x.mean(), np.std([rng.choice(x, len(x)).mean() for _ in range(n)])
def F(fs): return np.concatenate([np.array([float(m) for m in re.findall(r'4320\*F5=(\S+)', open(f).read())]) for f in fs])
def circ(pat):
    rows = {}
    for f in sorted(glob.glob(os.path.join(D, pat))):
        for m in re.finditer(r'conf (\d+):.*?Mc=(\S+)', open(f).read()):
            rows.setdefault(int(m[1]), float(m[2]))
    return np.array(list(rows.values()))
M = {4: (9.15, 1.02, 'chaos_split 300')}
for L in (5, 6):
    x = circ(f'*/circle_{L}{L}{L}{L}_*.txt'); m, e = boot(x); M[L] = (m, e, f'circle {len(x)} pairs')
src = {7: ['lenore/f5_7x7x7x7_s901.txt', 'lenore/fsingle_7777_s917.txt', 'loranne/fsingle_7777_s927.txt', 'loranne/fsingle_7777_s937.txt'],
       8: ['lenore/f5fast_8x8x8x8_s902.txt', 'loranne/f5fast_np6_8x8x8x8_s905.txt', 'lenore/f5fast_np6_8x8x8x8_s906.txt', 'lenore/fsingle_8888_s907.txt', 'loranne/fsingle_8888_s908.txt'],
       9: ['lenore/f5fast_np6_9x9x9x9_s904.txt', 'lenore/fsingle_9999_s919.txt', 'fsingle_9999_s929.txt'],
       10: ['lenore/f5fast_np6_10x10x10x10_s903.txt', 'lenore/fsingle_10101010_s920.txt', 'loranne/fsingle_10101010_s930.txt']}
for L, fs in src.items():
    x = F([os.path.join(D, f) for f in fs])**2; m, e = boot(x); M[L] = (m, e, f'{len(x)} cfg')
S3 = {5: (1.27, .19), 6: (1.85, .44), 7: (3.88, 1.09), 8: (3.48, .29), 9: (6.24, 2.17), 10: (8.0, 1.1), 11: (10.98, 2.27), 12: (15.26, 2.59)}
dd = os.path.join(here, '..', 'diag', 'out')
c5x = np.concatenate([np.loadtxt(f, comments='#', ndmin=1) for f in sorted(set(glob.glob(dd + '/inf8_c5_s310*.txt') + glob.glob(dd + '/inf8_c5_m10_s53*.txt') + glob.glob(dd + '/lor/inf8_c5_m10_s53*.txt')))])
c5, c5e = c5x.mean(), c5x.std()/len(c5x)**.5
Lp = np.array([8, 9, 10, 11, 12.]); s3v = np.array([S3[int(L)][0]/L**4 for L in Lp]); s3e = np.array([S3[int(L)][1]/L**4 for L in Lp]); w = 1/s3e**2
c3, c3e = (s3v*w).sum()/w.sum(), w.sum()**-.5
print(f"c5_inf(m0=-1) = {c5*1e3:.3f} +- {c5e*1e3:.3f} e-3 ({len(c5x)} samples);  c3 plateau L=8-12 = {c3*1e3:.3f} +- {c3e*1e3:.3f} e-3;  sum = {(c5+c3)*1e3:.3f} +- {np.hypot(c5e,c3e)*1e3:.3f} e-3")
print(" L   M               source             S3_det        S5 = M - S3     (c5+c3)V")
for L in sorted(M):
    m, e, s = M[L]; t = S3.get(L)
    print(f"{L:2d}  {m:7.2f} +- {e:5.2f}  {s:17s}  " + (f"{t[0]:5.2f}+-{t[1]:4.2f}   {m-t[0]:6.2f} +- {np.hypot(e,t[1]):5.2f}" if t else " "*31) + f"   {(c5+c3)*L**4:6.2f}")
def fit(Ls, y, e, c=None):
    V = np.array(Ls)**4.; y = np.array(y); w = 1/np.array(e)**2
    if c is None:
        X = np.vstack([V, np.ones_like(V)]).T; C = np.linalg.inv(X.T@(X*w[:, None])); p = C@X.T@(w*y)
        return p, np.sqrt(np.diag(C)), (w*(y - X@p)**2).sum(), len(V)-2
    f = (w*(y - c*V)).sum()/w.sum(); return (c, f), (0, w.sum()**-.5), (w*(y - c*V - f)**2).sum(), len(V)-1
for Ls in ([5, 6, 7, 8, 9, 10], [6, 7, 8, 9, 10], [7, 8, 9, 10], [4, 5, 6, 7, 8, 9, 10]):
    y = [M[L][0] for L in Ls]; e = [M[L][1] for L in Ls]
    p, pe, chi, dof = fit(Ls, y, e); print(f"\nL={Ls}: M = cV + f: c = {p[0]*1e3:.2f} +- {pe[0]*1e3:.2f} e-3, f = {p[1]:.2f} +- {pe[1]:.2f}, chi2 = {chi:.1f}/{dof}")
    p, pe, chi, dof = fit(Ls, y, e, c5+c3); print(f"   c fixed = c5+c3 = {(c5+c3)*1e3:.2f}e-3: f = {p[1]:.2f} +- {pe[1]:.2f}, chi2 = {chi:.1f}/{dof}")
Ls = [5, 6, 7, 8, 9, 10]; y = [M[L][0]-S3[L][0] for L in Ls]; e = [np.hypot(M[L][1], S3[L][1]) for L in Ls]
p, pe, chi, dof = fit(Ls, y, e); print(f"\nS5 = M - S3, L=5-10: c5 = {p[0]*1e3:.2f} +- {pe[0]*1e3:.2f} e-3 (inf {c5*1e3:.2f}), f5 = {p[1]:.2f}, chi2 = {chi:.1f}/{dof}")
p, pe, chi, dof = fit(Ls, y, e, c5); print(f"   c5 fixed = {c5*1e3:.2f}e-3: f5 = {p[1]:.2f} +- {pe[1]:.2f}, chi2 = {chi:.1f}/{dof}")
