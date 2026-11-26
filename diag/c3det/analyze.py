"""Summarise run.py outputs: mean, standard error, bootstrap 68% interval, tail diagnostics.
usage: python -I analyze.py file1 [file2 ...]   (files of the same mode/size are pooled)"""
import sys, numpy as np

def load(fn):
    V = None; rows = []
    for line in open(fn):
        if line.startswith('#'):
            p = line.split()
            if p[1] == 'L':
                V = int(p[2])**4
            continue
        rows.append([float(x) for x in line.split()[:3]])
    return V, np.array(rows)

Vs = set(); data = []
for fn in sys.argv[1:]:
    V, a = load(fn); Vs.add(V); data.append(a)
assert len(Vs) == 1, Vs
V = Vs.pop(); a = np.vstack(data); est = a[:, 0]; n = len(est)
m = est.mean(); e = est.std(ddof=1)/np.sqrt(n)
rng = np.random.default_rng(0)
bs = np.array([rng.choice(est, n).mean() for _ in range(4000)])
lo, hi = np.percentile(bs, [16, 84])
top = np.sort(est)[::-1]
print(f"n = {n}   per-site M3/V = {m:.4e} +- {e:.2e}   boot68 [{lo:.4e}, {hi:.4e}]   rel.std/sample {est.std()/m:.2f}")
print(f"   top-3 samples carry {top[:3].sum()/est.sum()*100:.0f}% ; top-10 {top[:10].sum()/est.sum()*100:.0f}%")
if V:
    print(f"   lattice V = {V}: S3 = M3 = {m*V:.3f} +- {e*V:.3f}   boot68 [{lo*V:.3f}, {hi*V:.3f}]")
