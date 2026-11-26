"""Bootstrap analysis of circle_fast output (and paired chaos_split if given).
usage: python3 -I circ_an.py circle_out.txt [chaos_split_out.txt]"""
import sys, re, numpy as np
rows = {}
for l in open(sys.argv[1]):
    m = re.match(r'conf (\d+):.*P1=(\S+) P3=(\S+) P5=(\S+)', l)
    if m:
        rows[int(m[1])] = [float(x) for x in m.groups()[1:]]
idx = sorted(rows); P = np.array([rows[i] for i in idx]); n = len(idx)
P1, P3, P5 = P.T
est = {'S5=16P5': 16*P5, 'S3(a=2)=P1+P3-15P5': P1+P3-15*P5, 'S3(a=0)=4P3-20P5': 4*P3-20*P5, 'Mc=P1+P3+P5': P1+P3+P5}
b = np.random.default_rng(0).integers(0, n, (4000, n))
print(f"{sys.argv[1]}: {n} pairs")
for k, x in est.items():
    print(f"  {k:22s} {x.mean():8.3f} +- {x[b].mean(1).std():.3f}   (var/pair {x.var():.1f})")
if len(sys.argv) > 2:
    cs = {}
    for l in open(sys.argv[2]):
        m = re.match(r'conf (\d+): F=(\S+) dF=(\S+)', l)
        if m:
            cs[int(m[1])] = (float(m[2]), float(m[3]))
    com = [i for i in idx if i in cs]
    F = np.array([cs[i] for i in com]); F2, D2 = F[:, 0]**2, F[:, 1]**2
    s3o = (5*F2-D2)/2; bb = np.random.default_rng(1).integers(0, len(com), (4000, len(com)))
    sel = np.array([idx.index(i) for i in com]); s3c = est['S3(a=2)=P1+P3-15P5'][sel]
    print(f"  paired on {len(com)}: old S3 {s3o.mean():.3f} +- {s3o[bb].mean(1).std():.3f}  new S3 {s3c.mean():.3f} +- {s3c[bb].mean(1).std():.3f}"
          f"  var ratio old/new {s3o.var()/s3c.var():.1f}")
