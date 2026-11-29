"""Summary of all Monte Carlo results with calibrated errors and every cross-check between independent determinations.
Policy (accepted 11-27): pool by sample, fixed-weight fits + bootstrap, asymmetric errors, grade by effective samples.
usage: python3 -I summary_table.py > out/summary_table.txt"""
import sys, glob, re, os, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', ''); C = 'diag/c3det/'
rng = np.random.default_rng(20261128)
def files(pats):
    seen = {}
    for f in sorted(sum([glob.glob(D + p) for p in pats], [])): seen.setdefault(os.path.basename(f), f)
    return list(seen.values())
def col0(pats):
    v = []
    for f in files(pats):
        for l in open(f):
            if l.startswith('#') or not l.strip(): continue
            try: v.append(float(l.split()[0]))
            except ValueError: pass
    return np.array(v)
def cfg(pats):
    v = [float(m) for f in files(pats) for m in re.findall(r'4320\*F5=(\S+)', open(f).read())]
    return np.array(v)**2
def neff(x): return x.sum()**2/(x**2).sum()
def mult(ne):
    c = max(ne, 5.0)**(1/3); return 1 - 0.75/c, 1 + 3.0/c
def grade(ne): return 'A' if ne >= 250 else ('B' if ne >= 80 else ('C' if ne >= 30 else 'D'))
def q(tag, x, sc=1.0, per=None, note=''):
    x = np.asarray(x)*sc; n = len(x)
    if n < 20: print(f"  {tag:30s} n={n:6d}  (too few)  {note}"); return None
    m = x.mean(); se = x.std(ddof=1)/np.sqrt(n); ne = neff(x); d, u = mult(ne)
    ps = f"   per site {m/per*1e3:6.3f}(-{d*se/per*1e3:.3f}+{u*se/per*1e3:.3f})e-3" if per else ''
    print(f"  {tag:30s} n={n:6d} n_eff={ne:5.0f} {grade(ne)}  {m:8.3f} +- {se:6.3f} ({se/abs(m)*100:4.1f}%)  calibrated -{d*se:6.3f} +{u*se:6.3f}{ps}  {note}")
    return m, se, d*se, u*se, ne
def fixed(m, se, ne=1e9): d, u = mult(ne); return m, se, d*se, u*se, ne
def add(a, b): return a[0] + b[0], np.hypot(a[1], b[1]), np.hypot(a[2], b[2]), np.hypot(a[3], b[3]), min(a[4], b[4])
pn = []
def cmpr(tag, a, b):
    if a is None or b is None: return
    lo, hi = (a, b) if a[0] < b[0] else (b, a); zn = abs(a[0] - b[0])/np.hypot(a[1], b[1]); zc = abs(a[0] - b[0])/np.hypot(lo[3], hi[2])
    weak = ' (one side below 30 effective samples)' if min(a[4], b[4]) < 30 else ''
    print(f"   {tag:50s} {a[0]:8.3f} vs {b[0]:8.3f}   ratio {a[0]/b[0]:5.2f}   naive {zn:4.1f}   calibrated {zc:4.1f}{weak}"); pn.append((zn, zc))

print("grade by effective samples n_eff = (sum x)^2/sum x^2: A >= 250, B 80-250, C 30-80, D < 30 (indicative only). Calibrated = asymmetric 68% errors.")
print("\n[1] S5, lattice diagrams, IR sampler, m0 = -1"); S5 = {}
for L in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12): S5[L] = q(f'L={L}', col0([f'diag/out/L{L}_c5i_s[34]*.txt']), L**4, L**4, 'running' if L in (3, 9) else '')
for L in (14, 16): S5[L] = q(f'L={L}', col0([f'diag/out/L{L}_c5i_s*.txt', f'diag/out/L{L}_c5i_s*.txt', f'diag/out/L{L}_c5i_s*.txt']), L**4, L**4, 'running' if L == 14 else '')
print("\n[2] S5, lattice diagrams, IR sampler, other Wilson masses"); S5m = {}
for m in ('m05', 'm15'):
    for L in (8, 10, 12): S5m[m, L] = q(f'{m} L={L}', col0([f'diag/out/L{L}_c5i_{m}_s*.txt']), L**4, L**4)
print("\n[3] c5 in infinite volume (continuous photon momenta) [1e-3]"); INF = {}
INF['m10'] = q('m0=-1.0', col0(['diag/out/inf8_c5_m10_s53*.txt', 'diag/out/inf8_c5_s310?.txt', 'diag/out/inf8_c5_m10_s53*.txt']), 1e3)
INF['m10s'] = q('m0=-1.0, fixed-norm polarisations', col0(['diag/out/inf8s_c5_m10_s61*.txt']), 1e3)
INF['m10si'] = q('m0=-1.0, fixed-norm + small-s sampler', col0(['diag/out/inf8si_c5_m10_s61*.txt', 'diag/out/inf8si_c5_m10_s61*.txt']), 1e3)
INF['m10all'] = q('m0=-1.0, all samples', col0(['diag/out/inf8_c5_m10_s53*.txt', 'diag/out/inf8_c5_s310?.txt', 'diag/out/inf8_c5_m10_s53*.txt', 'diag/out/inf8s_c5_m10_s61*.txt', 'diag/out/inf8si_c5_m10_s61*.txt', 'diag/out/inf8si_c5_m10_s61*.txt']), 1e3)
INF['m05si'] = q('m0=-0.5, fixed-norm + small-s sampler', col0(['diag/out/inf8si_c5_m05_s61*.txt', 'diag/out/inf8si_c5_m05_s61*.txt']), 1e3)
INF['m15si'] = q('m0=-1.5, fixed-norm + small-s sampler', col0(['diag/out/inf8si_c5_m15_s61*.txt', 'diag/out/inf8si_c5_m15_s61*.txt']), 1e3)
INF['m05'] = q('m0=-0.5', col0(['diag/out/inf8_c5_m05_s51*.txt', 'diag/out/inf8_c5_m05_s51*.txt']), 1e3)
INF['m15'] = q('m0=-1.5', col0(['diag/out/inf8_c5_m15_s52*.txt', 'diag/out/inf8_c5_m15_s52*.txt']), 1e3)
PL = {4: ['out/c3w_L4_s*.txt'], 5: ['out/c3g0_L5_s*.txt', 'out/c3w_L5_s*.txt', 'out/c3_L5_s*.txt'], 6: ['out/c3g0_L6_s*.txt', 'out/c3w_L6_s*.txt', 'out/c3_L6_s*.txt'], 7: ['out/c3g0_L7_s*.txt', 'out/c3w_L7_s*.txt'],
      8: ['out/c3g0_L8_s8*.txt', 'out/c3w_L8_s*.txt', 'out/c3gm2_L8_s*.txt'], 9: ['out/c3w_L9_s*.txt'], 10: ['out/c3g0_L10_s10*.txt', 'out/c3w_L10_s*.txt'], 11: ['out/c3w_L11_s*.txt'], 12: ['out/c3w_L12_s*.txt']}
SO = lambda L: [C + f'out/c3m_L{L}_s*.txt', C + f'out/c3m_L{L}_s*.txt', C + f'out/c3m_L{L}_s*.txt']
print("\n[4] S3, deterministic tadpole, m0 = -1: plain samplers | softest-leg sampler | pooled by sample"); S3p, S3s, S3 = {}, {}, {}; Y = {}
for L in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
    a = col0([C + p for p in PL.get(L, [])]); b = col0(SO(L)); Y[L] = b
    S3p[L] = q(f'L={L} plain', a, L**4, L**4) if len(a) else None; S3s[L] = q(f'L={L} softest-leg', b, L**4, L**4, 'running' if L in (3, 4, 7, 9, 10, 11, 12) else '')
    S3[L] = q(f'L={L} POOLED', np.concatenate([a, b]), L**4, L**4); print()
print("[5] S3, other Wilson masses"); S3m = {}
for m in ('m05', 'm15'):
    for L in (8, 10):
        a = col0([C + f'out/c3g0_L{L}_{m}_s*.txt', C + f'out/c3g0_L{L}_{m}_s*.txt']); b = col0([C + f'out/c3m_L{L}_{m}_s*.txt'])
        S3m[m, L, 'p'] = q(f'{m} L={L} plain', a, L**4, L**4); S3m[m, L, 's'] = q(f'{m} L={L} softest-leg', b, L**4, L**4, 'running')
        S3m[m, L] = q(f'{m} L={L} POOLED', np.concatenate([a, b]), L**4, L**4)
print("\n[6] M(L) = <theta^2>/g^10 from field configurations"); M = {}
M[3] = q('L=3 (new)', cfg(['soft/M_3333_s130?.txt']), note='running')
M[4] = q('L=4 (new)', cfg(['soft/M_4444_s1201.txt', 'soft/M_4444_s1203.txt', 'soft/M_4444_s120?.txt']), note='running'); M[5] = q('L=5 (new)', cfg(['soft/M_5555_s1202.txt', 'soft/M_5555_s120?.txt']), note='running')
M[6] = q('L=6 (new)', cfg(['soft/M_6666_s121?.txt']), note='running')
src = {7: ['fsingle_7777_s9?7.txt', 'f5_7x7x7x7_s901.txt'], 8: ['f5fast_8x8x8x8_s902.txt', 'f5fast_np6_8x8x8x8_s90?.txt', 'fsingle_8888_s90[78].txt'], 9: ['fsingle_9999_s919.txt', 'f5fast_np6_9x9x9x9_s904.txt'], 10: ['fsingle_10101010_s9?0.txt', 'f5fast_np6_10x10x10x10_s903.txt']}
for L in (4, 5, 6, 7): M['b1', L] = q(f'L={L} (lowest-shell study set)', cfg([f'soft/B1_L{L}_s111{L-3}_drop0.txt']))
for L, fs in src.items(): M[L] = q(f'L={L}', cfg(['route_c/data/a/' + f for f in fs] + ['route_c/data/b/' + f for f in fs] + (['diag/out/fsingle_10101010_s940.txt'] if L == 10 else []) + [f'soft/M_{L}{L}{L}{L}_s12??.txt', f'soft/M_{L}{L}{L}{L}_s12??.txt', f'soft/M_{L}{L}{L}{L}_s12??.txt']), note='running' if L == 10 else '')
M['c', 5] = fixed(7.79, 0.38, 150); M['c', 6] = fixed(9.32, 0.45, 150); print("  circle estimator (as in the draft): L=5 7.79 +- 0.38, L=6 9.32 +- 0.45")
print("\n[7] S5(PT) - S5(WB), paired, per site [1e-3]"); PT = {}
for L, pats in ((4, ['soft/E_L4i_s*.txt']), (6, ['soft/E_L6i_s*.txt']), (8, ['soft/E_L8i_s*.txt']), (10, ['soft/E_L10i_s*.txt'])):
    d = np.vstack([np.atleast_2d(np.loadtxt(f, comments='#'))[:, :2] for f in files(pats)]); PT[L] = q(f'L={L}', d[:, 1] - d[:, 0], 1e3)

print("\n[8] derived coefficients")
X = {L: col0([f'diag/out/L{L}_c5i_s4*.txt'])*L**4 for L in (7, 8, 9, 10, 11, 12)}
for L in (14, 16): X[L] = col0([f'diag/out/L{L}_c5i_s*.txt', f'diag/out/L{L}_c5i_s*.txt', f'diag/out/L{L}_c5i_s*.txt'])*L**4
def wfit(Ls, y, w):
    V = np.array(Ls, float)**4; A = np.vstack([V, np.ones_like(V)]).T; Cm = np.linalg.inv(A.T@(A*w[:, None])); p = Cm@A.T@(w*y); return p, np.sqrt(np.diag(Cm)), (w*(y - A@p)**2).sum()
fits = {}
for Ls in ((7, 8, 9, 10, 11, 12), (8, 9, 10, 11, 12), (7, 8, 9, 10, 11, 12, 14), (10, 11, 12, 14)):       # L=16 dropped 11-28
    y0 = np.array([X[L].mean() for L in Ls]); e0 = np.array([X[L].std(ddof=1)/np.sqrt(len(X[L])) for L in Ls]); p0, s0, chi = wfit(Ls, y0, 1/e0**2)
    bs = np.array([wfit(Ls, np.array([X[L][rng.integers(len(X[L]), size=len(X[L]))].mean() for L in Ls]), 1/e0**2)[0] for _ in range(1500)]); qv = np.percentile(bs[:, 0]*1e3, [2.275, 15.865, 84.135, 97.725])
    fits[Ls] = (p0, bs); print(f"   c5 (m0=-1), S5 = c5 V + f, L={Ls}: c5 = {p0[0]*1e3:.3f} +- {s0[0]*1e3:.3f}, f = {p0[1]:.2f} +- {s0[1]:.2f}, chi2 {chi:.1f}/{len(Ls)-2}; bootstrap 68% [{qv[1]:.3f}, {qv[2]:.3f}], 95% [{qv[0]:.3f}, {qv[3]:.3f}] e-3")
SL = {}
for m, lab in (('m05', '-0.5'), ('m15', '-1.5')):
    a, b = S5m[m, 8], S5m[m, 12]; sl = (b[0] - a[0])/(12**4 - 8**4)*1e3; SL[m] = (sl, np.hypot(a[1], b[1])/(12**4 - 8**4)*1e3, np.hypot(a[3], b[2])/(12**4 - 8**4)*1e3, np.hypot(a[2], b[3])/(12**4 - 8**4)*1e3, min(a[4], b[4]))
    print(f"   c5 (m0={lab}), slope of S5 between L=8 and 12: {sl:.3f} +- {SL[m][1]:.3f} e-3   [S5(10)/V = {S5m[m,10][0]/1e4*1e3:.3f}]")
a, b = S5[8], S5[12]; SL['m10'] = ((b[0] - a[0])/(12**4 - 8**4)*1e3, np.hypot(a[1], b[1])/(12**4 - 8**4)*1e3, np.hypot(a[3], b[2])/(12**4 - 8**4)*1e3, np.hypot(a[2], b[3])/(12**4 - 8**4)*1e3, min(a[4], b[4]))
print(f"   c5 (m0=-1.0), slope of S5 between L=8 and 12: {SL['m10'][0]:.3f} +- {SL['m10'][1]:.3f} e-3")
def plateau(Yd, Ls, lab):
    w = np.array([neff(Yd[L]) for L in Ls]); m = np.array([Yd[L].mean() for L in Ls])*1e3; avg = (w*m).sum()/w.sum(); e = np.array([Yd[L].std(ddof=1)/np.sqrt(len(Yd[L])) for L in Ls])*1e3
    bs = [sum(wi*Yd[L][rng.integers(len(Yd[L]), size=len(Yd[L]))].mean()*1e3 for wi, L in zip(w, Ls))/w.sum() for _ in range(3000)]; qv = np.percentile(bs, [2.275, 15.865, 84.135, 97.725])
    print(f"   c3 {lab}, L={Ls}: {avg:.3f}, bootstrap 68% [{qv[1]:.3f}, {qv[2]:.3f}], 95% [{qv[0]:.3f}, {qv[3]:.3f}] e-3; n_eff total {w.sum():.0f}; chi2 about the average {(((m - avg)/e)**2).sum():.1f}/{len(Ls)-1}")
    return avg, qv
YP = {L: np.concatenate([col0([C + p for p in PL[L]]), Y[L]]) for L in (8, 9, 10, 11, 12)}
C3 = {}
for Ls in ((8, 9, 10, 11, 12), (9, 10, 11, 12)): C3['soft', Ls] = plateau(Y, Ls, 'softest-leg only   '); c3 = C3['pool', Ls] = plateau(YP, Ls, 'both samplers pooled')
print("   draft values: c5 = 2.37 +- 0.16 (infinite volume), c3 = 0.81 +- 0.05, c5 + c3 = 3.19 +- 0.17")

print("\n[9] consistency of independent determinations (difference in units of the naive and of the calibrated error)")
print("  (a) configurations vs diagrams: M vs S5 + S3")
for L in (3, 4, 5):
    if M[L] is not None and S5[L] is not None and S3[L] is not None: cmpr(f'M (new configs) vs S5+S3, L={L}', M[L], add(S5[L], S3[L]))
for L in (5, 6): cmpr(f'M (circle, draft) vs S5+S3, L={L}', M['c', L], add(S5[L], S3[L]))
for L in (4, 5, 6, 7): cmpr(f'M (lowest-shell study set) vs S5+S3, L={L}', M['b1', L], add(S5[L], S3[L]))
for L in (7, 8, 9, 10): cmpr(f'M vs S5+S3, L={L}', M[L], add(S5[L], S3[L]))
print("  (b) S3: plain samplers vs softest-leg sampler")
for L in (4, 5, 6, 7, 8, 9, 10, 11, 12): cmpr(f'S3 L={L} plain vs softest-leg', S3p[L], S3s[L])
for m in ('m05', 'm15'):
    for L in (8, 10): cmpr(f'S3 {m} L={L} plain vs softest-leg', S3m[m, L, 'p'], S3m[m, L, 's'])
print("  (c) S5: IR sampler vs old sampler")
def qq(pats, L): x = col0(pats)*L**4; n = len(x); se = x.std(ddof=1)/np.sqrt(n); d, u = mult(neff(x)); return x.mean(), se, d*se, u*se, neff(x)
for L in (8, 9, 10): cmpr(f'S5 L={L} IR vs old sampler', S5[L], qq([f'diag/out/L{L}_c5_s4*.txt'], L))
print("  (d) c5: lattice slope (L=8 to 12) vs infinite volume [1e-3]")
for m, lab in (('m05', '-0.5'), ('m10', '-1.0'), ('m15', '-1.5')): cmpr(f'c5 m0={lab} lattice slope vs infinite volume', SL[m], INF[m])
print("  (e) S5 at L=14 vs the extrapolation of the L=7-12 fit")
p0, bs = fits[(7, 8, 9, 10, 11, 12)]
for L in (14,): pr = bs@np.array([L**4, 1.0]); cmpr(f'S5 L={L} measured vs predicted', S5[L], fixed(p0@np.array([L**4, 1.0]), pr.std()))
print("  (f) volume law: M(10) vs (c5 + c3) V + f")
if M[10] is not None: cmpr('M L=10 vs (c5+c3) V + f', M[10], fixed((p0[0] + c3[0]*1e-3)*1e4 + p0[1], np.hypot(bs[:, 0].std()*1e4, 0.06e-3*1e4)))
pn = np.array(pn); print(f"\n   {len(pn)} comparisons: rms naive {np.sqrt((pn[:,0]**2).mean()):.2f}, calibrated {np.sqrt((pn[:,1]**2).mean()):.2f} (1.0 if the errors are right); beyond 2: naive {np.sum(pn[:,0] > 2)}, calibrated {np.sum(pn[:,1] > 2)}; beyond 3: {np.sum(pn[:,1] > 3)}")

# ---- machine-readable dump for the paper floats (paper_stage/stage_floats.py)
import json
def J(t): return None if t is None else dict(zip(('mean', 'se', 'dn', 'up', 'neff'), map(float, t)))
out = {'S5': {str(L): J(v) for L, v in S5.items()}, 'S3_soft': {str(L): J(v) for L, v in S3s.items()}, 'S3_plain': {str(L): J(v) for L, v in S3p.items()},
       'S3_pool': {str(L): J(v) for L, v in S3.items()}, 'M': {str(k): J(v) for k, v in M.items() if not isinstance(k, tuple)},
       'S5m': {f'{m}_{L}': J(v) for (m, L), v in S5m.items()}, 'S3m': {'_'.join(map(str, k)): J(v) for k, v in S3m.items()},
       'c5_slope': {m: J(v) for m, v in SL.items()}, 'c5_inf': {m: J(v) for m, v in INF.items()}, 'PT_minus_WB': {str(L): J(v) for L, v in PT.items()},
       'c5_fit': {'-'.join(map(str, Ls)): dict(c5=float(p[0]*1e3), f=float(p[1]), c5_se=float(b[:, 0].std()*1e3), f_se=float(b[:, 1].std()),
                                               c5_68=[float(x) for x in np.percentile(b[:, 0]*1e3, [15.865, 84.135])]) for Ls, (p, b) in fits.items()},
       'c3': {f"{k}_{'-'.join(map(str, Ls))}": dict(mean=float(a), lo68=float(qv[1]), hi68=float(qv[2]), lo95=float(qv[0]), hi95=float(qv[3])) for (k, Ls), (a, qv) in C3.items()}}
json.dump(out, open(D + 'diag/out/paper_numbers.json', 'w'), indent=1)
