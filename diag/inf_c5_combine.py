"""Infinite-volume c5 at m0 = -1 from the fixed-norm + small-s sampler, old (8^4 loop grid everywhere, inf8si_*) and new
(finer loop grid for soft samples, inf8sf_*) runs.  The region s = sum khat^2 >= SC uses all samples; the region s < SC uses
the new runs only (the 8^4 grid is noise there).  The split depends on the photon momenta only, so each part is unbiased.
usage: python3 inf_c5_combine.py [SC=4] [tag=m10]      (run from topic4/; tag m05 / m15 for the other Wilson masses)"""
import sys, glob, numpy as np
SC = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
TAG = sys.argv[2] if len(sys.argv) > 2 else 'm10'
def load(pat):
    D = [np.loadtxt(f, ndmin=2)[:, :2] for p in pat for f in sorted(glob.glob(p))]
    D = [d for d in D if d.size]; return np.vstack(D) if D else np.empty((0, 2))
old = load([f'diag/out/inf8si_c5_{TAG}_s61*.txt'])
new = load([f'diag/out/inf8sf_c5_{TAG}_s6*.txt'])
def ms(x): return x.mean()*1e3, x.std(ddof=1)/np.sqrt(len(x))*1e3, x.sum()**2/(x**2).sum()
print(f"old runs: n = {len(old)}   c5 = %.4f +- %.4f  (n_eff %.0f)" % ms(old[:, 0]))
if len(new) > 1:
    print(f"new runs: n = {len(new)}   c5 = %.4f +- %.4f  (n_eff %.0f)   soft samples (s < {SC:g}): {(new[:,1] < SC).sum()}" % ms(new[:, 0]))
    al = np.vstack([old, new]); A = np.where(al[:, 1] >= SC, al[:, 0], 0.0); B = np.where(new[:, 1] < SC, new[:, 0], 0.0)
    a, da, _ = ms(A); b, db, _ = ms(B)
    print(f"s >= {SC:g} (all {len(al)} samples): {a:.4f} +- {da:.4f}     s < {SC:g} (new {len(new)} samples): {b:+.4f} +- {db:.4f}")
    # calibrated asymmetric errors, same rule as diag/summary_table.py: (1 - 0.75/n_eff^(1/3), 1 + 3/n_eff^(1/3)) x standard error, per part, added in quadrature
    mult = lambda ne: (1 - 0.75/max(ne, 5.0)**(1/3), 1 + 3.0/max(ne, 5.0)**(1/3))
    na, nb = ms(A)[2], ms(B)[2]; nb = nb if nb == nb else 1e9      # no soft samples yet: that part is exactly 0 with no error
    (dA, uA), (dB, uB) = mult(na), mult(nb)
    print(f"calibrated c5 = {a+b:.4f} -{np.hypot(dA*da, dB*db):.4f} +{np.hypot(uA*da, uB*db):.4f}  (n_eff: s>= {na:.0f}, s< {nb:.0f})")
    print(f"combined c5 = {a+b:.4f} +- {np.hypot(da, db):.4f}  (1e-3)     largest |sample|/mean: s>= {np.abs(A).max()/(a*1e-3):.0f}, s< {np.abs(B).max()/((a+b)*1e-3):.0f}")
    bo, dbo, _ = ms(np.where(old[:, 1] < SC, old[:, 0], 0.0)); print(f"for comparison, s < {SC:g} from the old runs: {bo:+.4f} +- {dbo:.4f}")
