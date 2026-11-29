# sm_chiral_phase

Code for the phase of the lattice chiral determinant of overlap Weyl fermions coupled to U(1) hypercharge,
for one Standard Model generation at weak coupling.

For anomaly-free charges the phase starts at fifth order in the gauge field,
`theta = g^5 (sum_f q_f^5) F5[A] + O(g^7)`, with `sum_f q_f^5 = 4320` for charges `q = 6Y`.
The codes compute `F5` on gauge-field configurations and the variance `M = <(4320 F5)^2>` on the free
Landau-gauge photon ensemble, split into its five-photon and three-photon components `M = S5 + S3`.

Conventions: Wilson kernel with `r = 1` and mass `m0 = -1` (the `*m.py` variants read `m0` from the
environment variable `KC_M0`), fermions antiperiodic in the last direction, rational approximation of the
sign function.

## Requirements

Python 3 with `numpy`, `scipy` and `numba` (used with numpy 2.2, scipy 1.16, numba 0.61).
All drivers are run with `OMP_NUM_THREADS=1` and parallelise over worker processes where an `nproc`
argument is given.

## Layout

`route_c/` — phase on field configurations

| File | Purpose |
|---|---|
| `f5.py`, `f5_fast.py` | Fifth-order phase by perturbation theory around the free field, with the exact trace over the free positive-sign subspace |
| `f5_run.py`, `f5_fast_run.py` | Drivers: `F5` on Gaussian Landau-gauge configurations. `f5_fast_run.py L0 L1 L2 L3 nconf seed nproc [npole=8] [nb=8]` |
| `chaos_split.py` | Exact split of `M` into `S5` and `S3` on configurations. `chaos_split.py L0 L1 L2 L3 nconf seed nproc [npole=6] [h=1e-3]` |
| `accel/synth/circle_fast.py` | Six-angle circle estimator of `S5`, `S3` and `M`. `circle_fast.py L0 L1 L2 L3 c_start c_end seed nproc [npole=6] [dtype=c64] [nb=64] [extra=0]` |
| `accel/synth/f_single.py` | `F5` only, with the same kernel and probe set (same arguments as `circle_fast.py`) |
| `accel/synth/circ_an.py` | Bootstrap analysis of `circle_fast.py` output |
| `accel/synth/gauge_loc.py` | Locality of the gauge variation of the phase |
| `accel/impl_hw/`, `accel/algebraic/kramers.py` | Kernels used by the above: wide-batch and single-precision variants, halving of the probe set |
| `fitM4.py` | Volume dependence of `M` and fits; reads the data described below. `python3 -I fitM4.py` |
| `sm_weights.py` | Group-theory weights for the leading-order estimate with the full SU(3)xSU(2)xU(1) gauge group |
| `sm_check/` | Independent check of the weights and a test of the nonabelian fifth-order phase by exact diagonalization on small lattices |

`diag/` — variance from diagrams, without configurations

| File | Purpose |
|---|---|
| `gam5.py`, `gam5m.py` | Momentum-space five-photon vertex of the phase |
| `mcmom.py`, `mcmom_m.py` | `S5` by Monte Carlo over photon momenta, on an `L^4` lattice or in infinite volume. `mcmom.py mode(L|inf) size term(c5|c3) nsamp seed npole out` |
| `c3det/run2.py`, `c3det/run2m.py` | `S3` with the tadpole photon summed exactly. `run2.py mode size nsamp seed npole out tw pol dtype gamma s0 rho` |
| `c3det/engine*.py`, `c3det/run.py` | Engines and base sampler used by `run2.py` |
| `c3det/analyze.py` | Mean, error, bootstrap interval and tail diagnostics of the sampler outputs |
| `gam5g.py`, `test_gauge.py` | Vertices for two phase prescriptions (fixed reference basis and parallel transport) and the anomaly; gauge-variation tests |
| `kbar.py`, `test_kbar.py` | Fixed-order construction of the gauge-invariant current of Lüscher's measure (development code) |
| `misumi_check.py`, `misumi_cont.py` | Lattice fifth-order phase on the smooth Abelian background of arXiv:2611.27307, and an independent implementation of its continuum value |
| `val_poly.py`, `symchk.py`, `common.py` | Cross-validation of the vertex against `f5_fast.py`, symmetry checks, shared helpers |

## Data

| Location | Content |
|---|---|
| `route_c/data/` | Per-configuration results: `F5` on single configurations (`f5*`, `fsingle*`) and circle-estimator pairs (`circle*`), for `L = 5` to `10`. The subfolders `a/` and `b/` are independent sets of runs |
| `diag/out/` | Per-sample estimates of `S5/V`: `L<L>_c5*` on an `L^4` lattice (`L16_c5i*`: `L = 16`, from a sampler that emphasises soft photon momenta; the estimate is the first column), `inf<N>_c5*` in infinite volume (`_m05`, `_m10`, `_m15` label the Wilson mass `m0 = -0.5, -1, -1.5`), and the output of `misumi_check.py` |
| `diag/c3det/out/` | Per-sample estimates of `S3/V` from `run.py`, `run2.py` and `run2m.py` (first column), with the sampler settings in the header line |

File names end in the random seed. Samples from files of the same kind are pooled.

Each file starts with a docstring giving its conventions and usage. Some docstrings refer to development
files which are not part of this repository.

The samplers in `diag/` are heavy-tailed. Check the tail diagnostics of `c3det/analyze.py` before trusting
an error bar from fewer than several thousand samples.
