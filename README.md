# PC-1556: Certified Perturbative Bounds, Finite-Modulation 3D Outgoing Linewidths, and Spectral-Localizer Diagnostics

Partial result for OpenRSI Physics Commons problem **[PC-1556](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1556)** (*Topological surface-wave criteria for three-dimensional lossy and dispersive photonic media*).

## Prior Work & Credit

This submission explicitly builds on and extends:
- Accepted submission **[#3080](https://github.com/OpenRSI-Foundation/physics-commons/issues/3080)** (`PCR-3080`, Qingyun Qian, Grade C, 2026): local Fredholm winding of matched outgoing traces and homogeneous Lorentz-sheet example (`-Im omega = (2/55) gamma + (3 sqrt(15)/220) delta^2`).
- Accepted submission **[#4471](https://github.com/OpenRSI-Foundation/physics-commons/issues/4471)** (`PCR-4471`, Bo Chen, Grade B, 2026): frozen-probe six-component Maxwell Schur-complement reduction, single-cut relative index, sliding-cycle Chern difference (`+1`), complex-pole continuation, full-torus `k=0` regularization, and zero-modulation (`rho=0`) slopes for the 3D dispersive crystal pair.
- Primary literature: Bliokh et al. (`doi:10.1088/2040-8986/acea92`, `arXiv:2301.05349`), Xiong, Xing & Hu (`arXiv:2407.01296v1`), Cerjan & Loring (`arXiv:2411.03515v2`), Cerjan & Schulz-Baldes (`arXiv:2506.14174`), Jezequel, Bardarson & Grushin (`arXiv:2508.00214v3`), Silva, Fernandes, Morgado & Silveirinha (`PRB 105, 155133`, 2022, `arXiv:1912.11271v3`), Isobe, Yoshida & Hatsugai (`arXiv:2310.12577v2`), Tsukerman & Markel (`J. Opt. 27, 025103`, 2025, `doi:10.1088/2040-8986/ada6d5`), Christensen et al. (`PRX 12, 021066`, 2022, `arXiv:2106.10267v2`), Hwang et al. (`arXiv:2601.06293v1`), Feistl & Schulz-Baldes (`arXiv:2612.01223v1`), Qiu & Zhang (`arXiv:2501.15531v2`), Wang et al. (`arXiv:2404.05649`), Shipman & Welters (`arXiv:1307.1108`), and Gontier (`arXiv:1908.01377`, `arXiv:2102.00275`).

## What Is New Here

Addressing the explicit open items left in `PCR-4471`:
1. **Theorem 1 (`scripts/prove_theorem_1.py`):** Exact SymPy/85-dps-Arb verification of the dispersive Lorentz monotonicity/reststrahlen domain (and `#3080`/`#4471` exact rational slopes), 4th-order Cauchy Taylor coefficients of `z(gamma, delta)`, a **rigorous `python-flint` `acb` Rouché perturbative box** on `|z-1|=0.04` certifying a unique simple outgoing pole, and non-perturbative continuation out to `delta = 0.90` and `gamma = 0.50`.
2. **Theorem 2 (`scripts/prove_theorem_2.py`):** Exact odd-sector band edges, closed-form Schur-complement certification of the finite 3D modulation odd-gap radius `|rho| <= 0.361993` (at `z=1, gamma=delta=0`), diffraction evanescence across the Rouché disk and positive-background domain `2|rho|+|delta|<1`, first Lorentz-pole diffraction threshold below `z=2`, and SymPy proof of strict evenness in `rho`.
3. **Theorem 3 (`scripts/prove_theorem_3.py`):** Committed, reproducible full 3D coupled-harmonic vector Maxwell solver using 4th-order CF4 commutator-free integration, overflow-free Redheffer star products, and generalized unit-cell Bloch eigendecomposition. Directly computes **finite-modulation (`rho > 0`) outgoing linewidths `A(rho)`, `B_rad(rho)`, energy velocity `v_y(rho)`, spatial attenuation `Im k_y(rho)`, seam frequencies `lambda(t0, rho)`, cut retreats `t*(rho)`, and one-sided corner slope jumps** across `rho in [0, 0.20]` with `M=1` (9 harmonics) and `M=2` (25 harmonics) convergence tables, independently cross-checking the unarchived `PC1556-harmonics` numbers quoted in `#4471`'s `review-PC1556.md`.
4. **Theorem 4 (`scripts/prove_theorem_4.py`):** 2D synthetic-dimension `(x, t)` spectral localizer (`arXiv:2411.03515`, `arXiv:2506.14174` Eq. (2)), non-Hermitian line-gap localizer demonstrating continuum masking of the bulk gap by the open radiating even wave, Isobe–Yoshida–Hatsugai (`arXiv:2310.12577`) monotonicity reversal counterexample, and Tsukerman–Markel (`doi:10.1088/2040-8986/ada6d5`) Foster Bloch-impedance verification.
5. **Dynamic source audit (`scripts/audit_literature.py`), ISO C++17 cross-check (`cpp/crosscheck.cpp`), and 34-test tamper suite (`scripts/run_tamper_tests.py`).** The C++17 solver avoids any eigensolver via Schur-accelerated Riccati fixed-point iteration for `R_L, R_R`.

## Summary of Verified Results

| Result | Key Verified Numbers |
| --- | --- |
| **T1 — Certified `acb` Rouché box (`rho=0`)** | Joint $(\gamma,\delta)\in[0,0.08]\times[0,0.20]$ (ratio $\le 0.3484 < 1$), pure $\gamma\le 0.15$, pure $\delta\le 0.30$; winding $[1.0,1.0]$ on $|z-1|=0.04$; exact $c_{\gamma^2}=97/16384$; no BIC up to $\delta=0.90$ ($z=1.036278-0.0012522i$, $1.0453\times B_0\delta^2$) |
| **T2 — Certified 3D bulk-gap radius** | Odd gap $[0.829900, 1.158578]$; $\mu_{\mathrm{exact}}=0.586342$; **$|\rho| \le 0.361993$** at $z=1,\gamma=\delta=0$; $(-1,0)$ diffraction opens at $z=1.896168<2$ (Lorentz pole) |
| **T3 — Direct finite-`rho` 3D linewidths** | At `M=2` (25 harmonics), $\rho=0.08$: $\lambda=1.00013258738$ (vs `#4471` `1.00013257813`, diff `9.25e-9`), $t_0-t_*=2.35624\times 10^{-4}$, $A=0.0781848225$, $B_{\mathrm{rad}}=1.48007416\times 10^{-3}$, $v_y=0.1874802905$; curvatures (`M=1`): $A_2=+0.009333$, $B_{\mathrm{rad},2}=+0.0001800$, $v_{y,2}=-0.003072$ |
| **T4 — Localizer, Isobe & Bloch impedance** | Synthetic `(x,t)` localizer jumps `Ch=0 -> -1` across `x0=0` (`mu=0.000702` at seam, stable for $\kappa\in[0.04,0.25]$); continuum masking collapses $\mu_{\mathrm{coupled}}(5.0)=0.0323$ vs $\mu_{\mathrm{odd}}(5.0)=0.6798$; Isobe sign flip $+9/16 \to -2/7$; Foster $\partial_z Z_R > 0$ |
| **Audit, C++17 & tamper suite** | `15` dynamic `checked_by_calculation` entries (`2` flagged: `AUD-05` 11th-digit drift in `#4471`'s printed decimal, `AUD-14` conservative finite-volume CSB window) + `16` `manual_reading_only`; C++17 agrees to `1e-13` on `lam, A` and `7e-7` on `B_rad` at `rho=0.08`; `34/34` tamper tests rejected; `PYC_COUNT=0`, `LEAK_HITS=0` |

## Reproduction

Requires Python 3.13 with `sympy`, `python-flint`, `mpmath`, `numpy`, `scipy`, and `g++` (C++17). Optimization flags (`-O`, `-OO`, `PYTHONOPTIMIZE=1`) are refused with exit code `2`.

```bash
bash verify.sh
```

## License

Text and data: CC BY 4.0. Code: Apache-2.0. Zero third-party PDFs or TeX sources are redistributed in this repository.
