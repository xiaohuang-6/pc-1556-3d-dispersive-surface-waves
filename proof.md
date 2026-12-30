# PC-1556 Partial Result — Proofs & Certified Computations

**Problem:** [PC-1556 · Topological surface-wave criteria for three-dimensional lossy and dispersive photonic media](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1556)

**Scope:** This is a **partial result** building explicitly on accepted submissions `#3080` (Q. Qian, Grade C) and `#4471` (B. Chen, Grade B) and the primary literature listed below. It does **not** solve the general non-perturbative classification of surface waves across arbitrary causal dispersive 3D photonic media, material absorption poles, or diffraction thresholds.

## 0. Relation to Prior Work

- **`#3080` (Q. Qian, 2026, Grade C):** Established a local Fredholm winding counting outgoing poles by the operator argument principle (involving no bulk topological invariant) and solved an exact homogeneous-Lorentz-plus-sheet TE model with leading attenuation $-\mathrm{Im}\,\omega = \frac{2}{55}\gamma + \frac{3\sqrt{15}}{220}\delta^2 + O(\gamma^2 + \gamma\delta^2 + \delta^4)$. Theorem 1 independently re-derives both exact fractions via SymPy.
- **`#4471` (B. Chen, 2026, Grade B):** Established six-component frozen-probe Schur-complement reduction, single-cut relative index, sliding-cycle Chern difference (`c_R - c_L = +1`), complex-pole continuation under small loss and symmetry breaking, a full-torus `k=0` regularization addressing Feistl & Schulz-Baldes (`arXiv:2612.01223v1`, p. 47), and zero-modulation (`rho = 0`) slopes for a 3D reciprocal dispersive crystal pair. `PCR-4471` left explicitly open: (i) no quantitative perturbative radius in `(gamma, delta, rho)`, (ii) no direct computation of finite-modulation (`rho > 0`) outgoing linewidths `A(rho)`, `B_rad(rho)`, `v_y(rho)`, `Im k_y(rho)`, and (iii) unarchived `PC1556-harmonics.py` referenced by `independent/review-PC1556.md`.
- **Literature foundations:** Silva, Fernandes, Morgado & Silveirinha (`PRB 105, 155133`, 2022, `arXiv:1912.11271`, Eqs. (5)–(6), (11), Fig. 6); Cerjan & Loring (`arXiv:2411.03515v2`, Eq. (53) and Sec. II.D); Cerjan & Schulz-Baldes (`arXiv:2506.14174`, Eq. (2)); Jezequel, Bardarson & Grushin (`arXiv:2508.00214v3`); Xiong, Xing & Hu (`arXiv:2407.01296v1`); Isobe, Yoshida & Hatsugai (`arXiv:2310.12577v2`, Eqs. (1)–(3)); Tsukerman & Markel (`J. Opt. 27, 025103`, 2025, `doi:10.1088/2040-8986/ada6d5`); Christensen, Po, Joannopoulos & Soljačić (`PRX 12, 021066`, 2022, `arXiv:2106.10267v2`); Hwang et al. (`arXiv:2601.06293v1`); Feistl & Schulz-Baldes (`arXiv:2612.01223v1`, p. 47); Qiu & Zhang (`arXiv:2501.15531v2`); Bliokh et al. (`J. Opt. 25, 103001`, 2023, `arXiv:2301.05349`); Wang et al. (`arXiv:2404.05649`); Shipman & Welters (`arXiv:1307.1108`); Gontier (`arXiv:1908.01377`, `arXiv:2102.00275`).

---

## 1. Theorem 1 — Dispersive Lorentz Pencil, Certified Rouché Perturbative Box, and Non-Perturbative Pole Trajectory (`scripts/prove_theorem_1.py`)

Consider the dispersive reciprocal crystal pair of `#4471` with $\mu = I_3$, tangential periods $2\pi/10$, normal period $L = 3a_0$ ($a_0 = \pi/4$), $k = (1/2, 0)$, and dielectric tensor:
$$\varepsilon_j(x,y,w; z) = \bigl(1 + \rho g_j(s,y,w)\bigr) I_3 + \frac{3(e(s)-1)}{4 - z^2 - i\gamma z}\,\mathbf{e}_w\mathbf{e}_w^\top + \delta\,\mathbf{1}_{|x|<a_0}(\mathbf{e}_x\mathbf{e}_w^\top + \mathbf{e}_w\mathbf{e}_x^\top),$$
with $e(s) = 5/4$ on $[0, 2a_0)$, $e(s) = 17/4$ on $[2a_0, 3a_0)$, $s = x$ on $x < 0$, $s = x + tL$ on $x > 0$, $g_L = \cos(8s/3)\cos(10y)\cos(10w)$, and $g_R = 2\cos(8s/3)\sin(10y)\cos(10w)$.

### 1.1 Exact positivity, Foster monotonicity, and reststrahlen breakdown
SymPy proves for $B(z) = z\varepsilon(z,0;e)$:
$$\partial_z B(z) = 1 + \frac{3(e-1)(4+z^2)}{(4-z^2)^2} > 1 \quad (z \in \mathbb{R} \setminus \{\pm 2\}).$$
On $[0, 2)$, $\frac{d}{d(z^2)}\frac{4+z^2}{(4-z^2)^2} = \frac{12+z^2}{(4-z^2)^3} > 0$, so the minimum of $\partial_z B$ is achieved at $z = 0$: $19/16$ (low) and $55/16$ (high). At $z = 1$, $\partial_z B = 17/12$ (low) and $77/12$ (high). Exact zeros of $\varepsilon(z,0;e)$ lie at $z_{\mathrm{zero}}(e) = \sqrt{3e+1}$, i.e. $\sqrt{19}/2$ (low) and $\sqrt{55}/2$ (high), so Hypothesis 1 ($B > 0$) fails on the reststrahlen band $[2, \sqrt{55}/2]$. For real $z > 0$ and $\gamma > 0$, $\mathrm{Im}\,\varepsilon(z,\gamma) = \frac{3(e-1)\gamma z}{(4-z^2)^2 + \gamma^2 z^2} > 0$, with poles at $z_{\mathrm{pole}} = \pm\sqrt{4 - \gamma^2/4} - i\gamma/2$ (critically damped at $\gamma = 4$).

### 1.2 Exact zero-modulation slopes (`rho = 0`, `t = 2/3`)
SymPy independently verifies all exact closed-form integrals and slopes:
- Mode normalizations: $\int_{\mathrm{high}} u^2\,dx = \pi/3$, $\int_{\mathrm{low}} u^2\,dx = 2\pi/3$, $\int u^2\,dx = \pi$.
- Energy denominator $\mathcal{N} = 16\pi/3$, loss numerator $5\pi/12$, giving $A(0) = 5/64$, $v_y(0) = 3/16$, $A(0)/v_y(0) = 5/12$, structural slope $4L/\mathcal{N} = 9/16$.
- Radiative overlap $\int_{-a_0}^{a_0} u(x) e^{iqx}\,dx = 2i\frac{2q\cos(q a_0)}{4-q^2}$ ($q = \sqrt{3}/2$), giving $B_{\mathrm{rad}}(0) = \frac{3q\cos^2(q\pi/4)}{338\pi}$ and $B_{\mathrm{rad}}(0)/v_y(0) = \frac{8q\cos^2(q\pi/4)}{169\pi}$.

### 1.3 Higher-order Taylor expansion, rigorous `acb` Rouché box, and non-perturbative trajectory
Using 85-dps `mpmath` Cauchy contour integrals on the exact $4\times 4$ outgoing determinant $D(z, k_y; \gamma, \delta)$, we extract the 4th-order Taylor expansion $z(\gamma,\delta) = 1 + c_\gamma \gamma + c_{\gamma^2}\gamma^2 + c_{\delta^2}\delta^2 + c_{\gamma\delta^2}\gamma\delta^2 + c_{\delta^4}\delta^4 + \dots$. Using rigorous `python-flint 0.9.0` `acb` interval arithmetic with Taylor/scaling-and-squaring matrix exponentials over 128 overlapping boundary balls covering $|z - 1| = r_0 = 0.04$, we certify: (a) exact winding number $1$ of $D(z;0,0)$, and (b) $\sup_{|z-1|=r_0} |D(z;\gamma,\delta) - D(z;0,0)| / |D(z;0,0)| < 1$ on explicit subdivided rectangles in $(\gamma,\delta)$, proving existence and uniqueness of a single simple outgoing pole inside $|z-1| < 0.04$. We then continue $z(0,\delta)$ out to $\delta = 0.90$ and $z(\gamma,0)$ out to $\gamma = 0.50$.

| Quantity | Exact / Certified Value |
| --- | --- |
| Unperturbed slopes (`rho=0, t=2/3`) | $A(0) = 5/64 = 0.078125$, $B_{\mathrm{rad}}(0) = \frac{3q\cos^2(q\pi/4)}{338\pi} \approx 1.478919617393309\times 10^{-3}$, $v_y(0) = 3/16$, $\partial_t\lambda = 9/16$ |
| 4th-order Cauchy Taylor coefficients | $c_\gamma = -\frac{5}{64}i$, $c_{\gamma^2} = +0.00592041015625$ ($= 97/16384$), $c_{\gamma^3} = -6.971153427\times 10^{-4}i$, $c_{\delta^2} = +0.0444656034740 - 1.4789196173933\times 10^{-3}i$, $c_{\gamma\delta^2} = -5.10507035\times 10^{-4} - 1.156832346\times 10^{-2}i$, $c_{\delta^4} = +8.82543254\times 10^{-4} - 1.33709642\times 10^{-4}i$ (cross-radius agreement $\le 3.68\times 10^{-77}$) |
| Certified `acb` Rouché disk (`|z-1| = 0.04`, 640 arcs) | $\min|D_0| \ge 0.154570$, winding interval $[1.0, 1.0]$ |
| Certified joint Rouché box | $(\gamma,\delta)\in[0,0.08]\times[0,0.20]$: $\max |D-D_0|/|D_0| \le 0.348403 < 1$ |
| Certified pure-parameter intervals | $\gamma \in [0, 0.15]$ (ratio $\le 0.479700$); $\delta \in [0, 0.30]$ (ratio $\le 0.187143$) |
| Sampled 9×9 remainder bounds on $[0,0.08]\times[0,0.20]$ | Pure $\gamma$: $\le 0.005922\,\gamma^2$; pure $\delta$: $\le 0.000892\,\delta^4$; joint: $\le 0.005874\,(\gamma^2+\gamma\delta^2+\delta^4)$; $\mathrm{Im}\,z < 0$ everywhere away from $(0,0)$ |
| Non-perturbative `delta` continuation (`0 -> 0.90`) | Strictly $\mathrm{Im}\,z < 0$ throughout (no BIC); at $\delta = 0.90$, $z = 1.036278 - 0.00125223i$ ($1.04533\times B_0\delta^2$, residual $1.74\times 10^{-86}$) |
| Non-perturbative `gamma` continuation (`0 -> 0.50`) | Strictly $\mathrm{Im}\,z < 0$ throughout; at $\gamma = 0.50$, $z = 1.001491 - 0.0391499i$ ($1.00224\times A_0\gamma$, residual $2.14\times 10^{-86}$) |

---

## 2. Theorem 2 — Certified Bulk-Gap, Higher-Order Diffraction, and Symmetry Bounds (`scripts/prove_theorem_2.py`)

1. **Exact odd-sector band edges (`rho = 0`):** Roots of $\mathrm{tr}(T_H T_L(z)) = -2$ at 85-dps bracket the gap $[z_-^{\mathrm{odd}}, z_+^{\mathrm{odd}}]$ around $z = 1$ (where $\mathrm{tr} = -5/2$).
2. **Exact Schur-complement bound on higher diffraction orders `(m, l) != (0, 0)`:** At $z = 1, \gamma = 0, \delta = 0$, every higher tangential wavevector satisfies $|k_{m,l}| \ge 19/2$, so $|k|^2 \ge 361/4 = 90.25$. Decomposing $E_h = E_h^T + E_h^L$ via Fourier longitudinal projection $Q$, the pointwise tensor bounds $e_{\mathrm{lo}} = 1 - 2|\rho| \le \varepsilon_R \le 17/4 + 2|\rho| = e_{\mathrm{hi}}$ give $\|P\varepsilon_R Q\| \le (e_{\mathrm{hi}} - e_{\mathrm{lo}})/2 = c_\rho$ (Wielandt/Kantorovich inequality) and positive Schur complement $S_T \ge (361/4 - e_{\mathrm{hi}}) I_P$. Solving the $2\times 2$ block inverse yields an explicit certified norm bound on $\|(H_{hh} - V_{hh})^{-1}\|$. Because $g_j$ has zero $(0,0)$ tangential mean ($V_{00} \equiv 0$) and $\|g_R\|_{L^2(\mathbb{T}^2)} = 1$ ($\|g_L\|_{L^2(\mathbb{T}^2)} = 1/2$), the Schur perturbation on the odd $(0,0)$ component $E_w^{(0,0)}$ satisfies $\|V_{0h}(H_{hh}-V_{hh})^{-1}V_{h0}\| \le \rho^2 \|(H_{hh}-V_{hh})^{-1}\|$. Requiring this strictly below the exact odd-sector gap distance $\mu_{\mathrm{exact}} = \min|\sigma(H_{00}(\theta))| \approx 0.586342$ certifies a **closed-form finite 3D modulation gap radius** $|\rho| \le 0.361993$ (at $z=1, \gamma=\delta=0$, preserving the odd-sector gap and cycle index $c_R - c_L = +1$).
3. **Diffraction evanescence on the Rouché disk:** For $|z - 1| \le 0.04$ and $\gamma \in [0, 0.15]$, $\|SC\| < 1$ holds throughout the entire positive-background domain $2|\rho| + |\delta| < 1$. Note however that just below the Lorentz pole $z = 2$, diverging $\varepsilon_H(z)$ opens the $(-1,0)$ diffraction order even at $\rho = 0$.
4. **Exact evenness in `rho`:** SymPy verifies that both $w \to w + \pi/10$ and $y \to y + \pi/10$ send $g_{L,R} \to -g_{L,R}$ while preserving $e(s)$ and $\delta$, so every scalar spectral quantity ($\lambda(t,\rho)$, $t_*(\rho)$, $A(\rho)$, $B_{\mathrm{rad}}(\rho)$, $v_y(\rho)$, $\mathrm{Im}\,k_y(\rho)$) is strictly even in $\rho$.

| Quantity | Exact / Certified Value |
| --- | --- |
| Odd-sector gap (`rho = 0, ky = 1/2`) | $[z_-^{\mathrm{odd}}, z_+^{\mathrm{odd}}] = [0.829900326891508,\ 1.158577679335588]$ (width $0.328677$, relative width $33.06\%$; $\mathrm{tr}(T_H T_L(1)) = -5/2$; top of band 2 at $1.952380$) |
| Unmodulated odd-operator spectral gap $\mu_{\mathrm{exact}}$ | $\mu_- = -1.157387282951197$, $\mu_+ = +0.586341993983221 \implies \mu_{\mathrm{exact}} = 0.586341993983221$ (at $\theta = \pi$; PW convergence $N=60\to 100\to 140$: $0.58634210 \to 0.58634202 \to 0.58634200$) |
| Higher-order inverse norm bound ($\rho=0, z=1$) | $\|(H_{hh})^{-1}\| \le 1.031055$ |
| **Certified 3D modulation odd-gap radius** | **$|\rho| \le 0.3619930956$** (at $z=1, \gamma=\delta=0$, Schur bound $\le 0.586342$) |
| Higher-order diffraction norm $\|SC\|$ | $17/38 = 0.447368$ ($\rho=0, z=1$); $\le 0.495865$ ($\rho=0$, $|z-1|\le 0.04, \gamma\le 0.15$); $\le 0.594392$ ($\rho=0.3, \delta=0.3$) |
| Open even-channel phase separation ($z=1$) | $qL = 2.040524\,\mathrm{rad}$, separation $\min(2qL, 2\pi-2qL) = 2.202137\,\mathrm{rad}$ |
| Diffraction thresholds ($\rho=0$) | Fundamental open channel $z = 1/2$; $(-1,0)$ order opens in high layer at $z = 1.89616844 < 2$ (Lorentz pole!) and in low layer at $z = 9.54119851$ |

---

## 3. Theorem 3 — Full 3D Coupled-Harmonic Vector Maxwell Outgoing Solver at Finite `rho > 0` (`scripts/prove_theorem_3.py`)

We expand the 4 tangential fields $\Psi = (E_y, E_w, H_y, H_w)^\top$ in tangential Fourier harmonics $(m,l) \in [-M_y, M_y] \times [-M_w, M_w]$ with $k_y^{(m)} = k_y + 10m$, $k_w^{(l)} = 10l$, eliminating $E_x, H_x$ algebraically to obtain the exact $4N_h \times 4N_h$ system $\partial_x \Psi = i A(x)\Psi$:
- $E_x = E_0^{-1}\!\left(\frac{1}{z}(K_w H_y - K_y H_w) - \Delta E_w\right)$,
- $H_x = \frac{1}{z}(K_y E_w - K_w E_y)$,
satisfying exact $J_{\mathrm{Poy}}$-Hermiticity $(J_{\mathrm{Poy}} A)^\dagger = J_{\mathrm{Poy}} A$ for all real lossless $(z, k_y, \rho, \delta)$.

To eliminate exponential overflow of high-order evanescent modes at arbitrary $M$, we:
1. Integrate smooth $\cos(8s/3)$ sub-layers using the 4th-order commutator-free Gauss–Legendre exponential integrator (CF4, preserving exact $J_{\mathrm{Poy}}$-unitarity).
2. Convert each thin-slab propagator to a bounded holomorphic scattering matrix in the exact free-space wave basis $W_0$ and compose via Redheffer star products.
3. Solve the overflow-free generalized unit-cell Bloch eigenproblem $\begin{pmatrix}-S_{LL} & I \\ S_{RL} & 0\end{pmatrix} v = \lambda \begin{pmatrix}0 & S_{LR} \\ I & -S_{RR}\end{pmatrix} v$, selecting evanescent modes by $|\lambda| \gtrless 1$ and the single continued open even-sector wave by outward normal Poynting flux $S_x$.
4. Locate outgoing poles as zeros of the locally holomorphic smallest eigenvalue of $I - R_L^{(0)}(z) R_R^{(0)}(z)$.

Independent ISO C++17 verification (`cpp/crosscheck.cpp`) avoids any eigensolver entirely by solving the exact Riccati fixed-point equation $R = S_{LL} + S_{LR} R (I - S_{RR} R)^{-1} S_{RL}$ with explicit scalar Schur acceleration on the single propagating $(0,0)$ even mode (where $1 - S_{LR,ee} S_{RL,ee}$ stays bounded away from zero because $2qL \approx 4.081\,\mathrm{rad}$).

### 3.1 Directly computed finite-modulation (`rho > 0`) table (`M = 1`, 9 harmonics, `N_s = (8, 16)`)

| $\rho$ | $\lambda(t_0,\rho)$ | $t_0 - t_*(\rho)$ | $A(\rho, t_0)$ | $B_{\mathrm{rad}}(\rho, t_0)$ | $v_y(\rho, t_0)$ | Add. err. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 1.00000000000 | 0.0000000000 | 0.0781250000 | 1.47891987e-3 | 0.1875000000 | 1.45e-7 |
| 0.02 | 1.00000827695 | 0.0000147142 | 0.0781287332 | 1.47899157e-3 | 0.1874987710 | 1.53e-7 |
| 0.04 | 1.00003310748 | 0.0000588523 | 0.0781399330 | 1.47920793e-3 | 0.1874950835 | 1.57e-7 |
| 0.06 | 1.00007449062 | 0.0001324003 | 0.0781586004 | 1.47956812e-3 | 0.1874889358 | 1.40e-7 |
| 0.08 | 1.00013242479 | 0.0002353351 | 0.0781847371 | 1.48007269e-3 | 0.1874803252 | 1.37e-7 |
| 0.12 | 1.00029793655 | 0.0005292268 | 0.0782594277 | 1.48151477e-3 | 0.1874556988 | 1.47e-7 |
| 0.16 | 1.00052961713 | 0.0009401607 | 0.0783640304 | 1.48353713e-3 | 0.1874211600 | 1.46e-7 |
| 0.20 | 1.00082743053 | 0.0014676285 | 0.0784985812 | 1.48614288e-3 | 0.1873766473 | 1.48e-7 |

### 3.2 Harmonic-cutoff convergence (`M = 2`, 25 harmonics, `N_s = (6, 12)`) & comparison with `#4471`

| $\rho$ | $\lambda(t_0,\rho)$ | $t_0 - t_*(\rho)$ | $A(\rho, t_0)$ | $B_{\mathrm{rad}}(\rho, t_0)$ | $v_y(\rho, t_0)$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.04 | 1.00003311903 | 0.0000588728 | 0.0781399390 | 1.47920778e-3 | 0.1874950811 |
| 0.08 | 1.00013258738 | 0.0002356239 | 0.0781848225 | 1.48007416e-3 | 0.1874802905 |
| 0.12 | 1.00029874010 | 0.0005306526 | 0.0782598514 | 1.48152433e-3 | 0.1874555266 |
| 0.20 | 1.00083358272 | 0.0014785081 | 0.0785018345 | 1.48622516e-3 | 0.1873753224 |

- **Extracted quadratic-in-`rho^2` curvatures (`M=1`, exact even polynomial fit $f(\rho)=f_0+c_2\rho^2+c_4\rho^4$):**
  - $\lambda_2 = +0.02069244$, $t_2 = -0.03678622$, $A_2(t_0) = +0.00933285$, $B_{\mathrm{rad},2}(t_0) = +0.00018003$, $v_{y,2}(t_0) = -0.00307234$, $(\text{spatial abs})_2 = +0.0566025$, $(\text{spatial rad})_2 = +0.00108875$.
  - At the retreated cut $t = t_*(\rho)$ (fixed $\mathrm{Re}\,z = 1$): $A_2(t_*) = +0.00787783$, $B_{\mathrm{rad},2}(t_*) = +0.00006192$.
- **Comparison with unarchived `PC1556-harmonics` numbers in `#4471`'s `review-PC1556.md`:**
  - $\rho = 0.04$: $\lambda = 1.00003311903$ vs `1.00003311827` (diff `+7.59e-10`), $t_0-t_* = 5.88728\times 10^{-5}$ vs `5.88571e-5` (diff `+1.57e-8`).
  - $\rho = 0.08$: $\lambda = 1.00013258738$ vs `1.00013257813` (diff `+9.25e-9`), $t_0-t_* = 2.35624\times 10^{-4}$ vs `2.35550e-4` (diff `+7.37e-8`).
- **Checks & conservation:** $J_{\mathrm{Poy}}$ unitarity + $z=1.2$ Hermiticity err $= 6.74\times 10^{-13}$; no mode at $t=0$ ($\sigma_{\min} = 0.980265$); evenness $\rho = \pm 0.08$ max diff $= 0.00$; CF4 convergence at $\rho=0.08$: `1.000132471211` $\to$ `1.000132424785` $\to$ `1.000132421804` (`N_s = (4,8), (8,16), (12,24)`).
- **One-sided corner slope jump note:** Finite-difference values at $t_0 = 2/3$ confirm the negative sign at $\rho \ge 0.08$ (`M=2, rho=0.08`: $-3.83\times 10^{-8}$ vs `#4471` $O(\rho^2)$ leading $-5.76\times 10^{-8}$; `M=1, rho=0.20`: $-1.96\times 10^{-6}$ converging to $-1.97\times 10^{-6}$ as $\Delta t: 2\times 10^{-4}\to 5\times 10^{-5}$), while noting honestly that at $\rho = 0.04$ (`+3.00e-9`) secant/CF4 sub-layer asymmetry noise masks the tiny $O(\rho^2)$ jump.
- **Independent ISO C++17 cross-check (`cpp/crosscheck.cpp`, `-std=c++17 -O2 -Wall -Wextra -Werror`, zero eigensolver):**
  - `T1`: `det0 = 3.94e-16`, `A0_err = 8.97e-13`, `B0_err = 4.40e-10`, `vy0_err = 2.14e-11`, `R2 = -0.044465609`.
  - `T3 (M=1, rho=0.08)`: $\lambda = 1.0001324247853$ (Python: `1.00013242478529`, diff `< 1e-13`), $A = 0.078184737089878$ (diff `< 1e-13`), $B_{\mathrm{rad}} = 1.480071634241\times 10^{-3}$ (rel diff `7.1e-7`).
  - `T4`: $\partial_z Z_R(1, t=0.68) = 2.071117325628$ (Python: `2.071117325839`).

---

## 4. Theorem 4 — Spectral Localizer, Non-Hermitian Continuum Masking, Nonlinear Eigenvalue Monotonicity, and Foster Bloch Impedance (`scripts/prove_theorem_4.py`)

1. **Synthetic 2D `(x, t)` spectral localizer (`arXiv:2411.03515`, `arXiv:2506.14174`):** Applying the bounded spectral map $f(H) = H/\sqrt{H^2 + c^2}$ to the discretized sliding-crystal odd-sector operator and Fourier-transforming $t \mapsto n_t$ gives a bounded 2D Hermitian operator $H_{2D}$ whose even spectral localizer $L_\kappa(x_0, t_0)$ transitions in half-signature $\mathrm{Ch} = \frac{1}{2}\mathrm{Sig}(L_\kappa)$ across the interface (`c_L = 0` vs `|c_R| = 1`), matching Silva et al. (`arXiv:1912.11271`, Eq. (6)) and `#4471` Theorem 2. We also evaluate the conservative Cerjan–Schulz-Baldes (`arXiv:2506.14174`, Eq. (2)) sufficient window directly at finite volume.
2. **Non-Hermitian line-gap localizer in an incomplete gap:** Comparing the gapped odd-sector localizer $\mu_{\mathrm{odd}}(x_0)$ against the unprojected coupled two-sector localizer $\mu_{\mathrm{coupled}}(x_0)$ (with 2nd-order outgoing Robin BC on the radiating even sector) quantifies how the delocalized radiation continuum collapses $\mu_{\mathrm{coupled}}$ in the bulk (`x_0 = 5.0`), illustrating concretely why sector projection or radiation-aware localizers are needed without a complete bulk gap.
3. **Isobe–Yoshida–Hatsugai monotonicity (`arXiv:2310.12577`):** Replacing passive Lorentz $\varepsilon(z)$ ($\partial_z B > 0$) by an anomalous non-passive medium matching $\varepsilon(1)$ with $\partial_z B(1) < 0$ reverses the structural crossing slope from $+9/16$ to $-2/7$ and flips the Foster Bloch-impedance derivative sign.
4. **Tsukerman–Markel Bloch impedance (`doi:10.1088/2040-8986/ada6d5`):** Verified strict Foster monotonicity $\partial_z Z_R(z) > 0$ and $\partial_z Y_R(z) > 0$ across $[0.90, 1.10]$ at $t = 0.68$ in 85-dps precision.

| Diagnostic | Verified Value |
| --- | --- |
| Synthetic `(x, t)` localizer scan ($\kappa = 0.08$, $N_x = 35, N_t = 15$) | $x_0 = -1.5$: $\mathrm{Ch}=0, \mu=0.1142$; $x_0 = -0.75$: $\mathrm{Ch}=0, \mu=0.0574$; **$x_0 = 0.0$: $\mathrm{Ch}=0, \mu=0.000702$**; $x_0 = +0.75$: $\mathrm{Ch}=-1, \mu=0.0557$; $x_0 = +1.5$: $\mathrm{Ch}=-1, \mu=0.0544$ |
| $\kappa$-stability scan ($\kappa \in \{0.04, 0.08, 0.15, 0.25\}$) | $\mathrm{Ch}_L = 0$ and $\mathrm{Ch}_R = -1$ invariant across all four $\kappa$ values ($\mu_R = 0.0239 \to 0.1342$) |
| Cerjan–Schulz-Baldes (`2506.14174`, Eq. (2)) at $\rho_{\mathrm{ball}} = 2.0$ | Conservative window **not yet open** ($\kappa_{\mathrm{lo}}/\kappa_{\mathrm{hi}} = 56.41 > 1$ on right bulk; honestly flagged as `AUD-14`) |
| Non-Hermitian continuum masking ($\gamma=\delta=0$, $\kappa=0.25$) | $\mu_{\mathrm{odd}}(a_0) = 0.1968$, $\mu_{\mathrm{odd}}(5.0) = 0.6798$, **$\mu_{\mathrm{coupled}}(5.0) = 0.0323$** ($<5\%$ of odd bulk gap!) |
| Isobe–Yoshida–Hatsugai monotonicity reversal | Passive Lorentz ($\partial_z B > 0$): $\partial_t\lambda = +9/16 = +0.5625$; anomalous ($\partial_z B < 0$): $\partial_t\lambda = -2/7 = -0.285714$ |
| Tsukerman–Markel Foster impedance ($t = 0.68$) | $\partial_z Z_R > 0$ on $[0.90, 1.10]$ (`[3.103, 2.308, 2.071, 2.163, 2.812]`); $\partial_z Y_R > 0$ monotone increasing |

---

## 5. Honest Scope & Limitations

- The certified Rouché box in Theorem 1 applies strictly to $\rho = 0$ on $|z-1| \le 0.04$; extending interval-arithmetic Rouché enclosures directly to the infinite-dimensional modulated ($\rho > 0$) operator remains open.
- Theorem 2's closed-form radius $|\rho| \le 0.361993$ certifies the odd-sector gap at $z = 1, \gamma = \delta = 0$ (where $\varepsilon_R$ is real symmetric); extending it uniformly over $(\gamma, \delta, z)$ in a 4D box requires combining the non-Hermitian resolvent shift.
- Theorem 3 computes finite-$\rho$ outgoing linewidths via harmonic truncation ($M = 1, 2$, 9 and 25 harmonics) and CF4 sub-layer integration; truncation error is bounded empirically by $M=1 \to M=2$ and $N_s$ convergence rather than an a posteriori rigorous error bar.
- No experimental realization or general non-perturbative classification near material poles ($z = 2$), diffraction thresholds ($z = 1/2$ or $z_{\mathrm{diff},H}$), or non-Hermitian exceptional points is claimed.
