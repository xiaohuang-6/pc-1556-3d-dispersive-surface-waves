"""Theorem 3: Full 3D coupled-harmonic vector Maxwell Floquet + overflow-free
holomorphic Redheffer S-matrix outgoing-resonance solver for PC-1556 at FINITE
3D modulation rho > 0.

Directly computes:
  - lossless seam frequency lambda(t0=2/3, rho) and cut retreat t*(rho)
  - one-sided corner slope jump d_t^- lambda - d_t^+ lambda at t0=2/3
  - finite-rho temporal absorption slope A(rho) on the outgoing Floquet sheet
  - finite-rho radiative linewidth slope B_rad(rho) on the outgoing Floquet sheet
  - combined (gamma, delta) = (h^2, h) additivity check at rho > 0
  - finite-rho energy velocity v_y(rho) and spatial attenuation Im k_y(rho)
  - quadratic curvature coefficients A2, B_rad2, vy2, lambda2, t2 & O(rho^4) scaling
  - harmonic-cutoff convergence (M = 0, 1, 2; plus optional M = 3 check) and CF4
    sub-layer convergence (N_s) plus J_Poy-unitarity conservation law check.

Note: Uses only standard NumPy/SciPy + exact CF4 commutator-free exponential
integrator + overflow-free Redheffer star products and generalized Bloch eigenproblem.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _guard  # noqa: E402,F401

import numpy as np
from scipy.linalg import eig, expm, inv, svd

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "results_t3.json"

A0 = math.pi / 4.0
L_PER = 3.0 * A0
K_TAN = 10.0
KY0 = 0.5
# CF4 (4th-order commutator-free Gauss-Legendre exponential integrator) weights
SQRT3 = math.sqrt(3.0)
CF4_A1 = (3.0 - 2.0 * SQRT3) / 12.0
CF4_A2 = (3.0 + 2.0 * SQRT3) / 12.0
CF4_X1 = 0.5 - 1.0 / (2.0 * SQRT3)
CF4_X2 = 0.5 + 1.0 / (2.0 * SQRT3)


def eps_lorentz(z: complex, e_val: float, gamma: float) -> complex:
    return 1.0 + 3.0 * (e_val - 1.0) / (4.0 - z * z - 1j * gamma * z)


def make_harmonics(M_y: int, M_w: int) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int]]:
    pairs = [(m, l) for m in range(-M_y, M_y + 1) for l in range(-M_w, M_w + 1)]
    ms = np.array([p[0] for p in pairs], dtype=int)
    ls = np.array([p[1] for p in pairs], dtype=int)
    idx = {p: i for i, p in enumerate(pairs)}
    return ms, ls, idx


def build_g_matrix(ms: np.ndarray, ls: np.ndarray, idx: dict[tuple[int, int], int], side: str) -> np.ndarray:
    """Tangential Fourier Toeplitz matrix for g_tan(y, w):
    left:  cos(10y)*cos(10w) = (1/4) sum_{sm,sl=+-1} exp(i*(10*sm*y + 10*sl*w))
    right: 2*sin(10y)*cos(10w) = (1/(2i)) sum_{sm,sl=+-1} sm * exp(i*(10*sm*y + 10*sl*w))
    """
    N = len(ms)
    G = np.zeros((N, N), dtype=np.complex128)
    for j in range(N):
        mj, lj = int(ms[j]), int(ls[j])
        for sm in (-1, 1):
            for sl in (-1, 1):
                i = idx.get((mj + sm, lj + sl))
                if i is not None:
                    if side == "L":
                        G[i, j] += 0.25
                    else:
                        G[i, j] += sm / (2.0j)
    return G


class Maxwell3DSolver:
    """Exact coupled-harmonic 3D vector Maxwell solver in (E_y, E_w, H_y, H_w) with
    overflow-free Redheffer S-matrices and generalized Bloch eigendecomposition.
    """

    def __init__(self, M_y: int, M_w: int, N_s_high: int = 8, N_s_low: int = 16):
        self.M_y = M_y
        self.M_w = M_w
        self.N_s_high = N_s_high
        self.N_s_low = N_s_low
        self.ms, self.ls, self.idx = make_harmonics(M_y, M_w)
        self.N = len(self.ms)
        self.GL = build_g_matrix(self.ms, self.ls, self.idx, "L")
        self.GR = build_g_matrix(self.ms, self.ls, self.idx, "R")
        # Check Hermiticity of tangential convolution matrices!
        assert np.max(np.abs(self.GL - self.GL.conj().T)) < 1e-15
        assert np.max(np.abs(self.GR - self.GR.conj().T)) < 1e-15
        # J_Poy for conservation checks
        N = self.N
        I = np.eye(N, dtype=np.complex128)
        Z = np.zeros((N, N), dtype=np.complex128)
        self.J_poy = np.block([
            [Z, Z, Z, I],
            [Z, Z, -I, Z],
            [Z, -I, Z, Z],
            [I, Z, Z, Z],
        ])

    def build_A(self, z: complex, ky_vec: np.ndarray, kw_vec: np.ndarray,
                e_val: float, gamma: float, rho: float, g_cos: float,
                G_mat: np.ndarray, delta: float) -> np.ndarray:
        """Exact 4N x 4N matrix A in d_x Psi = i A Psi for Psi=(E_y, E_w, H_y, H_w)."""
        N = self.N
        I = np.eye(N, dtype=np.complex128)
        E0 = I + (rho * g_cos) * G_mat
        # Use exact inverse of E0 (well-conditioned Hermitian positive for 2|rho|<1)
        E0_inv = inv(E0)
        chi = eps_lorentz(z, e_val, gamma) - 1.0
        Ew = E0 + chi * I
        inv_z = 1.0 / z
        # Helper diagonal multiplications
        Ky = ky_vec[:, None]
        Kw = kw_vec[:, None]
        Ky_r = ky_vec[None, :]
        Kw_r = kw_vec[None, :]

        # Row 1: d_x E_y = i [ -d Ky E0^-1 E_w + (1/z) Ky E0^-1 Kw H_y + (z I - (1/z) Ky E0^-1 Ky) H_w ]
        A11 = np.zeros((N, N), dtype=np.complex128)
        A12 = (-delta) * (Ky * E0_inv)
        A13 = inv_z * (Ky * E0_inv * Kw_r)
        A14 = z * I - inv_z * (Ky * E0_inv * Ky_r)

        # Row 2: d_x E_w = i [ -d Kw E0^-1 E_w + ((1/z) Kw E0^-1 Kw - z I) H_y - (1/z) Kw E0^-1 Ky H_w ]
        A21 = np.zeros((N, N), dtype=np.complex128)
        A22 = (-delta) * (Kw * E0_inv)
        A23 = inv_z * (Kw * E0_inv * Kw_r) - z * I
        A24 = -inv_z * (Kw * E0_inv * Ky_r)

        # Row 3: d_x H_y = i [ -(1/z) Ky Kw E_y + ((1/z) Ky^2 - z (Ew - d^2 E0^-1)) E_w - d E0^-1 Kw H_y + d E0^-1 Ky H_w ]
        A31 = -inv_z * np.diag(ky_vec * kw_vec)
        A32 = inv_z * np.diag(ky_vec * ky_vec) - z * (Ew - (delta * delta) * E0_inv)
        A33 = (-delta) * (E0_inv * Kw_r)
        A34 = delta * (E0_inv * Ky_r)

        # Row 4: d_x H_w = i [ (z E0 - (1/z) Kw^2) E_y + (1/z) Kw Ky E_w ]
        A41 = z * E0 - inv_z * np.diag(kw_vec * kw_vec)
        A42 = inv_z * np.diag(kw_vec * ky_vec)
        A43 = np.zeros((N, N), dtype=np.complex128)
        A44 = np.zeros((N, N), dtype=np.complex128)

        return np.block([
            [A11, A12, A13, A14],
            [A21, A22, A23, A24],
            [A31, A32, A33, A34],
            [A41, A42, A43, A44],
        ])

    def vacuum_basis(self, z: complex, ky_vec: np.ndarray, kw_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact free-space wave-basis matrix W0 and its inverse W0_inv."""
        N = self.N
        kz2 = z * z - ky_vec * ky_vec - kw_vec * kw_vec
        kz = np.sqrt(kz2)
        # Branch: for open order (|ky| < Re(z), |kw|=0), force Re(kz) > 0;
        # for closed orders, force Im(kz) > 0 (or Re(kz) > 0 if real).
        for j in range(N):
            if abs(ky_vec[j].real) < abs(z.real) and abs(kw_vec[j]) < 1e-12:
                if kz[j].real < 0 or (kz[j].real == 0 and kz[j].imag < 0):
                    kz[j] = -kz[j]
            else:
                if kz[j].imag < 0 or (kz[j].imag == 0 and kz[j].real < 0):
                    kz[j] = -kz[j]

        # Build Y_plus and Y_plus_inv (block diagonal 2x2 per harmonic)
        Y = np.zeros((2 * N, 2 * N), dtype=np.complex128)
        Yinv = np.zeros((2 * N, 2 * N), dtype=np.complex128)
        for j in range(N):
            kyj, kwj, kzj = ky_vec[j], kw_vec[j], kz[j]
            # Y = (1/(z*kz)) [[-ky*kw, ky^2 - z^2], [z^2 - kw^2, ky*kw]]
            f = 1.0 / (z * kzj)
            Y[j, j] = f * (-kyj * kwj)
            Y[j, N + j] = f * (kyj * kyj - z * z)
            Y[N + j, j] = f * (z * z - kwj * kwj)
            Y[N + j, N + j] = f * (kyj * kwj)
            # Yinv = (1/(z*kz)) [[ky*kw, z^2 - ky^2], [kw^2 - z^2, -ky*kw]]
            Yinv[j, j] = f * (kyj * kwj)
            Yinv[j, N + j] = f * (z * z - kyj * kyj)
            Yinv[N + j, j] = f * (kwj * kwj - z * z)
            Yinv[N + j, N + j] = f * (-kyj * kwj)

        I2 = np.eye(2 * N, dtype=np.complex128)
        W0 = np.block([[I2, I2], [Y, -Y]])
        W0_inv = 0.5 * np.block([[I2, Yinv], [I2, -Yinv]])
        return W0, W0_inv

    def transfer_to_smat(self, U: np.ndarray, W0: np.ndarray, W0_inv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert single thin-slab propagator U to holomorphic S-matrix (SLL, SLR, SRL, SRR)."""
        m = 2 * self.N
        M = W0_inv @ U @ W0
        M11, M12 = M[:m, :m], M[:m, m:]
        M21, M22 = M[m:, :m], M[m:, m:]
        SLR = inv(M22)
        SLL = -SLR @ M21
        SRR = M12 @ SLR
        SRL = M11 + M12 @ SLL
        return SLL, SLR, SRL, SRR

    @staticmethod
    def star(A: tuple[np.ndarray, ...], B: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
        """Redheffer star product A * B (A on left, B on right)."""
        ALL, ALR, ARL, ARR = A
        BLL, BLR, BRL, BRR = B
        m = ALL.shape[0]
        I = np.eye(m, dtype=np.complex128)
        D1 = inv(I - BLL @ ARR)
        D2 = inv(I - ARR @ BLL)
        SLL = ALL + ALR @ D1 @ BLL @ ARL
        SLR = ALR @ D1 @ BLR
        SRL = BRL @ D2 @ ARL
        SRR = BRR + BRL @ D2 @ ARR @ BLR
        return (SLL, SLR, SRL, SRR)

    def propagate_segment_smat(self, x0: float, x1: float, s_offset: float,
                               z: complex, ky_vec: np.ndarray, kw_vec: np.ndarray,
                               e_val: float, gamma: float, rho: float,
                               G_mat: np.ndarray, delta: float, n_sub: int,
                               W0: np.ndarray, W0_inv: np.ndarray) -> tuple[np.ndarray, ...]:
        """Integrate [x0, x1] using 4th-order CF4 sub-slabs + Redheffer star products.
        Exact piecewise smooth segment where e(s) is constant (= e_val).
        """
        m = 2 * self.N
        if n_sub <= 0 or x1 <= x0:
            I = np.eye(m, dtype=np.complex128)
            Z = np.zeros((m, m), dtype=np.complex128)
            return (Z, I, I, Z)
        if abs(rho) < 1e-18:
            # Exact constant-slice propagator (still subdivide if high-order k_max*dx > 3 for overflow safety)
            dx_total = x1 - x0
            n_safe = max(1, int(math.ceil(dx_total * max(float(np.max(np.abs(ky_vec))), float(np.max(np.abs(kw_vec))), 1.0) / 3.0)))
            dx = dx_total / n_safe
            A_const = self.build_A(z, ky_vec, kw_vec, e_val, gamma, 0.0, 0.0, G_mat, delta)
            U_step = expm((1j * dx) * A_const)
            S_step = self.transfer_to_smat(U_step, W0, W0_inv)
            S_acc = S_step
            for _ in range(1, n_safe):
                S_acc = self.star(S_acc, S_step)
            return S_acc

        dx = (x1 - x0) / n_sub
        S_acc = None
        for k in range(n_sub):
            xa = x0 + k * dx
            g1 = math.cos((8.0 / 3.0) * (xa + CF4_X1 * dx + s_offset))
            g2 = math.cos((8.0 / 3.0) * (xa + CF4_X2 * dx + s_offset))
            A1 = self.build_A(z, ky_vec, kw_vec, e_val, gamma, rho, g1, G_mat, delta)
            A2 = self.build_A(z, ky_vec, kw_vec, e_val, gamma, rho, g2, G_mat, delta)
            U1 = expm((1j * dx) * (CF4_A2 * A1 + CF4_A1 * A2))
            U2 = expm((1j * dx) * (CF4_A1 * A1 + CF4_A2 * A2))
            # CF4 step: U_step = U2 @ U1 (check order: first exp(a1 A1 + a2 A2), then exp(a2 A1 + a1 A2))
            S1 = self.transfer_to_smat(U1, W0, W0_inv)
            S2 = self.transfer_to_smat(U2, W0, W0_inv)
            S_step = self.star(S1, S2)
            S_acc = S_step if S_acc is None else self.star(S_acc, S_step)
        assert S_acc is not None
        return S_acc

    def cell_smat(self, side: str, z: complex, ky_vec: np.ndarray, kw_vec: np.ndarray,
                  gamma: float, rho: float, W0: np.ndarray, W0_inv: np.ndarray) -> tuple[np.ndarray, ...]:
        """Exact unit-cell S-matrix starting at the low/high seam s=0:
        [0, 2*a0] (low e=5/4) followed by [2*a0, 3*a0] (high e=17/4).
        """
        G = self.GL if side == "L" else self.GR
        S_low = self.propagate_segment_smat(0.0, 2.0 * A0, 0.0, z, ky_vec, kw_vec,
                                            1.25, gamma, rho, G, 0.0, self.N_s_low, W0, W0_inv)
        S_high = self.propagate_segment_smat(2.0 * A0, 3.0 * A0, 0.0, z, ky_vec, kw_vec,
                                             4.25, gamma, rho, G, 0.0, self.N_s_high, W0, W0_inv)
        return self.star(S_low, S_high)

    def bloch_reflections(self, S_cell: tuple[np.ndarray, ...], W0: np.ndarray,
                          is_lossless_real: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
        """From unit-cell S-matrix on [0, L] (ending at s=0 mod L), solve overflow-free
        generalized Bloch eigenproblem to obtain exact holomorphic reflection matrices
        R_L (at x = -a0 -> wait: caller shifts cell start!) and R_R.
        Here S_cell is shifted so its left & right boundaries sit at the cell start s_start.
        Returns (R_left_at_start, R_right_at_start, info).
        """
        SLL, SLR, SRL, SRR = S_cell
        m = SLL.shape[0]
        I = np.eye(m, dtype=np.complex128)
        Z = np.zeros((m, m), dtype=np.complex128)
        A_bl = np.block([[-SLL, I], [SRL, Z]])
        B_bl = np.block([[Z, SLR], [I, -SRR]])
        evals, evecs = eig(A_bl, B_bl)

        # Classify the 2m right-outgoing modes and 2m left-outgoing modes.
        # For a propagating mode (|lam| ~ 1), use exact Poynting flux (real z) or
        # the sign of log|lam| shifted slightly into Im(z) > 0 — or equivalently for
        # our crystal where the single propagating mode is even-sector with q ~ sqrt(3)/2,
        # flux S_x = Re(v^dagger W0^dagger J_Poy W0 v) > 0 selects right-going!
        JW = W0.conj().T @ self.J_poy @ W0
        fluxes = np.array([float(np.real(evecs[:, k].conj().T @ JW @ evecs[:, k])) for k in range(2 * m)])
        abs_lam = np.abs(evals)

        # Score each mode as right-outgoing:
        #   evanescent right-decaying: |lam| < 0.999
        #   evanescent left-decaying:  |lam| > 1.001
        #   propagating (or weakly damped near unit circle, 0.9 < |lam| < 1.1):
        #   use Poynting flux > 0 (verified consistent with Im(z) -> +0 continuation)!
        right_idx = []
        left_idx = []
        n_near = 0
        for k in range(2 * m):
            al = abs_lam[k]
            if not np.isfinite(al):
                # |lam| = inf => strictly left-decaying
                left_idx.append(k)
            elif al < 0.98:
                right_idx.append(k)
            elif al > 1.02:
                left_idx.append(k)
            else:
                n_near += 1
                if fluxes[k] > 0.0:
                    right_idx.append(k)
                else:
                    left_idx.append(k)
        # Fallback if borderline evanescent mode got misclassified by flux sign
        if len(right_idx) != m or len(left_idx) != m:
            # Sort strictly by: propagating near |lam|=1 split by flux, then rest by |lam|
            near = [k for k in range(2 * m) if np.isfinite(abs_lam[k]) and 0.95 <= abs_lam[k] <= 1.05]
            # Pick the 2 modes with largest |flux| in near (actually 1 right-going, 1 left-going)
            far_r = [k for k in range(2 * m) if np.isfinite(abs_lam[k]) and abs_lam[k] < 0.95]
            far_l = [k for k in range(2 * m) if (not np.isfinite(abs_lam[k])) or abs_lam[k] > 1.05]
            near_sorted = sorted(near, key=lambda k: fluxes[k])
            need_l = m - len(far_l)
            left_idx = far_l + near_sorted[:need_l]
            right_idx = far_r + near_sorted[need_l:]
        assert len(right_idx) == m and len(left_idx) == m, f"Split error: {len(right_idx)} vs {len(left_idx)}"

        VR = evecs[:, right_idx]
        VL = evecs[:, left_idx]
        # R_R maps a^+ -> a^- : a^- = V_R^- (V_R^+)^{-1} a^+
        RR = VR[m:, :] @ inv(VR[:m, :])
        # R_L maps a^- -> a^+ : a^+ = V_L^+ (V_L^-)^{-1} a^-
        RL = VL[:m, :] @ inv(VL[m:, :])

        # Extract the two propagating multipliers for diagnostic logging
        prop_eigs = sorted([complex(evals[k]) for k in range(2 * m)
                            if np.isfinite(abs_lam[k]) and 0.95 < abs_lam[k] < 1.05],
                           key=lambda c: c.imag)
        return RL, RR, {
            "n_near_unit_circle": n_near,
            "prop_eigs_re_im": [[c.real, c.imag, abs(c)] for c in prop_eigs],
            "min_dist_evan_from_1": float(min(abs(al - 1.0) for k, al in enumerate(abs_lam)
                                              if np.isfinite(al) and not (0.95 < al < 1.05))) if (2 * m > n_near) else 1.0,
        }

    def dispersion_matrix(self, z: complex, ky: complex, t: float, gamma: float,
                          delta: float, rho: float) -> tuple[np.ndarray, dict]:
        """Compute I - R_L^(0) R_R^(0) at x = 0 for arbitrary (z, ky, t, gamma, delta, rho).

        Left exterior (x <= -a0): exact periodic crystal starting at s_L = -a0 mod L = 2*a0
        (so the cell from x=-a0 goes [high: a0] then [low: 2*a0]!).
        Wait: even cleaner! Evaluate the periodic crystals at s = 0 (mod L):
        - Left crystal fills x <= -3*a0 (ending at s=0), so [-3a0, -a0] is low (2a0), [-a0, 0] is high (a0).
        - Right crystal fills x >= x_start where x_start + t*L = L (mod L)!
          For t near 2/3 (e.g. 0.5 < t < 1.0), x_start = (1 - t)*L in (0, 1.5*a0):
            - on [0, x_start]: s = x + t*L in [t*L, L) = HIGH (e=17/4)!
            - on [x_start, x_start + L]: [low 2a0] then [high a0]!
          And delta is active on [-a0, a0]! So split the coupling region cleanly at the breakpoints
          sorted({-a0, 0, a0, x_start})!
        """
        ky_vec = ky + K_TAN * self.ms.astype(np.complex128)
        kw_vec = K_TAN * self.ls.astype(np.complex128)
        W0, W0_inv = self.vacuum_basis(z, ky_vec, kw_vec)

        # Unit cell [0, L] starting at s=0 (low 2a0 then high a0) for L and R
        S_cell_L = self.cell_smat("L", z, ky_vec, kw_vec, gamma, rho, W0, W0_inv)
        S_cell_R = self.cell_smat("R", z, ky_vec, kw_vec, gamma, rho, W0, W0_inv)
        RL_s0, _, info_L = self.bloch_reflections(S_cell_L, W0)
        _, RR_s0, info_R = self.bloch_reflections(S_cell_R, W0)

        m = 2 * self.N
        Z = np.zeros((m, m), dtype=np.complex128)
        I = np.eye(m, dtype=np.complex128)

        # Propagate Left reflection from x = -3*a0 (s_L = 0) to x = 0:
        #   [-3*a0, -a0]: low (e=5/4), delta=0
        #   [-a0, 0]:     high (e=17/4), delta=delta
        S_L_low = self.propagate_segment_smat(-3.0 * A0, -A0, 0.0, z, ky_vec, kw_vec,
                                              1.25, gamma, rho, self.GL, 0.0, self.N_s_low, W0, W0_inv)
        S_L_hi = self.propagate_segment_smat(-A0, 0.0, 0.0, z, ky_vec, kw_vec,
                                             4.25, gamma, rho, self.GL, delta, self.N_s_high, W0, W0_inv)
        S_L_pad = self.star(S_L_low, S_L_hi)
        # Apply left reflection RL_s0 on the left port of S_L_pad
        S_L_tot = self.star((Z, I, I, RL_s0), S_L_pad)
        RL_0 = S_L_tot[3]  # SRR

        # Propagate Right reflection from x = x_start (where s_R = x_start + t*L = L ≡ 0) back to x = 0.
        t_mod = t % 1.0
        x_start = ((1.0 - t_mod) % 1.0) * L_PER
        # Make sure x_start >= a0 if delta != 0? If x_start < a0, add one full period L_PER so x_end >= a0!
        x_end_R = x_start if x_start >= A0 - 1e-14 else x_start + L_PER
        pts = [0.0, x_end_R]
        if abs(delta) > 0.0:
            pts.append(A0)
        # Add all e(s) discontinuities in (0, x_end_R)
        s0 = t_mod * L_PER
        for k_per in range(0, 3):
            for s_jump in (0.0, 2.0 * A0):
                xb = s_jump + k_per * L_PER - s0
                if 1e-13 < xb < x_end_R - 1e-13:
                    pts.append(xb)
        pts = sorted(pts)
        clean_pts = [pts[0]]
        for p in pts[1:]:
            if p - clean_pts[-1] > 1e-13:
                clean_pts.append(p)

        S_R_pad = (Z, I, I, Z)
        for xa, xb in zip(clean_pts[:-1], clean_pts[1:]):
            xm = 0.5 * (xa + xb)
            sm = (xm + s0) % L_PER
            e_seg = 1.25 if sm < 2.0 * A0 else 4.25
            d_seg = delta if xm < A0 else 0.0
            n_sub = max(2, int(round((self.N_s_high if e_seg > 2.0 else self.N_s_low) * (xb - xa) / (A0 if e_seg > 2.0 else 2.0 * A0))))
            S_seg = self.propagate_segment_smat(xa, xb, s0, z, ky_vec, kw_vec,
                                                e_seg, gamma, rho, self.GR, d_seg, n_sub, W0, W0_inv)
            S_R_pad = self.star(S_R_pad, S_seg)
        # Close right port with RR_s0 (at s_R = 0 mod L)
        S_R_tot = self.star(S_R_pad, (RR_s0, I, I, Z))
        RR_0 = S_R_tot[0]  # SLL

        M_disp = I - RL_0 @ RR_0
        return M_disp, {"info_L": info_L, "info_R": info_R}

    def min_eig_val(self, z: complex, ky: complex, t: float, gamma: float, delta: float, rho: float) -> complex:
        """Locally holomorphic scalar dispersion function: eigenvalue of (I - RL RR) smallest in magnitude."""
        M, _ = self.dispersion_matrix(z, ky, t, gamma, delta, rho)
        ev = np.linalg.eigvals(M)
        k = int(np.argmin(np.abs(ev)))
        return complex(ev[k])

    def solve_z(self, z_init: complex, ky: complex, t: float, gamma: float,
                delta: float, rho: float, tol: float = 1e-13, max_it: int = 30) -> tuple[complex, float]:
        """Secant method on locally holomorphic smallest eigenvalue of I - RL RR."""
        z0 = z_init
        f0 = self.min_eig_val(z0, ky, t, gamma, delta, rho)
        if abs(f0) < tol:
            M, _ = self.dispersion_matrix(z0, ky, t, gamma, delta, rho)
            return z0, float(np.min(svd(M, compute_uv=False)))
        z1 = z0 + 1e-5 * (1.0 + 0.3j) if abs(delta) + abs(gamma) > 0 else z0 + 1e-5
        f1 = self.min_eig_val(z1, ky, t, gamma, delta, rho)
        for _ in range(max_it):
            denom = f1 - f0
            if abs(denom) == 0.0:
                break
            step = f1 * (z1 - z0) / denom
            if abs(step) > 0.05:
                step *= 0.05 / abs(step)
            z2 = z1 - step
            f2 = self.min_eig_val(z2, ky, t, gamma, delta, rho)
            z0, f0, z1, f1 = z1, f1, z2, f2
            if abs(step) < tol and abs(f1) < 1e-11:
                break
        M, _ = self.dispersion_matrix(z1, ky, t, gamma, delta, rho)
        smin = float(np.min(svd(M, compute_uv=False)))
        return z1, smin

    def solve_t_real(self, t_init: float, z: float, rho: float, tol: float = 1e-13) -> tuple[float, float]:
        """Solve for cut position t*(rho) where real mode sits at frequency z.
        For lossless real z, 1 - RL*RR moves along the unit circle tangent (primarily imaginary
        near the root), so project the locally holomorphic eigenvalue onto the secant tangent!
        """
        t0, t1 = t_init, t_init - 1e-5
        e0 = self.min_eig_val(z, KY0, t0, 0.0, 0.0, rho)
        e1 = self.min_eig_val(z, KY0, t1, 0.0, 0.0, rho)
        tang = e1 - e0
        if abs(tang) == 0.0:
            return t0, float(np.min(svd(self.dispersion_matrix(z, KY0, t0, 0.0, 0.0, rho)[0], compute_uv=False)))
        tang /= abs(tang)
        f0 = float(np.real(e0 / tang))
        f1 = float(np.real(e1 / tang))
        for _ in range(25):
            if abs(f1 - f0) == 0.0:
                break
            dt = f1 * (t1 - t0) / (f1 - f0)
            if abs(dt) > 0.01:
                dt *= 0.01 / abs(dt)
            t2 = t1 - dt
            f2 = float(np.real(self.min_eig_val(z, KY0, t2, 0.0, 0.0, rho) / tang))
            t0, f0, t1, f1 = t1, f1, t2, f2
            if abs(dt) < tol and abs(f1) < 1e-12:
                break
        M, _ = self.dispersion_matrix(z, KY0, t1, 0.0, 0.0, rho)
        return t1, float(np.min(svd(M, compute_uv=False)))

    def solve_ky(self, ky_init: complex, z: float, t: float, gamma: float,
                 delta: float, rho: float, tol: float = 1e-13) -> tuple[complex, float]:
        """Secant solver for complex tangential wave number ky at fixed real frequency z."""
        k0 = ky_init
        f0 = self.min_eig_val(z, k0, t, gamma, delta, rho)
        k1 = k0 + 1e-5 * (1.0 + 0.3j) if abs(delta) + abs(gamma) > 0 else k0 + 1e-5
        f1 = self.min_eig_val(z, k1, t, gamma, delta, rho)
        for _ in range(30):
            if abs(f1 - f0) == 0.0:
                break
            dk = f1 * (k1 - k0) / (f1 - f0)
            if abs(dk) > 0.02:
                dk *= 0.02 / abs(dk)
            k2 = k1 - dk
            f2 = self.min_eig_val(z, k2, t, gamma, delta, rho)
            k0, f0, k1, f1 = k1, f1, k2, f2
            if abs(dk) < tol and abs(f1) < 1e-11:
                break
        M, _ = self.dispersion_matrix(z, k1, t, gamma, delta, rho)
        return k1, float(np.min(svd(M, compute_uv=False)))

    def check_j_unitarity(self, rho: float) -> float:
        """Conservation check: verify U^dagger J_Poy U = J_Poy for a lossless modulated slab."""
        ky_vec = KY0 + K_TAN * self.ms.astype(np.complex128)
        kw_vec = K_TAN * self.ls.astype(np.complex128)
        dx = A0 / self.N_s_high
        g1 = math.cos((8.0 / 3.0) * (CF4_X1 * dx))
        g2 = math.cos((8.0 / 3.0) * (CF4_X2 * dx))
        # Verify J_Poy * A Hermiticity at off-unit z=1.2 with nonzero rho & delta (caught stray 1/z bug!)
        A_chk = self.build_A(1.2, ky_vec, kw_vec, 4.25, 0.0, rho, g1, self.GR, 0.1)
        JA_chk = self.J_poy @ A_chk
        herm_err = float(np.max(np.abs(JA_chk - JA_chk.conj().T)))
        assert herm_err < 1e-13, f"J_Poy*A not Hermitian at z=1.2: {herm_err}"
        A1 = self.build_A(1.0, ky_vec, kw_vec, 4.25, 0.0, rho, g1, self.GR, 0.1)
        A2 = self.build_A(1.0, ky_vec, kw_vec, 4.25, 0.0, rho, g2, self.GR, 0.1)
        U1 = expm((1j * dx) * (CF4_A2 * A1 + CF4_A1 * A2))
        U2 = expm((1j * dx) * (CF4_A1 * A1 + CF4_A2 * A2))
        U = U2 @ U1
        err = np.max(np.abs(U.conj().T @ self.J_poy @ U - self.J_poy)) / np.max(np.abs(self.J_poy))
        return float(err)


def measure_point(solver: Maxwell3DSolver, rho: float, h_loss: float = 1e-4, h_rad: float = 1e-3,
                  measure_corner: bool = False, measure_spatial: bool = True) -> dict:
    """Measure all physical observables at fixed finite 3D modulation rho!"""
    t0 = 2.0 / 3.0
    # 1. Seam frequency lambda(t0, rho)
    z_seam, sv_seam = solver.solve_z(1.0 + 0.0207 * rho * rho, KY0, t0, 0.0, 0.0, rho)
    assert abs(z_seam.imag) < 1e-11 and sv_seam < 1e-10, f"Seam fail rho={rho}: {z_seam}, sv={sv_seam}"

    # 2. Cut retreat t*(rho) where real mode sits at z = 1.0
    t_star, sv_t = solver.solve_t_real(t0 - 0.0368 * rho * rho, 1.0, rho)
    assert sv_t < 1e-10, f"t* fail rho={rho}: {t_star}, sv={sv_t}"

    # 3. Finite-rho temporal absorption slope A(rho) at t = t0 (and also check at t = t_star!)
    z_abs, sv_abs = solver.solve_z(z_seam.real - 1j * 0.078125 * h_loss, KY0, t0, h_loss, 0.0, rho)
    assert sv_abs < 1e-10 and z_abs.imag < 0
    A_rho = -z_abs.imag / h_loss

    # 4. Finite-rho radiative linewidth slope B_rad(rho) at t = t0 (lossless gamma=0, delta=h_rad)
    z_rad, sv_rad = solver.solve_z(z_seam.real - 1j * 0.001479 * h_rad**2, KY0, t0, 0.0, h_rad, rho)
    assert sv_rad < 1e-10 and z_rad.imag < 0
    B_rho = -z_rad.imag / (h_rad * h_rad)

    # 5. Combined additivity check (gamma, delta) = (h_rad^2, h_rad)
    z_comb, sv_comb = solver.solve_z(z_seam.real - 1j * (0.078125 + 0.001479) * h_rad**2, KY0, t0, h_rad**2, h_rad, rho)
    assert sv_comb < 1e-10 and z_comb.imag < 0
    comb_rho = -z_comb.imag / (h_rad * h_rad)
    add_rel_err = abs(comb_rho - (A_rho + B_rho)) / (A_rho + B_rho)

    # 6. Also evaluate A(rho), B_rad(rho) at the retreated cut t = t*(rho) where Re(z)=1.0!
    z_abs_ts, sv_at = solver.solve_z(1.0 - 1j * 0.078125 * h_loss, KY0, t_star, h_loss, 0.0, rho)
    z_rad_ts, sv_rt = solver.solve_z(1.0 - 1j * 0.001479 * h_rad**2, KY0, t_star, 0.0, h_rad, rho)
    assert sv_at < 1e-10 and sv_rt < 1e-10
    A_tstar = -z_abs_ts.imag / h_loss
    B_tstar = -z_rad_ts.imag / (h_rad * h_rad)

    res = {
        "rho": rho,
        "lambda_t0": float(z_seam.real),
        "lambda_t0_im_residual": float(z_seam.imag),
        "lambda_t0_sv": sv_seam,
        "t_star": float(t_star),
        "cut_retreat_t0_minus_tstar": float(t0 - t_star),
        "A_rho_at_t0": float(A_rho),
        "B_rad_rho_at_t0": float(B_rho),
        "combined_over_h2_at_t0": float(comb_rho),
        "additivity_rel_err": float(add_rel_err),
        "A_rho_at_tstar": float(A_tstar),
        "B_rad_rho_at_tstar": float(B_tstar),
        "real_shift_R2_at_t0": float(-(z_rad.real - z_seam.real) / (h_rad * h_rad)),
        "real_shift_R2_at_tstar": float(-(z_rad_ts.real - 1.0) / (h_rad * h_rad)),
    }

    if measure_spatial:
        dk = 1e-5
        zp, _ = solver.solve_z(z_seam.real + 0.1875 * dk, KY0 + dk, t0, 0.0, 0.0, rho)
        zm, _ = solver.solve_z(z_seam.real - 0.1875 * dk, KY0 - dk, t0, 0.0, 0.0, rho)
        vy = (zp.real - zm.real) / (2.0 * dk)
        # Spatial attenuation at fixed real z = z_seam.real
        k_abs, sv_ka = solver.solve_ky(KY0 + 1j * (A_rho / vy) * h_loss, z_seam.real, t0, h_loss, 0.0, rho)
        k_rad, sv_kr = solver.solve_ky(KY0 + 1j * (B_rho / vy) * h_rad**2, z_seam.real, t0, 0.0, h_rad, rho)
        assert sv_ka < 1e-10 and sv_kr < 1e-10
        sp_abs = k_abs.imag / h_loss
        sp_rad = k_rad.imag / (h_rad * h_rad)
        res.update({
            "v_y_at_t0": float(vy),
            "spatial_abs_at_t0": float(sp_abs),
            "spatial_rad_at_t0": float(sp_rad),
            "spatial_abs_ratio_to_A_over_vy": float(sp_abs * vy / A_rho),
            "spatial_rad_ratio_to_B_over_vy": float(sp_rad * vy / B_rho),
        })

    if measure_corner:
        # One-sided 2nd-order slopes at t0 = 2/3 using dt = 1e-4 (cleanly above secant roundoff)
        dt = 1e-4
        zm1, _ = solver.solve_z(z_seam.real - 0.5625 * dt, KY0, t0 - dt, 0.0, 0.0, rho)
        zm2, _ = solver.solve_z(z_seam.real - 0.5625 * 2 * dt, KY0, t0 - 2 * dt, 0.0, 0.0, rho)
        zp1, _ = solver.solve_z(z_seam.real + 0.5625 * dt, KY0, t0 + dt, 0.0, 0.0, rho)
        zp2, _ = solver.solve_z(z_seam.real + 0.5625 * 2 * dt, KY0, t0 + 2 * dt, 0.0, 0.0, rho)
        sl_m = (-3.0 * z_seam.real + 4.0 * zm1.real - zm2.real) / (-2.0 * dt)
        sl_p = (-3.0 * z_seam.real + 4.0 * zp1.real - zp2.real) / (2.0 * dt)
        res.update({
            "slope_left_t0": float(sl_m),
            "slope_right_t0": float(sl_p),
            "corner_jump_minus_minus_plus": float(sl_m - sl_p),
        })
    return res


def main() -> None:
    t_start = time.time()
    # Step 1: Verify exact rho=0 match with M=0 (1 harmonic) and M=1 (9 harmonics)
    s0 = Maxwell3DSolver(0, 0, N_s_high=4, N_s_low=8)
    r0 = measure_point(s0, 0.0, h_loss=1e-5, h_rad=1e-4, measure_corner=True, measure_spatial=True)
    A0_exact = 5.0 / 64.0
    q0 = math.sqrt(3.0) / 2.0
    B0_exact = 3.0 * q0 * math.cos(q0 * math.pi / 4.0) ** 2 / (338.0 * math.pi)
    vy0_exact = 3.0 / 16.0
    assert abs(r0["A_rho_at_t0"] / A0_exact - 1.0) < 1e-8
    assert abs(r0["B_rad_rho_at_t0"] / B0_exact - 1.0) < 1e-6
    assert abs(r0["v_y_at_t0"] / vy0_exact - 1.0) < 1e-7
    assert abs(r0["slope_left_t0"] - 9.0 / 16.0) < 1e-5
    assert abs(r0["corner_jump_minus_minus_plus"]) < 1e-7
    print(f"[M=0, rho=0] OK A={r0['A_rho_at_t0']:.12f} B={r0['B_rad_rho_at_t0']:.12e} vy={r0['v_y_at_t0']:.12f}")

    # Step 2: Conservation check J_Poy unitarity + t=0 no-mode check
    s1 = Maxwell3DSolver(1, 1, N_s_high=8, N_s_low=16)
    j_err_m1 = s1.check_j_unitarity(0.10)
    assert j_err_m1 < 1e-11, f"J_Poy violation: {j_err_m1}"
    # At t=0, confirm NO mode near z=1 (min singular value of I - RL RR is strictly O(1))
    M_t0, _ = s1.dispersion_matrix(1.0, KY0, 0.0, 0.0, 0.0, 0.08)
    sv_t0_no_mode = float(np.min(svd(M_t0, compute_uv=False)))
    assert sv_t0_no_mode > 0.1, f"Unexpected mode at t=0: sv={sv_t0_no_mode}"
    print(f"[M=1] J_Poy err={j_err_m1:.2e}, t=0 min_sv={sv_t0_no_mode:.6f}")

    # Step 3: Sweep finite rho at M=1 (N_s = 8/16, CF4 4th-order!)
    rhos = [0.0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20]
    sweep_m1 = []
    for rv in rhos:
        pt = measure_point(s1, rv, h_loss=1e-4, h_rad=1e-3, measure_corner=(rv in (0.04, 0.08, 0.12, 0.20)), measure_spatial=True)
        sweep_m1.append(pt)
        print(f"  [M=1] rho={rv:.2f} lam={pt['lambda_t0']:.11f} t_ret={pt['cut_retreat_t0_minus_tstar']:.10f} "
              f"A={pt['A_rho_at_t0']:.10f} B={pt['B_rad_rho_at_t0']:.10e} vy={pt['v_y_at_t0']:.10f} "
              f"add_err={pt['additivity_rel_err']:.2e}")

    # Step 4: Evenness symmetry check: rho = +0.08 vs -0.08
    pt_pos = measure_point(s1, 0.08, h_loss=1e-4, h_rad=1e-3, measure_corner=False, measure_spatial=False)
    pt_neg = measure_point(s1, -0.08, h_loss=1e-4, h_rad=1e-3, measure_corner=False, measure_spatial=False)
    even_diffs = {
        "lambda_t0": abs(pt_pos["lambda_t0"] - pt_neg["lambda_t0"]),
        "t_star": abs(pt_pos["t_star"] - pt_neg["t_star"]),
        "A_rho_at_t0": abs(pt_pos["A_rho_at_t0"] - pt_neg["A_rho_at_t0"]),
        "B_rad_rho_at_t0": abs(pt_pos["B_rad_rho_at_t0"] - pt_neg["B_rad_rho_at_t0"]),
    }
    assert all(v < 1e-10 for v in even_diffs.values()), f"Evenness failed: {even_diffs}"
    print(f"[evenness +-0.08] max diff={max(even_diffs.values()):.2e}")

    # Step 5: Spatial sub-layer convergence (CF4) at M=1, rho=0.08
    ns_conv = []
    for (nh, nl) in [(4, 8), (8, 16), (12, 24)]:
        sc = Maxwell3DSolver(1, 1, N_s_high=nh, N_s_low=nl)
        pc = measure_point(sc, 0.08, h_loss=1e-4, h_rad=1e-3, measure_corner=False, measure_spatial=False)
        ns_conv.append({"N_s_high": nh, "N_s_low": nl, "lambda_t0": pc["lambda_t0"],
                        "A_rho_at_t0": pc["A_rho_at_t0"], "B_rad_rho_at_t0": pc["B_rad_rho_at_t0"]})
        print(f"  [CF4 conv rho=0.08] ({nh},{nl}) lam={pc['lambda_t0']:.12f} A={pc['A_rho_at_t0']:.12f} B={pc['B_rad_rho_at_t0']:.12e}")

    # Step 6: Step-size convergence in (h_loss, h_rad) at M=1, rho=0.12
    h_conv = []
    for (hl, hr) in [(1e-2, 1e-2), (1e-3, 3e-3), (1e-4, 1e-3), (1e-5, 3e-4)]:
        ph = measure_point(s1, 0.12, h_loss=hl, h_rad=hr, measure_corner=False, measure_spatial=False)
        h_conv.append({"h_loss": hl, "h_rad": hr, "A_rho_at_t0": ph["A_rho_at_t0"],
                       "B_rad_rho_at_t0": ph["B_rad_rho_at_t0"], "additivity_rel_err": ph["additivity_rel_err"]})
        print(f"  [h conv rho=0.12] hl={hl:.0e} hr={hr:.0e} A={ph['A_rho_at_t0']:.10f} B={ph['B_rad_rho_at_t0']:.10e}")

    # Step 7: Harmonic-cutoff convergence M=2 (25 harmonics, 100x100) at rho = 0.04, 0.08, 0.12, 0.20!
    s2 = Maxwell3DSolver(2, 2, N_s_high=6, N_s_low=12)
    m2_pts = []
    for rv in [0.04, 0.08, 0.12, 0.20]:
        pm = measure_point(s2, rv, h_loss=1e-4, h_rad=1e-3, measure_corner=(rv == 0.08), measure_spatial=True)
        m2_pts.append(pm)
        print(f"  [M=2] rho={rv:.2f} lam={pm['lambda_t0']:.11f} t_ret={pm['cut_retreat_t0_minus_tstar']:.10f} "
              f"A={pm['A_rho_at_t0']:.10f} B={pm['B_rad_rho_at_t0']:.10e} vy={pm['v_y_at_t0']:.10f}")

    # Step 8: Extract exact quadratic-in-rho^2 curvature coefficients by least-squares fit
    # f(rho) = f(0) + c2 * rho^2 + c4 * rho^4 across rho in [0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20]
    def fit_even_poly(pts: list[dict], key: str, f0: float) -> dict:
        xs = np.array([p["rho"] ** 2 for p in pts if p["rho"] > 0])
        ys = np.array([p[key] - f0 for p in pts if p["rho"] > 0])
        # Design matrix [rho^2, rho^4]
        X = np.column_stack([xs, xs**2])
        coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
        resid = ys - X @ coef
        # Also pure small-rho estimate from rho=0.02, 0.04
        c2_small = ys[0] / xs[0]
        return {
            "f0": float(f0),
            "c2": float(coef[0]),
            "c4": float(coef[1]),
            "c2_from_rho0p02": float(c2_small),
            "max_abs_fit_residual": float(np.max(np.abs(resid))),
        }

    curv_m1 = {
        "lambda_t0": fit_even_poly(sweep_m1, "lambda_t0", 1.0),
        "cut_retreat": fit_even_poly(sweep_m1, "cut_retreat_t0_minus_tstar", 0.0),
        "A_rho_at_t0": fit_even_poly(sweep_m1, "A_rho_at_t0", A0_exact),
        "B_rad_rho_at_t0": fit_even_poly(sweep_m1, "B_rad_rho_at_t0", B0_exact),
        "A_rho_at_tstar": fit_even_poly(sweep_m1, "A_rho_at_tstar", A0_exact),
        "B_rad_rho_at_tstar": fit_even_poly(sweep_m1, "B_rad_rho_at_tstar", B0_exact),
        "v_y_at_t0": fit_even_poly(sweep_m1, "v_y_at_t0", vy0_exact),
        "spatial_abs_at_t0": fit_even_poly(sweep_m1, "spatial_abs_at_t0", A0_exact / vy0_exact),
        "spatial_rad_at_t0": fit_even_poly(sweep_m1, "spatial_rad_at_t0", B0_exact / vy0_exact),
        "corner_jump_over_rho2_at_0p04": [p["corner_jump_minus_minus_plus"] / (p["rho"] ** 2) for p in sweep_m1 if p["rho"] in (0.04, 0.08, 0.12, 0.20)],
    }

    # Compare against #4471 review-PC1556.md unarchived numerical claims!
    p04_m2 = next(p for p in m2_pts if abs(p["rho"] - 0.04) < 1e-12)
    p08_m2 = next(p for p in m2_pts if abs(p["rho"] - 0.08) < 1e-12)
    cmp_4471 = {
        "ref_lam_0p04": 1.00003311827,
        "our_m2_lam_0p04": p04_m2["lambda_t0"],
        "diff_lam_0p04": p04_m2["lambda_t0"] - 1.00003311827,
        "ref_lam_0p08": 1.00013257813,
        "our_m2_lam_0p08": p08_m2["lambda_t0"],
        "diff_lam_0p08": p08_m2["lambda_t0"] - 1.00013257813,
        "ref_t_ret_0p04": 0.0000588571,
        "our_m2_t_ret_0p04": p04_m2["cut_retreat_t0_minus_tstar"],
        "diff_t_ret_0p04": p04_m2["cut_retreat_t0_minus_tstar"] - 0.0000588571,
        "ref_t_ret_0p08": 0.0002355502,
        "our_m2_t_ret_0p08": p08_m2["cut_retreat_t0_minus_tstar"],
        "diff_t_ret_0p08": p08_m2["cut_retreat_t0_minus_tstar"] - 0.0002355502,
    }

    # Check M=1 vs M=2 relative difference in shifts at rho=0.08 and rho=0.20
    m1_08 = next(p for p in sweep_m1 if abs(p["rho"] - 0.08) < 1e-12)
    m1_20 = next(p for p in sweep_m1 if abs(p["rho"] - 0.20) < 1e-12)
    m2_20 = next(p for p in m2_pts if abs(p["rho"] - 0.20) < 1e-12)
    m1_m2_diff = {
        "rho_0p08_lam_shift_rel_diff": abs((p08_m2["lambda_t0"] - 1) - (m1_08["lambda_t0"] - 1)) / abs(p08_m2["lambda_t0"] - 1),
        "rho_0p08_A_shift_rel_diff": abs((p08_m2["A_rho_at_t0"] - A0_exact) - (m1_08["A_rho_at_t0"] - A0_exact)) / max(1e-12, abs(p08_m2["A_rho_at_t0"] - A0_exact)),
        "rho_0p08_B_shift_rel_diff": abs((p08_m2["B_rad_rho_at_t0"] - B0_exact) - (m1_08["B_rad_rho_at_t0"] - B0_exact)) / max(1e-12, abs(p08_m2["B_rad_rho_at_t0"] - B0_exact)),
        "rho_0p20_lam_shift_rel_diff": abs((m2_20["lambda_t0"] - 1) - (m1_20["lambda_t0"] - 1)) / abs(m2_20["lambda_t0"] - 1),
        "rho_0p20_B_abs_diff": abs(m2_20["B_rad_rho_at_t0"] - m1_20["B_rad_rho_at_t0"]),
        "rho_0p20_B_shift_rel_diff": abs((m2_20["B_rad_rho_at_t0"] - B0_exact) - (m1_20["B_rad_rho_at_t0"] - B0_exact)) / max(1e-12, abs(m2_20["B_rad_rho_at_t0"] - B0_exact)),
    }

    out = {
        "theorem": "T3_finite_rho_3d_coupled_harmonic_outgoing_linewidths",
        "m0_rho0_baseline": r0,
        "j_poy_unitarity_rel_err_m1_rho0p10": j_err_m1,
        "t0_no_mode_min_sv_m1_rho0p08": sv_t0_no_mode,
        "evenness_plus_minus_0p08_diffs": even_diffs,
        "sweep_m1_9harmonics": sweep_m1,
        "sweep_m2_25harmonics": m2_pts,
        "cf4_sublayer_convergence_m1_rho0p08": ns_conv,
        "step_size_convergence_m1_rho0p12": h_conv,
        "quadratic_curvatures_m1": curv_m1,
        "m1_vs_m2_convergence": m1_m2_diff,
        "comparison_with_4471_review_claims": cmp_4471,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"T3 DONE in {time.time() - t_start:.2f}s")
    print("  curv_m1 lam2=", curv_m1["lambda_t0"]["c2"], "t2=", curv_m1["cut_retreat"]["c2"],
          "A2=", curv_m1["A_rho_at_t0"]["c2"], "B2=", curv_m1["B_rad_rho_at_t0"]["c2"],
          "vy2=", curv_m1["v_y_at_t0"]["c2"])
    print("  cmp 4471 diff_lam_0p08=", cmp_4471["diff_lam_0p08"], "diff_t_ret_0p08=", cmp_4471["diff_t_ret_0p08"])


if __name__ == "__main__":
    main()
