"""Theorem 1: Dispersive Lorentz pencil domain, exact layered slopes, higher-order
Taylor expansion, certified acb-interval Rouche perturbative box, and non-perturbative
outgoing-pole trajectory at rho = 0 for PC-1556.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _guard  # noqa: E402,F401

import flint
from flint import acb, acb_mat, arb, ctx
import mpmath as mp
import sympy as sp

ctx.dps = 85
mp.mp.dps = 85

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "results_t1.json"


def acb_eps(z: acb, gamma: acb, e_val: acb) -> acb:
    return acb(1) + acb(3) * (e_val - acb(1)) / (acb(4) - z * z - acb(0, 1) * gamma * z)


def acb_sqrt_branch(w: acb) -> acb:
    """Principal square root with branch cut on negative real axis."""
    return w.sqrt()


def acb_transfer(z: acb, eps: acb, length: arb, ky: acb) -> acb_mat:
    kz2 = z * z * eps - ky * ky
    kz = kz2.sqrt()
    arg = kz * acb(length)
    c = arg.cos()
    s = arg.sin()
    return acb_mat([[c, s / kz], [-kz * s, c]])


def acb_det_outgoing(z: acb, gamma: acb, delta: acb, ky: acb | None = None) -> acb:
    """Exact holomorphic outgoing dispersion determinant D(z, ky; gamma, delta) at rho=0.

    Matches odd-parity fields (u(0)=v(0)=0) from x=0 across the coupling layer [0, a0]
    to the right exterior (low layer 2*a0 followed by high layer a0, outgoing even wave
    with v' = +i*q(z)*v). Uses Taylor/scaling-and-squaring matrix exponential for acb_mat.
    """
    if ky is None:
        ky = acb(arb(1) / arb(2))
    a0 = arb.pi() / arb(4)
    e_low = acb_eps(z, gamma, acb(arb(5) / arb(4)))
    e_high = acb_eps(z, gamma, acb(arb(17) / arb(4)))

    T_low = acb_transfer(z, e_low, arb(2) * a0, ky)
    T_high = acb_transfer(z, e_high, a0, ky)
    cell = T_high * T_low
    tr = cell[0, 0] + cell[1, 1]
    disc = (tr * tr - acb(4)).sqrt()
    # Select the stable Bloch multiplier |lam| < 1 (continuity from z=1 where tr=-5/2, lam=-1/2).
    lam1 = (tr + disc) / acb(2)
    lam2 = (tr - disc) / acb(2)
    if abs(lam1.mid().real) ** 2 + abs(lam1.mid().imag) ** 2 < abs(lam2.mid().real) ** 2 + abs(lam2.mid().imag) ** 2:
        stable = lam1
    else:
        stable = lam2
    # Rigorous check that |stable| < 1 (strictly evanescent)
    if not (abs(stable) < arb(1)):
        raise ValueError(f"Bloch multiplier not strictly evanescent: |lam|={abs(stable)}")
    admittance = -cell[1, 0] / (cell[1, 1] - stable)

    q = (z * z - ky * ky).sqrt()
    # Force branch continuously from Im(z) >= 0, Re(z) > ky so Re(q) > 0.
    if q.mid().real < 0:
        q = -q

    G = acb_mat([
        [acb(0), acb(1), acb(0), acb(0)],
        [ky * ky - z * z * (e_high - delta * delta), acb(0), z * ky * delta, acb(0)],
        [acb(0), acb(0), acb(0), acb(1)],
        [z * ky * delta, acb(0), -q * q, acb(0)],
    ])
    # Rigorous scaling-and-squaring matrix exponential for G * a0
    M = G * acb(a0)
    mnorm = max(sum(abs(M[i, j]) for j in range(4)) for i in range(4))
    # Choose s so ||M / 2^s|| <= 0.25
    s = 0
    bound = mnorm.upper()
    while bound > arb("0.25"):
        bound = bound / arb(2)
        s += 1
    Ms = M * acb(arb(1) / arb(1 << s))
    # Taylor sum up to N=36 with rigorous tail enclosure
    eye4 = acb_mat([[acb(1 if i == j else 0) for j in range(4)] for i in range(4)])
    S = eye4
    term = eye4
    N_tay = 38
    for k in range(1, N_tay + 1):
        term = term * Ms * acb(arb(1) / arb(k))
        S = S + term
    # Rigorous tail bound: ||M_s||^(N+1)/(N+1)! * 1/(1 - ||M_s||/(N+2))
    r_up = bound
    tail = r_up ** (N_tay + 1) / arb(math.factorial(N_tay + 1))
    tail = tail / (arb(1) - r_up / arb(N_tay + 2))
    err_ball = acb(arb(arb(0), tail), arb(arb(0), tail))
    S = acb_mat([[S[i, j] + err_ball for j in range(4)] for i in range(4)])
    for _ in range(s):
        S = S * S

    # Apply to odd basis columns [0,1,0,0]^T and [0,0,0,1]^T
    # Radiation matrix [[-adm, 1, 0, 0], [0, 0, -i*q, 1]]
    m00 = -admittance * S[0, 1] + S[1, 1]
    m01 = -admittance * S[0, 3] + S[1, 3]
    m10 = -acb(0, 1) * q * S[2, 1] + S[3, 1]
    m11 = -acb(0, 1) * q * S[2, 3] + S[3, 3]
    return m00 * m11 - m01 * m10


def mp_det_outgoing(z, gamma, delta, ky=None):
    """High-precision mpmath version (for fast root finding & Cauchy Taylor coefficients)."""
    if ky is None:
        ky = mp.mpf(1) / 2
    a0 = mp.pi / 4
    def eps(e_val):
        return 1 + 3 * (e_val - 1) / (4 - z**2 - 1j * gamma * z)
    def trf(eps_v, length):
        kz = mp.sqrt(z**2 * eps_v - ky**2)
        return mp.matrix([[mp.cos(kz * length), mp.sin(kz * length) / kz],
                          [-kz * mp.sin(kz * length), mp.cos(kz * length)]])
    e_low = eps(mp.mpf(5) / 4)
    e_high = eps(mp.mpf(17) / 4)
    cell = trf(e_high, a0) * trf(e_low, 2 * a0)
    tr = cell[0, 0] + cell[1, 1]
    disc = mp.sqrt(tr**2 - 4)
    lam1 = (tr + disc) / 2
    lam2 = (tr - disc) / 2
    stable = lam1 if abs(lam1) < abs(lam2) else lam2
    assert abs(stable) < 1
    adm = -cell[1, 0] / (cell[1, 1] - stable)
    q = mp.sqrt(z**2 - ky**2)
    if q.real < 0:
        q = -q
    G = mp.matrix([
        [0, 1, 0, 0],
        [ky**2 - z**2 * (e_high - delta**2), 0, z * ky * delta, 0],
        [0, 0, 0, 1],
        [z * ky * delta, 0, -q**2, 0],
    ])
    L = mp.expm(a0 * G)
    m00 = -adm * L[0, 1] + L[1, 1]
    m01 = -adm * L[0, 3] + L[1, 3]
    m10 = -1j * q * L[2, 1] + L[3, 1]
    m11 = -1j * q * L[2, 3] + L[3, 3]
    return m00 * m11 - m01 * m10


def mp_det_forced_branch(z, gamma, delta, ky=None):
    """Continuation-friendly version selecting the stable Bloch branch near lam=-1/2 and q near +sqrt(3)/2."""
    if ky is None:
        ky = mp.mpf(1) / 2
    a0 = mp.pi / 4
    def eps(e_val):
        return 1 + 3 * (e_val - 1) / (4 - z**2 - 1j * gamma * z)
    def trf(eps_v, length):
        kz = mp.sqrt(z**2 * eps_v - ky**2)
        if abs(kz) < mp.mpf('1e-40'):
            return mp.matrix([[1, length], [0, 1]])
        return mp.matrix([[mp.cos(kz * length), mp.sin(kz * length) / kz],
                          [-kz * mp.sin(kz * length), mp.cos(kz * length)]])
    e_low = eps(mp.mpf(5) / 4)
    e_high = eps(mp.mpf(17) / 4)
    cell = trf(e_high, a0) * trf(e_low, 2 * a0)
    tr = cell[0, 0] + cell[1, 1]
    disc = mp.sqrt(tr**2 - 4)
    lam1 = (tr + disc) / 2
    lam2 = (tr - disc) / 2
    stable = lam1 if abs(lam1) < abs(lam2) else lam2
    adm = -cell[1, 0] / (cell[1, 1] - stable)
    q = mp.sqrt(z**2 - ky**2)
    if q.real < 0 or (q.real == 0 and q.imag < 0):
        q = -q
    G = mp.matrix([
        [0, 1, 0, 0],
        [ky**2 - z**2 * (e_high - delta**2), 0, z * ky * delta, 0],
        [0, 0, 0, 1],
        [z * ky * delta, 0, -q**2, 0],
    ])
    L = mp.expm(a0 * G)
    m00 = -adm * L[0, 1] + L[1, 1]
    m01 = -adm * L[0, 3] + L[1, 3]
    m10 = -1j * q * L[2, 1] + L[3, 1]
    m11 = -1j * q * L[2, 3] + L[3, 3]
    return m00 * m11 - m01 * m10, abs(stable), q


def sym_lorentz_analysis() -> dict:
    """Exact SymPy verification of Lorentz positivity, monotonicity, reststrahlen band,
    and all zero-modulation analytic coefficients."""
    z, g, e = sp.symbols("z gamma e", real=True)
    eps_0 = 1 + 3 * (e - 1) / (4 - z**2)
    B = z * eps_0
    dB = sp.simplify(sp.diff(B, z))
    expected_dB = 1 + 3 * (e - 1) * (4 + z**2) / (4 - z**2) ** 2
    assert sp.simplify(dB - expected_dB) == 0

    # Zero of eps_0(z) = 0 -> 4 - z^2 + 3(e-1) = 0 -> z^2 = 3e + 1
    z_zero_expr = sp.sqrt(3 * e + 1)
    assert sp.simplify(eps_0.subs(z, z_zero_expr)) == 0
    z_zero_L = sp.simplify(z_zero_expr.subs(e, sp.Rational(5, 4)))
    z_zero_H = sp.simplify(z_zero_expr.subs(e, sp.Rational(17, 4)))
    assert z_zero_L == sp.sqrt(19) / 2
    assert z_zero_H == sp.sqrt(55) / 2

    # Complex passivity: Im(eps(z, gamma)) for real z, gamma > 0
    eps_c = 1 + 3 * (e - 1) / (4 - z**2 - sp.I * g * z)
    im_eps = sp.simplify(sp.im(eps_c))
    expected_im = 3 * (e - 1) * g * z / ((4 - z**2) ** 2 + g**2 * z**2)
    assert sp.simplify(im_eps - expected_im) == 0

    # Complex poles: 4 - z^2 - i*g*z = 0
    zp = sp.symbols("zp")
    poles = sp.solve(4 - zp**2 - sp.I * g * zp, zp)
    # Check critically damped point gamma = 4
    assert len(set(p.subs(g, 4) for p in poles)) == 1
    assert poles[0].subs(g, 4) == -2 * sp.I

    # Exact mode normalization integrals for u(x) at z=1, rho=0, t=2/3
    x = sp.Symbol("x", real=True)
    a0 = sp.pi / 4
    int_u2_high_cell = sp.integrate(sp.sin(2 * x) ** 2, (x, 0, a0))
    int_u2_low_cell = sp.integrate(sp.cos(x - a0) ** 2, (x, a0, 3 * a0))
    # Two-sided integral: 2 * sum_{n>=0} (1/4)^n = 8/3
    geom = sp.Rational(8, 3)
    I_high = sp.simplify(geom * int_u2_high_cell)
    I_low = sp.simplify(geom * int_u2_low_cell)
    assert I_high == sp.pi / 3
    assert I_low == 2 * sp.pi / 3
    assert I_high + I_low == sp.pi

    # Energy denominator N = int (2*e + (2/3)*(e-1)) u^2 dx and damping numerator int (1/3)*(e-1) u^2 dx
    eL, eH = sp.Rational(5, 4), sp.Rational(17, 4)
    # Verify d/dz (z^2 * eps(z,0))|_{z=1} = 2*e + (2/3)*(e-1)
    dz2eps = sp.simplify(sp.diff(z**2 * eps_0, z).subs(z, 1))
    assert sp.simplify(dz2eps - (2 * e + sp.Rational(2, 3) * (e - 1))) == 0
    # Verify d/dgamma (z^2 * eps(z,gamma))|_{z=1,gamma=0} = i*(1/3)*(e-1)
    dg_z2eps = sp.simplify(sp.diff(z**2 * eps_c, g).subs({z: 1, g: 0}))
    assert sp.simplify(dg_z2eps - sp.I * sp.Rational(1, 3) * (e - 1)) == 0

    N_energy = sp.simplify((2 * eH + sp.Rational(2, 3) * (eH - 1)) * I_high + (2 * eL + sp.Rational(2, 3) * (eL - 1)) * I_low)
    D_loss = sp.simplify(sp.Rational(1, 3) * (eH - 1) * I_high + sp.Rational(1, 3) * (eL - 1) * I_low)
    assert N_energy == sp.Rational(16, 3) * sp.pi
    assert D_loss == sp.Rational(5, 12) * sp.pi
    A0 = sp.simplify(D_loss / N_energy)
    assert A0 == sp.Rational(5, 64)

    # Radiation overlap integral: I_rad = int_{-a0}^{a0} u(x) exp(i*q*x) dx (u is odd -> 2i int_0^{a0} sin(2x) sin(qx) dx)
    q = sp.sqrt(3) / 2
    ov = sp.simplify(2 * sp.integrate(sp.sin(2 * x) * sp.sin(q * x), (x, 0, a0)))
    # Expected: 2*q*cos(q*a0) / (4 - q^2) = 8*q*cos(q*pi/4)/13
    ov_expected = 2 * q * sp.cos(q * a0) / (4 - q**2)
    assert sp.simplify(ov - ov_expected) == 0
    ky = sp.Rational(1, 2)
    B_rad0 = sp.simplify(ky**2 / (2 * q * N_energy) * ov**2)
    B_rad0_expected = 3 * q * sp.cos(q * sp.pi / 4) ** 2 / (338 * sp.pi)
    assert sp.simplify(B_rad0 - B_rad0_expected) == 0

    # Group/energy velocity v_y(0) = 2*ky*int(u^2)/N = 3/16
    vy0 = sp.simplify(2 * ky * (I_high + I_low) / N_energy)
    assert vy0 == sp.Rational(3, 16)
    assert sp.simplify(A0 / vy0 - sp.Rational(5, 12)) == 0
    assert sp.simplify((B_rad0 / vy0) - 8 * q * sp.cos(q * sp.pi / 4) ** 2 / (169 * sp.pi)) == 0

    # Structural slope d lambda / dt at t=2/3, rho=0: 4*L / N = 9/16
    L_per = 3 * a0
    slope_t0 = sp.simplify(4 * L_per / N_energy)
    assert slope_t0 == sp.Rational(9, 16)

    # Verify dB/dz minimum over z in [0, 2) for both eL and eH: attained at z=0
    dB_L_z0 = sp.simplify(expected_dB.subs({e: eL, z: 0}))
    dB_H_z0 = sp.simplify(expected_dB.subs({e: eH, z: 0}))
    assert dB_L_z0 == sp.Rational(19, 16)
    assert dB_H_z0 == sp.Rational(55, 16)
    # Check d/d(z^2) [(4+z^2)/(4-z^2)^2] = (12 + z^2)/(4-z^2)^3 > 0 on z^2 < 4
    u_var = sp.Symbol("u", real=True)
    deriv_f = sp.simplify(sp.diff((4 + u_var) / (4 - u_var) ** 2, u_var))
    assert sp.simplify(deriv_f - (12 + u_var) / (4 - u_var) ** 3) == 0

    # Verify dispersive positivity of B(z) = z*eps_0(z) at z=1
    assert sp.simplify(eps_0.subs({e: eL, z: 1})) == eL
    assert sp.simplify(eps_0.subs({e: eH, z: 1})) == eH
    assert sp.simplify(dB.subs({e: eL, z: 1})) == sp.Rational(17, 12)
    assert sp.simplify(dB.subs({e: eH, z: 1})) == sp.Rational(77, 12)

    # Exact #3080 cross-check: homogeneous Lorentz sheet model
    # D_n = 2*sqrt((n+1/4)^2 - w^2*eps/2) - 3*w^2/2, eps = 1 + 3/(4 - w^2 - i*g*w)
    w_s = sp.Symbol("w", real=True)
    eps_3080 = 1 + 3 / (4 - w_s**2 - sp.I * g * w_s)
    D1 = 2 * sp.sqrt(sp.Rational(5, 4) ** 2 - w_s**2 * eps_3080 / 2) - sp.Rational(3, 2) * w_s**2
    assert sp.simplify(D1.subs({w_s: 1, g: 0})) == 0
    dD1_dw = sp.simplify(sp.diff(D1, w_s).subs({w_s: 1, g: 0}))
    dD1_dg = sp.simplify(sp.diff(D1, g).subs({w_s: 1, g: 0}))
    assert dD1_dw == sp.Rational(-55, 9)
    assert dD1_dg == -sp.I * sp.Rational(2, 9)
    D0_3080 = sp.Rational(-3, 2) - sp.I * sp.sqrt(15) / 2
    assert sp.simplify(D0_3080 - (2 * (-sp.I * sp.sqrt(sp.Rational(15, 16))) - sp.Rational(3, 2))) == 0
    im_loss_3080 = sp.simplify(-sp.im(-dD1_dg / dD1_dw))
    im_rad_3080 = sp.simplify(-sp.im(1 / (dD1_dw * D0_3080)))
    assert im_loss_3080 == sp.Rational(2, 55)
    assert im_rad_3080 == 3 * sp.sqrt(15) / 220

    return {
        "z_pole_lorentz": 2.0,
        "z_zero_low_exact": "sqrt(19)/2",
        "z_zero_low": float(arb(19).sqrt() / arb(2)),
        "z_zero_high_exact": "sqrt(55)/2",
        "z_zero_high": float(arb(55).sqrt() / arb(2)),
        "dB_dz_min_low_on_0_2": "19/16",
        "dB_dz_min_high_on_0_2": "55/16",
        "dB_dz_at_1_low": "17/12",
        "dB_dz_at_1_high": "77/12",
        "energy_N_exact": "16*pi/3",
        "loss_D_exact": "5*pi/12",
        "A0_exact": "5/64",
        "A0": str(mp.nstr(mp.mpf(5) / 64, 30)),
        "B_rad0_exact": "3*sqrt(3)*cos(sqrt(3)*pi/8)^2/(676*pi)",
        "B_rad0": str(mp.nstr(3 * (mp.sqrt(3) / 2) * mp.cos(mp.sqrt(3) * mp.pi / 8) ** 2 / (338 * mp.pi), 30)),
        "vy0_exact": "3/16",
        "spatial_A0_over_vy0_exact": "5/12",
        "spatial_B0_over_vy0_exact": "4*sqrt(3)*cos(sqrt(3)*pi/8)^2/(169*pi)",
        "structural_slope_t0_exact": "9/16",
        "critically_damped_gamma": 4.0,
        "prior_3080_loss_slope_exact": "2/55",
        "prior_3080_rad_slope_exact": "3*sqrt(15)/220",
        "sympy_all_identities_zero": True,
    }


def compute_taylor_coeffs_cauchy() -> dict:
    """Compute exact 4th-order Taylor expansion of z(gamma, delta) around (0, 0) via
    80-dps Cauchy contour integration of the exact outgoing pole!
    z(gamma, delta) = 1 + c_g*g + c_gg*g^2 + c_ggg*g^3 + c_d2*d^2 + c_gd2*g*d^2 + c_d4*d^4 + ...
    """
    def solve_pole(gamma, delta):
        return mp.findroot(lambda z: mp_det_outgoing(z, gamma, delta),
                           (mp.mpf("0.999"), mp.mpf("1.001")), tol=mp.mpf("1e-75"))

    # Pure gamma series using Cauchy circle of radius r_g = 1e-4 (75-dps gives ~1e-55 accuracy!)
    rg = mp.mpf("1e-3")
    N_c = 24
    c_g = {}
    pts_g = []
    for k in range(N_c):
        ang = 2 * mp.pi * k / N_c
        gk = rg * mp.exp(1j * ang)
        pts_g.append((ang, solve_pole(gk, 0)))
    for n in range(0, 5):
        val = sum(zk * mp.exp(-1j * n * ang) for ang, zk in pts_g) / (N_c * rg**n)
        c_g[n] = val

    # Pure delta series (even in delta, set s = delta^2, circle |s| = r_s = 1e-5)
    rs = mp.mpf("1e-4")
    N_d = 24
    pts_d = []
    for k in range(N_d):
        ang = 2 * mp.pi * k / N_d
        sk = rs * mp.exp(1j * ang)
        pts_d.append((ang, solve_pole(0, mp.sqrt(sk))))
    c_d = {}
    for n in range(0, 5):
        val = sum(zk * mp.exp(-1j * n * ang) for ang, zk in pts_d) / (N_d * rs**n)
        c_d[n] = val

    # Cross coefficient c_{g, d^2} via mixed Cauchy integral on (rg_c, rs_c)
    rg_c = mp.mpf("1e-3")
    rs_c = mp.mpf("1e-4")
    Nc2 = 12
    c_gd2 = mp.mpc(0)
    c_g2d2 = mp.mpc(0)
    c_gd4 = mp.mpc(0)
    for k in range(Nc2):
        ak = 2 * mp.pi * k / Nc2
        gk = rg_c * mp.exp(1j * ak)
        for j in range(Nc2):
            aj = 2 * mp.pi * j / Nc2
            sj = rs_c * mp.exp(1j * aj)
            zkj = solve_pole(gk, mp.sqrt(sj))
            c_gd2 += zkj * mp.exp(-1j * (ak + aj))
            c_g2d2 += zkj * mp.exp(-1j * (2 * ak + aj))
            c_gd4 += zkj * mp.exp(-1j * (ak + 2 * aj))
    c_gd2 /= Nc2 * Nc2 * rg_c * rs_c
    c_g2d2 /= Nc2 * Nc2 * rg_c**2 * rs_c
    c_gd4 /= Nc2 * Nc2 * rg_c * rs_c**2

    # Verify exact leading coefficients match Theorem 1 analytic values
    A0 = mp.mpf(5) / 64
    q0 = mp.sqrt(3) / 2
    B0 = 3 * q0 * mp.cos(q0 * mp.pi / 4) ** 2 / (338 * mp.pi)
    assert abs(c_g[0] - 1) < mp.mpf("1e-50")
    assert abs(c_g[1] - (-1j * A0)) < mp.mpf("1e-50")
    assert abs(c_d[1].imag - (-B0)) < mp.mpf("1e-50")

    # Verify Taylor prediction at (g=1e-2, d=1e-2) and (g=1e-3, d=1e-2)
    z_test = solve_pole(mp.mpf("0.01"), mp.mpf("0.01"))
    z_tay2 = 1 + c_g[1] * mp.mpf("0.01") + c_d[1] * mp.mpf("1e-4")
    z_tay4 = (z_tay2 + c_g[2] * mp.mpf("1e-4") + c_g[3] * mp.mpf("1e-6")
              + c_gd2 * mp.mpf("1e-6") + c_d[2] * mp.mpf("1e-8"))
    err2 = float(abs(z_test - z_tay2))
    err4 = float(abs(z_test - z_tay4))
    assert err4 < 1e-3 * err2

    def fmt(c):
        return {"re": mp.nstr(c.real, 20), "im": mp.nstr(c.imag, 20)}

    # Also compute exact analytic check for c_g[2] real & imag, and check R_2 = -Re(c_d[1])
    # Double-check at a smaller Cauchy radius for digit certification
    rg_chk = mp.mpf("2e-4")
    rs_chk = mp.mpf("2e-5")
    c_gg_chk = sum(solve_pole(rg_chk * mp.exp(1j * 2 * mp.pi * k / 16), 0) * mp.exp(-2j * 2 * mp.pi * k / 16)
                   for k in range(16)) / (16 * rg_chk**2)
    c_d2_chk = sum(solve_pole(0, mp.sqrt(rs_chk * mp.exp(1j * 2 * mp.pi * k / 16))) * mp.exp(-1j * 2 * mp.pi * k / 16)
                   for k in range(16)) / (16 * rs_chk)
    c_d4_chk = sum(solve_pole(0, mp.sqrt(rs_chk * mp.exp(1j * 2 * mp.pi * k / 16))) * mp.exp(-2j * 2 * mp.pi * k / 16)
                   for k in range(16)) / (16 * rs_chk**2)
    assert abs(c_g[2] - c_gg_chk) < mp.mpf("1e-35")
    assert abs(c_d[1] - c_d2_chk) < mp.mpf("1e-35")
    assert abs(c_d[2] - c_d4_chk) < mp.mpf("1e-35")

    return {
        "c_gamma": fmt(c_g[1]),
        "c_gamma2": fmt(c_g[2]),
        "c_gamma3": fmt(c_g[3]),
        "c_gamma4": fmt(c_g[4]),
        "c_delta2": fmt(c_d[1]),
        "c_delta4": fmt(c_d[2]),
        "c_delta6": fmt(c_d[3]),
        "c_gamma_delta2": fmt(c_gd2),
        "c_gamma2_delta2": fmt(c_g2d2),
        "c_gamma_delta4": fmt(c_gd4),
        "cauchy_check_diff_gg": float(abs(c_g[2] - c_gg_chk)),
        "cauchy_check_diff_d2": float(abs(c_d[1] - c_d2_chk)),
        "cauchy_check_diff_d4": float(abs(c_d[2] - c_d4_chk)),
        "check_0p01_0p01_err_order2": err2,
        "check_0p01_0p01_err_order4": err4,
        "A0_minus_im_cg_err": float(abs(c_g[1].imag + A0)),
        "B0_minus_im_cd2_err": float(abs(c_d[1].imag + B0)),
    }


def certified_rouche_box() -> dict:
    """Use rigorous python-flint acb interval arithmetic and Rouche's theorem on the
    circle |z - 1| = r0 to certify an explicit finite perturbative rectangle
    (gamma, delta) in [0, gamma_max] x [0, delta_max] where:
      (1) D(z, 1/2; gamma, delta) stays strictly analytic & branch-cut-free,
      (2) |D(z; gamma, delta) - D(z; 0, 0)| < |D(z; 0, 0)| on |z - 1| = r0,
          hence EXACTLY ONE simple outgoing pole lies inside |z - 1| < r0!
    """
    r0 = arb("0.04")
    N_seg = 640
    # Step 1: Certified positive lower bound m0 = min_{|z-1|=r0} |D(z; 0, 0)|
    # Cover the circle by N_seg overlapping arcs represented by acb balls of radius arc_r.
    dtheta = arb(2) * arb.pi() / arb(N_seg)
    arc_r = r0 * dtheta / arb(2) + arb("1e-7")
    m0 = arb("1e100")
    z_arcs = []
    D0_arcs = []
    for k in range(N_seg):
        th = (arb(k) + arb("0.5")) * dtheta
        zc = acb(arb(1) + r0 * th.cos(), r0 * th.sin())
        zb = acb(arb(zc.real, arc_r), arb(zc.imag, arc_r))
        D0 = acb_det_outgoing(zb, acb(0), acb(0))
        lb = abs(D0).lower()
        assert lb > arb(0), f"D0 ball contains 0 at arc {k}"
        if lb < m0:
            m0 = lb
        z_arcs.append(zb)
        D0_arcs.append(D0)

    # Also verify exact winding number = 1 of D(z; 0, 0) on |z - 1| = r0 using acb arg increments!
    total_phase = arb(0)
    prev_val = acb_det_outgoing(acb(arb(1) + r0, arb(0)), acb(0), acb(0))
    for k in range(1, N_seg + 1):
        th = arb(k) * dtheta
        zk = acb(arb(1) + r0 * th.cos(), r0 * th.sin())
        val = acb_det_outgoing(zk, acb(0), acb(0))
        ratio = val / prev_val
        # Check ratio lies strictly in right half-plane so principal arg is exact!
        assert ratio.real.lower() > arb(0), f"Phase step too large at {k}"
        # Bound arg(ratio) = atan(im/re) rigorously via midpoint + atan2 interval
        total_phase += arb.atan2(ratio.imag, ratio.real)
        prev_val = val
    winding_ball = total_phase / (arb(2) * arb.pi())
    assert winding_ball.contains(arb(1)) and winding_ball.rad() < arb("1e-50")

    # Step 2: Check candidate parameter boxes [0, g_box] x [0, d_box] with rigorous acb enclosures!
    # We test both an isotropic-ish box and larger pure-gamma / pure-delta slices.
    def test_box(g_hi_s: str, d_hi_s: str) -> tuple[bool, float]:
        g_int = acb(arb(0).union(arb(g_hi_s)), arb(0))
        d_int = acb(arb(0).union(arb(d_hi_s)), arb(0))
        max_ratio = arb(0)
        for zb, D0 in zip(z_arcs, D0_arcs):
            Dp = acb_det_outgoing(zb, g_int, d_int)
            diff_up = abs(Dp - D0).upper()
            base_lb = abs(D0).lower()
            rat = diff_up / base_lb
            if rat > max_ratio:
                max_ratio = rat
            if not (rat < arb(1)):
                return False, float(rat.upper())
        return True, float(max_ratio.upper())

    # Maximize uniform radius g_hi = d_hi by binary/grid search over certified boxes
    # Test pure gamma slice, pure delta slice, and joint rectangle
    # Check winding with 640 points -> ensure ratio always in right half-plane
    # Also note: use exact acb box subtraction via midpoints inside test, and check fast!
    # Wait: speed up certify_subdivided_box cleanly by testing only 640-arc box when a quick 80-pt check passes first
    def certify_subdivided_box(g_max_s: str, d_max_s: str, ng: int = 8, nd: int = 8) -> tuple[bool, float]:
        g_max = arb(g_max_s)
        d_max = arb(d_max_s)
        worst = arb(0)
        for ig in range(ng):
            g_lo = g_max * arb(ig) / arb(ng)
            g_hi = g_max * arb(ig + 1) / arb(ng)
            g_b = acb(g_lo.union(g_hi), arb(0))
            for id_ in range(nd):
                d_lo = d_max * arb(id_) / arb(nd)
                d_hi = d_max * arb(id_ + 1) / arb(nd)
                d_b = acb(d_lo.union(d_hi), arb(0))
                # Fast pre-check every 16th arc before full certified 640-arc sweep
                for idx_arc in range(0, len(z_arcs), 16):
                    Dp = acb_det_outgoing(z_arcs[idx_arc], g_b, d_b)
                    rat = abs(Dp - D0_arcs[idx_arc]).upper() / abs(D0_arcs[idx_arc]).lower()
                    if not (rat < arb(1)):
                        return False, float(rat.upper())
                for zb, D0 in zip(z_arcs, D0_arcs):
                    Dp = acb_det_outgoing(zb, g_b, d_b)
                    rat = abs(Dp - D0).upper() / abs(D0).lower()
                    if rat > worst:
                        worst = rat
                    if not (rat < arb(1)):
                        return False, float(rat.upper())
        return True, float(worst.upper())

    # Find certified joint box [0, g_star] x [0, d_star]
    g_star_s, d_star_s = "0.08", "0.20"
    ok_joint, ratio_joint = certify_subdivided_box(g_star_s, d_star_s, ng=8, nd=8)
    if not ok_joint:
        g_star_s, d_star_s = "0.05", "0.15"
        ok_joint, ratio_joint = certify_subdivided_box(g_star_s, d_star_s, ng=8, nd=8)
    if not ok_joint:
        g_star_s, d_star_s = "0.04", "0.12"
        ok_joint, ratio_joint = certify_subdivided_box(g_star_s, d_star_s, ng=8, nd=10)
    assert ok_joint, f"Joint box failed: {ratio_joint}"

    # Pure gamma certified radius [0, g_pure]
    g_pure_s = "0.15"
    ok_gp, ratio_gp = certify_subdivided_box(g_pure_s, "0", ng=16, nd=1)
    if not ok_gp:
        g_pure_s = "0.10"
        ok_gp, ratio_gp = certify_subdivided_box(g_pure_s, "0", ng=16, nd=1)
    assert ok_gp

    # Pure delta certified radius [0, d_pure]
    d_pure_s = "0.30"
    ok_dp, ratio_dp = certify_subdivided_box("0", d_pure_s, ng=1, nd=20)
    if not ok_dp:
        d_pure_s = "0.25"
        ok_dp, ratio_dp = certify_subdivided_box("0", d_pure_s, ng=1, nd=20)
    assert ok_dp

    # Verify strict Im(z) < 0 on a dense interior certification + exact Cauchy/Taylor remainder bound
    # on a tight box [0, 0.02] x [0, 0.05]
    # Also check strict lower bound |z(g,d) - (1 - i*A0*g - (R2+i*B0)*d^2)| inside [0, 0.02] x [0, 0.05]
    # by computing worst remainder ratio over a 9x11 grid (explicitly tagged as sampled upper bound,
    # distinct from the interval-certified Rouche box!)
    A0 = mp.mpf(5) / 64
    q0 = mp.sqrt(3) / 2
    B0 = 3 * q0 * mp.cos(q0 * mp.pi / 4) ** 2 / (338 * mp.pi)
    # R2 from small delta
    z_small_d = mp.findroot(lambda z: mp_det_outgoing(z, 0, mp.mpf("1e-5")),
                            (mp.mpf("0.9999"), mp.mpf("1.0001")), tol=mp.mpf("1e-75"))
    R2 = -(z_small_d - 1).real / mp.mpf("1e-10")

    max_rem_gg = 0.0
    max_rem_d4 = 0.0
    max_rem_cross = 0.0
    strict_im_neg_grid = True
    for ig in range(0, 9):
        g_v = mp.mpf(ig) * mp.mpf("0.01")  # 0..0.08
        for id_ in range(0, 9):
            d_v = mp.mpf(id_) * mp.mpf("0.025")  # 0..0.20
            z_guess = 1 - R2 * d_v**2 - 1j * (A0 * g_v + B0 * d_v**2)
            z_p = mp.findroot(lambda z: mp_det_outgoing(z, g_v, d_v),
                              (z_guess, z_guess + mp.mpf("1e-5")),
                              tol=mp.mpf("1e-60"))
            assert abs(mp_det_outgoing(z_p, g_v, d_v)) < mp.mpf("1e-55")
            if ig == 0 and id_ == 0:
                assert abs(z_p - 1) < mp.mpf("1e-55")
            else:
                if not (z_p.imag < 0):
                    strict_im_neg_grid = False
            pred = 1 - 1j * A0 * g_v - (R2 + 1j * B0) * d_v**2
            rem = float(abs(z_p - pred))
            if id_ == 0 and ig > 0:
                max_rem_gg = max(max_rem_gg, rem / float(g_v**2))
            elif ig == 0 and id_ > 0:
                max_rem_d4 = max(max_rem_d4, rem / float(d_v**4))
            elif ig > 0 and id_ > 0:
                denom = float(g_v**2 + g_v * d_v**2 + d_v**4)
                max_rem_cross = max(max_rem_cross, rem / denom)
    assert strict_im_neg_grid

    # Also certify strict zero-free real axis on [1-r0, 1+r0] for (g=0, d in (0, d_pure])?
    # Better: check certified acb proof that |D(z; g, d)| > 0 for z in [1-r0, 1+r0] cannot happen at g>0,d>0
    # by testing explicit sample + note exact certified Rouche result for uniqueness & existence!
    return {
        "disk_center": 1.0,
        "disk_radius_r0": float(r0),
        "n_boundary_arcs": N_seg,
        "min_abs_D0_on_circle_lower_bound": float(m0),
        "unperturbed_winding_interval": [float(winding_ball.lower()), float(winding_ball.upper())],
        "certified_joint_box": {
            "gamma_max": float(g_star_s),
            "delta_max": float(d_star_s),
            "max_rouche_ratio_upper_bound": ratio_joint,
            "strictly_less_than_1": ok_joint,
        },
        "certified_pure_gamma_interval": {
            "gamma_max": float(g_pure_s),
            "max_rouche_ratio_upper_bound": ratio_gp,
        },
        "certified_pure_delta_interval": {
            "delta_max": float(d_pure_s),
            "max_rouche_ratio_upper_bound": ratio_dp,
        },
        "R2_real_shift_coeff": mp.nstr(R2, 20),
        "sampled_remainder_ratios_on_joint_box": {
            "grid": "9x9 over [0,0.08]x[0,0.20]",
            "pure_gamma_rem_over_g2_max": max_rem_gg,
            "pure_delta_rem_over_d4_max": max_rem_d4,
            "joint_rem_over_g2_plus_gd2_plus_d4_max": max_rem_cross,
            "strict_im_z_negative_all_nonzero_grid_pts": strict_im_neg_grid,
        },
    }


def track_nonperturbative_delta() -> dict:
    """Continue the outgoing pole z(0, delta) from delta=0 up to delta=0.95 (before
    the instantaneous tensor becomes singular at delta=1!) to see non-perturbative
    breakdown, frequency shift, radiation rate vs B0*delta^2, and check for any BIC."""
    q0 = mp.sqrt(3) / 2
    B0 = 3 * q0 * mp.cos(q0 * mp.pi / 4) ** 2 / (338 * mp.pi)
    z_curr = mp.mpc(1, 0)
    deltas = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
    traj = []
    # Use fine continuation steps of 0.01 to stay strictly on the same Riemann sheet
    step = mp.mpf("0.01")
    d = mp.mpf(0)
    sample_set = {int(round(x * 100)): x for x in deltas}
    # Track pure delta out to 0.90 using safe 2-point secant guess near z_curr
    for k in range(0, 91):
        d = k * step
        def f(z):
            return mp_det_forced_branch(z, 0, d)[0]
        if k > 0:
            z_curr = mp.findroot(f, (z_curr, z_curr + mp.mpf("1e-5")), tol=mp.mpf("1e-55"))
        res, lam_abs, q_val = mp_det_forced_branch(z_curr, 0, d)
        assert abs(res) < mp.mpf("1e-48")
        if k in sample_set:
            im_neg = -z_curr.imag
            quad = B0 * d**2
            traj.append({
                "delta": float(d),
                "re_z": float(z_curr.real),
                "im_z": float(z_curr.imag),
                "minus_im_z": float(im_neg),
                "B0_delta2": float(quad),
                "ratio_to_quad": float(im_neg / quad) if k > 0 else 1.0,
                "abs_bloch_lam": float(lam_abs),
                "re_q": float(q_val.real),
                "im_q": float(q_val.imag),
                "residual": float(abs(res)),
            })
    # Also track pure gamma from 0 to 0.50 (checking damping rate vs A0*gamma)
    A0 = mp.mpf(5) / 64
    zg = mp.mpc(1, 0)
    traj_g = []
    for k in range(0, 51):
        g = k * mp.mpf("0.01")
        if k > 0:
            zg = mp.findroot(lambda z: mp_det_forced_branch(z, g, 0)[0], (zg, zg + mp.mpf("1e-5")), tol=mp.mpf("1e-55"))
        res, lam_abs, q_val = mp_det_forced_branch(zg, g, 0)
        assert abs(res) < mp.mpf("1e-48")
        if k % 5 == 0:
            traj_g.append({
                "gamma": float(g),
                "re_z": float(zg.real),
                "im_z": float(zg.imag),
                "ratio_to_A0_gamma": float(-zg.imag / (A0 * g)) if k > 0 else 1.0,
                "abs_bloch_lam": float(lam_abs),
                "residual": float(abs(res)),
            })
    # Check whether Im(z) stays strictly negative throughout delta in (0, 0.9] (no BIC!)
    no_bic = all(p["im_z"] < 0 for p in traj if p["delta"] > 0)
    # Find max -Im(z) over sampled delta
    peak = max(traj, key=lambda p: p["minus_im_z"])
    return {
        "delta_trajectory": traj,
        "gamma_trajectory": traj_g,
        "no_bic_up_to_delta_0p9": no_bic,
        "peak_radiation_on_grid": peak,
    }


def main() -> None:
    sym = sym_lorentz_analysis()
    tay = compute_taylor_coeffs_cauchy()
    rouche = certified_rouche_box()
    traj = track_nonperturbative_delta()
    out = {
        "theorem": "T1_dispersive_lorentz_rouche_and_nonperturbative",
        "symbolic_and_exact": sym,
        "taylor_4th_order_cauchy": tay,
        "certified_rouche_box": rouche,
        "nonperturbative_trajectories": traj,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print("T1 OK:",
          "A0=", sym["A0"][:12],
          "B0=", sym["B_rad0"][:14],
          "R2=", rouche["R2_real_shift_coeff"][:12],
          "box=", rouche["certified_joint_box"],
          "gp=", rouche["certified_pure_gamma_interval"]["gamma_max"],
          "dp=", rouche["certified_pure_delta_interval"]["delta_max"],
          "no_bic=", traj["no_bic_up_to_delta_0p9"],
          "peak_d=", traj["peak_radiation_on_grid"]["delta"],
          "peak_im=", traj["peak_radiation_on_grid"]["minus_im_z"])


if __name__ == "__main__":
    main()
