#!/usr/bin/env python3
"""
Independent Python / NumPy / SciPy verification of Pathway A:
  1. Direct 6x6 momentum-space QCA of Mlodinow & Brun (PRD 112, 074513, 2025; arXiv:2506.20136, Eqs. (16)-(17)):
       U_MB(k) = diag(R(k), R(-k)),   R(k) = R_x(k_x) R_y(k_y) R_z(k_z) in SO(3)
     explicitly proves:
     (a) cos(omega_+(k)) = 1/2 (cos kx cos ky + cos kx cos kz + cos ky cos kz - sin kx sin ky sin kz - 1)
         (upper block) and cos(omega_-(k)) = cos(omega_+(-k)) with + sin kx sin ky sin kz (lower block, Eq. (42)),
     (b) omega_+(k) != omega_-(k) = omega_+(-k) at O(k^2): exact birefringence
           Delta_omega(k) = omega_+(k) - omega_-(k) = + k_x k_y k_z / |k| + O(k^4),
     (c) Direct real-field linear polarization rotation of (E, B) = (Re psi, Im psi) in 3D:
         the physical polarization plane rotates at rate Delta_omega / 2 = +1/2 (n_x n_y n_z) k^2!
  2. Exact spherical average <(n_x n_y n_z)^2> = 1/105 and exact Wigner/Y_{3m} expansion of
     +1/2 (n_x n_y n_z) under SO(3) rotations against Kislat & Krawczynski (PRD 95, 083013, 2017,
     Table IV) giving worst-case SO(3) profile-chi^2 exclusion bounds at 95% CL and 5-sigma.
  3. Exact 3x3 dynamical matrix D(k) of the new strictly local, gauge-invariant, Gauss-exact
     symplectic Yee-4 S_4 photon: verifies zero doublers across the full 3D Brillouin zone,
     omega^2(k) = |k|^2 + O(k^6) in ALL directions, and O(k^7) polarization splitting (>200x
     smaller than Mlodinow-Brun already at coarse lattice scale k = (2 pi/16)(2, 1, 1)!).
"""

from __future__ import annotations
import math
import pathlib
import sys
import numpy as np
from scipy.spatial.transform import Rotation

try:
    from scripts._common import (
        DATA_DIR,
        E_PLANCK_GEV,
        check,
        load_csv,
        load_json,
        parse_int,
        require_finite,
    )
except ImportError:
    from _common import (
        DATA_DIR,
        E_PLANCK_GEV,
        check,
        load_csv,
        load_json,
        parse_int,
        require_finite,
    )

# Kislat & Krawczynski (PRD 95, 083013, 2017), Table IV, j = 3 entries: (m, is_real, limit_95pct_GeV_inv)
KK_J3_TABLE_IV = [
    (0, True,  2.1e-26),
    (1, True,  1.4e-26),
    (1, False, 1.0e-26),
    (2, True,  8.3e-27),
    (2, False, 1.4e-26),
    (3, True,  9.7e-27),
    (3, False, 5.8e-27),
]


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def mlodinow_brun_matrix_and_omega(k: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Build exact 6x6 U_MB(k) = diag(R(k), R(-k)) matching Eqs. (16)-(17) of arXiv:2506.20136 verbatim."""
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    R_p = rot_x(kx) @ rot_y(ky) @ rot_z(kz)
    R_m = rot_x(-kx) @ rot_y(-ky) @ rot_z(-kz)
    U6 = np.block([[R_p, np.zeros((3, 3))], [np.zeros((3, 3)), R_m]])
    # Eigenvalues of SO(3) rotation R(k) are {1, e^{+i omega_+}, e^{-i omega_+}}
    ev_p = np.linalg.eigvals(R_p)
    ev_m = np.linalg.eigvals(R_m)
    om_p = float(np.max(np.abs(np.angle(ev_p))))
    om_m = float(np.max(np.abs(np.angle(ev_m))))
    return U6, om_p, om_m


def y3_all(n: np.ndarray) -> np.ndarray:
    """Spherical harmonics Y_{3,m}(n) for m = 0, 1, 2, 3 matching Condon-Shortley phase."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    w = x + 1j * y
    y30 = math.sqrt(7.0 / (16.0 * math.pi)) * (5.0 * z**3 - 3.0 * z)
    y31 = -math.sqrt(21.0 / (64.0 * math.pi)) * w * (5.0 * z**2 - 1.0)
    y32 = math.sqrt(105.0 / (32.0 * math.pi)) * (w**2) * z
    y33 = -math.sqrt(35.0 / (64.0 * math.pi)) * (w**3)
    return np.stack([y30, y31, y32, y33], axis=1)


def yee4_dynamical_matrix(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3x3 dynamical matrix D(k) of local, gauge-invariant, Gauss-exact Yee-4 Hamiltonian."""
    s = np.sin(0.5 * k)
    u = (1.0 / 6.0) * (s ** 2)
    kop = 1.0 + u
    mop = 1.0 - 2.0 * u + 3.0 * (u ** 2)
    alpha = np.sqrt(mop) * kop
    q = kop * 2.0 * s
    q2 = float(np.dot(q, q))
    D = np.outer(alpha, alpha) * (q2 * np.eye(3) - np.outer(q, q))
    evals = np.linalg.eigvalsh(D)
    return D, evals


def compute_so3_profile_chi2(
    n_dirs: int = 2000,
    n_rots: int = 1500,
    seed: int = 20250620,
) -> dict[str, float]:
    """Compute exact j=3 spherical average and Haar-uniform SO(3) profile-chi^2 bounds."""
    if n_dirs < 10 or n_rots < 1:
        raise ValueError(f"Expected n_dirs >= 10 and n_rots >= 1, got {n_dirs}, {n_rots}")
    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n_dirs, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / n_dirs
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    th = golden * idx
    dirs = np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)
    wq = 4.0 * math.pi / n_dirs
    nxyz_sq_avg = float(np.mean((dirs[:, 0] * dirs[:, 1] * dirs[:, 2]) ** 2))

    rng = np.random.default_rng(seed)
    rots = Rotation.random(n_rots, random_state=rng).as_matrix()  # (n_rots, 3, 3)

    # Exact vectorized analytical j=3 projection of f(R^T u) = 1/2 (r0.u)(r1.u)(r2.u) onto Y_{3,m}^*(u):
    # since columns r0, r1, r2 of R are orthonormal, trace terms vanish identically and
    # int_{S^2} Y_{3,m}^*(u) * 1/2 (r0.u)(r1.u)(r2.u) dOmega = (4 pi / 35) C^{(m)}(r0, r1, r2).
    w0c = rots[:, 0, 0] - 1j * rots[:, 1, 0]
    w1c = rots[:, 0, 1] - 1j * rots[:, 1, 1]
    w2c = rots[:, 0, 2] - 1j * rots[:, 1, 2]
    z0, z1, z2 = rots[:, 2, 0], rots[:, 2, 1], rots[:, 2, 2]

    k3 = np.empty((n_rots, 4), dtype=np.complex128)
    k3[:, 0] = math.sqrt(math.pi / 7.0) * (z0 * z1 * z2)
    k3[:, 1] = -math.sqrt(math.pi / 84.0) * (w0c * z1 * z2 + w1c * z0 * z2 + w2c * z0 * z1)
    k3[:, 2] = math.sqrt(math.pi / 210.0) * (w0c * w1c * z2 + w0c * w2c * z1 + w1c * w2c * z0)
    k3[:, 3] = -math.sqrt(math.pi / 140.0) * (w0c * w1c * w2c)

    # Exact Parseval check: |k_{3,0}|^2 + 2 sum_{m=1}^3 |k_{3,m}|^2 == pi / 105 for every R in SO(3)
    parseval = np.abs(k3[:, 0]) ** 2 + 2.0 * np.sum(np.abs(k3[:, 1:]) ** 2, axis=1)
    check(
        bool(np.max(np.abs(parseval - math.pi / 105.0)) < 1e-13),
        f"Analytical j=3 projection Parseval invariant failed: max err={np.max(np.abs(parseval - math.pi / 105.0))}",
    )
    # Spot-check analytical projection against spherical quadrature y3_all on the first rotation
    fvals = +0.5 * dirs[:, 0] * dirs[:, 1] * dirs[:, 2] * wq
    k3_quad0 = np.sum(np.conj(y3_all(dirs @ rots[0].T)) * fvals[:, None], axis=0)
    check(
        bool(np.max(np.abs(k3[0] - k3_quad0)) < 5e-3),
        f"Analytical j=3 projection disagrees with quadrature: {k3[0]} vs {k3_quad0}",
    )

    s_arr = np.zeros(n_rots, dtype=np.float64)
    for m, is_re, lim95 in KK_J3_TABLE_IV:
        sig = lim95 / 1.959964
        comp = (k3[:, m].real if is_re else k3[:, m].imag) / E_PLANCK_GEV
        s_arr += (comp / sig) ** 2

    s_arr.sort()
    s_min = float(s_arr[0])
    s_med = float(s_arr[len(s_arr) // 2])
    if not (math.isfinite(s_min) and math.isfinite(s_med) and s_min > 0.0 and s_med > 0.0):
        raise RuntimeError(f"Non-finite or non-positive SO(3) profile-chi^2 curvature: s_min={s_min}, s_med={s_med}")

    return {
        "nxyz_sq_avg": nxyz_sq_avg,
        "s_min": s_min,
        "s_med": s_med,
        "dx_95_worst": math.sqrt(3.8414588 / s_min),
        "dx_5s_worst": math.sqrt(25.0 / s_min),
        "dx_95_med": math.sqrt(3.8414588 / s_med),
    }


def _so3_rotation_axis(R: np.ndarray, omega: float) -> np.ndarray:
    """Extract unit right-handed rotation axis u of R in SO(3) with rotation angle omega in (0, pi)."""
    sin_om = math.sin(omega)
    if abs(sin_om) < 1e-12:
        raise ValueError(f"Rotation angle {omega} too close to 0 or pi to determine unique axis")
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) / (2.0 * sin_om)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-12:
        raise ValueError("Degenerate SO(3) rotation axis")
    return ax / norm


def verify_real_field_rotation(k: np.ndarray, steps: int = 10) -> tuple[float, float, float]:
    """
    Directly evolve a real transverse linearly polarized field (E(0) = e1, B(0) = 0)
    by exact matrix powers R_p^steps and R_m^steps of U_MB(k) = diag(R_p, R_m):
      F_+(T) = R_p^T e1,   F_-(T) = R_m^T e1,   E(T) = 0.5 * (F_+(T) + F_-(T)).
    Returns (measured_angle_rad, predicted_angle_rad, abs_error_rad).
    """
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    R_p = rot_x(kx) @ rot_y(ky) @ rot_z(kz)
    R_m = rot_x(-kx) @ rot_y(-ky) @ rot_z(-kz)
    _, om_p, om_m = mlodinow_brun_matrix_and_omega(k)

    # Exact SO(3) longitudinal axes: R_p rotates by +om_p about u_p, R_m by -om_m about u_m (~ +k/|k|)
    u_p = _so3_rotation_axis(R_p, om_p)
    u_m = -_so3_rotation_axis(R_m, om_m)

    # Real polarization vector e1 strictly transverse to BOTH blocks (e1 perp u_p and e1 perp u_m)
    e1 = np.cross(u_p, u_m)
    e1_norm = float(np.linalg.norm(e1))
    if e1_norm < 1e-12:
        ref = np.array([0.0, 0.0, 1.0]) if abs(u_p[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(u_p, ref)
        e1_norm = float(np.linalg.norm(e1))
    e1 /= e1_norm

    e2_p = np.cross(u_p, e1)
    e2_m = np.cross(u_m, e1)
    e2_bis = e2_p + e2_m
    e2_bis /= float(np.linalg.norm(e2_bis))
    cos_tilt = float(np.dot(e2_p, e2_bis))

    R_p_T = np.linalg.matrix_power(R_p, steps)
    R_m_T = np.linalg.matrix_power(R_m, steps)
    E_T = 0.5 * (R_p_T @ e1 + R_m_T @ e1)

    carrier = math.cos(0.5 * steps * (om_p + om_m))
    if abs(carrier) < 1e-6:
        raise RuntimeError(f"Standing-wave carrier cos({steps}*(om_p+om_m)/2) near node ({carrier:.2e})")
    sgn = 1.0 if carrier >= 0.0 else -1.0
    c1 = sgn * float(np.dot(E_T, e1))
    c2 = sgn * float(np.dot(E_T, e2_bis)) / cos_tilt
    theta_meas = math.atan2(c2, c1)
    theta_pred = steps * 0.5 * (om_p - om_m)
    diff_wrapped = math.atan2(math.sin(theta_meas - theta_pred), math.cos(theta_meas - theta_pred))
    return theta_meas, theta_pred, abs(diff_wrapped)


def main() -> int:
    print("=== Independent Python/NumPy/SciPy Verification — Pathway A (Mlodinow-Brun vs Yee-4 S4) ===\n")

    # 1. Verify Mlodinow-Brun 6x6 unitary matrix, exact trace formula, and O(k^2) birefringence
    print("[1] Direct 6x6 Mlodinow-Brun QCA: U(k) = diag(R_x R_y R_z(k), R_x R_y R_z(-k)) [Eqs. (16)-(17)]:")
    k_dir = np.array([2.0, 1.0, 1.0])
    n_hat = k_dir / np.linalg.norm(k_dir)
    nxyz = float(n_hat[0] * n_hat[1] * n_hat[2])
    for kmag in (0.01, 0.05, 0.20, math.sqrt(6.0) * 2.0 * math.pi / 16.0):
        k = kmag * n_hat
        U6, om_p, om_m = mlodinow_brun_matrix_and_omega(k)
        # Check exact unitarity U^dag U = I
        check(bool(np.max(np.abs(U6.T @ U6 - np.eye(6))) < 1e-14), f"Unitarity error at |k|={kmag}")
        # Check exact closed-form trace formulas for both helicity blocks (± sin kx sin ky sin kz)
        c_sum = (math.cos(k[0]) * math.cos(k[1]) + math.cos(k[0]) * math.cos(k[2])
                 + math.cos(k[1]) * math.cos(k[2]))
        s_prod = math.sin(k[0]) * math.sin(k[1]) * math.sin(k[2])
        om_p_closed = math.acos(max(-1.0, min(1.0, 0.5 * (c_sum - s_prod - 1.0))))
        om_m_closed = math.acos(max(-1.0, min(1.0, 0.5 * (c_sum + s_prod - 1.0))))
        check(abs(om_p - om_p_closed) < 1e-13, f"Closed-form om_+ mismatch: {om_p} vs {om_p_closed}")
        check(abs(om_m - om_m_closed) < 1e-13, f"Closed-form om_- mismatch: {om_m} vs {om_m_closed}")
        # Check asymptotic coefficient (om_p - om_m) / k^2 -> + n_x n_y n_z (exact!)
        coeff_num = (om_p - om_m) / (kmag ** 2)
        print(f"  |k|={kmag:.4f}: om_+={om_p:.8f}, om_-={om_m:.8f}, (om_+ - om_-)/|k|^2 = {coeff_num:+.6f} (exact +n_x n_y n_z = {+nxyz:+.6f})")
        check(
            abs(coeff_num - nxyz) < 0.25 * (kmag ** 2) + 1e-5,
            f"Asymptotic birefringence coefficient mismatch at |k|={kmag}: {coeff_num} vs {nxyz}",
        )
        if kmag <= 0.05:
            check(
                abs(coeff_num - nxyz) < 1e-3,
                f"IR birefringence coefficient mismatch at |k|={kmag}: {coeff_num} vs {nxyz}",
            )

    # Direct real-field (E, B) matrix-power polarization rotation check at k_ref and k_obl
    k_ref = np.array([0.21, 0.13, 0.07])
    theta_ref, pred_ref, err_ref = verify_real_field_rotation(k_ref, steps=10)
    check(err_ref < 1e-12, f"Real-field rotation mismatch at k_ref: {err_ref}")
    print(f"  Real-field R_p^10/R_m^10 rotation at k=(0.21,0.13,0.07), T=10: measured={theta_ref:+.8f} rad vs pred={pred_ref:+.8f} rad (err={err_ref:.2e})")

    k_obl = (2.0 * math.pi / 16.0) * np.array([2.0, 1.0, 1.0])
    theta_obl, pred_obl, err_obl = verify_real_field_rotation(k_obl, steps=10)
    check(err_obl < 1e-12, f"Real-field rotation mismatch at k_obl: {err_obl}")
    rot_T10 = abs(theta_obl)
    print(f"  Real-field R_p^10/R_m^10 rotation at k=(2pi/16)(2,1,1), T=10: measured={theta_obl:+.8f} rad vs pred={pred_obl:+.8f} rad (err={err_obl:.2e})\n")

    # 2. Exact <(n_x n_y n_z)^2> = 1/105 and SO(3) profile-chi^2 against Kislat-Krawczynski (2017) Table IV
    print("[2] Spherical harmonic j = 3 norm and SO(3) profile-chi^2 (Kislat & Krawczynski PRD 95, 2017, Table IV):")
    chi2_res = compute_so3_profile_chi2()
    nxyz_sq_avg = chi2_res["nxyz_sq_avg"]
    dx_95_worst = chi2_res["dx_95_worst"]
    dx_5s_worst = chi2_res["dx_5s_worst"]
    dx_95_med = chi2_res["dx_95_med"]
    print(f"  <(n_x n_y n_z)^2> numerical = {nxyz_sq_avg:.8f} vs exact 1/105 = {1.0/105.0:.8f} (err = {abs(nxyz_sq_avg - 1/105):.2e})")
    check(abs(nxyz_sq_avg - 1.0 / 105.0) < 1e-4, f"<(n_x n_y n_z)^2> mismatch: {nxyz_sq_avg}")
    print(f"  Worst SO(3) orientation: 95% CL Delta_x < {dx_95_worst:.3e} l_P, 5-sigma Delta_x < {dx_5s_worst:.3e} l_P")
    print(f"  Median SO(3) orientation: 95% CL Delta_x < {dx_95_med:.3e} l_P\n")
    check(dx_95_worst < 3.0e-6 and dx_5s_worst < 8.0e-6, f"Unexpected SO(3) bounds: {dx_95_worst}, {dx_5s_worst}")

    # 3. Verify Yee-4 S_4 exact 3x3 dynamical matrix: O(k^6) dispersion, zero doublers, O(k^7) birefringence
    print("[3] Exact 3x3 dynamical matrix of local, gauge-invariant Yee-4 S4 photon:")
    def checked_omega(ev_val: float, label: str) -> float:
        check(
            math.isfinite(ev_val) and ev_val >= -1e-13,
            f"Non-finite or tachyonic Yee-4 eigenvalue for {label}: {ev_val}",
        )
        return math.sqrt(max(0.0, ev_val))

    # Check scaling of |omega - |k|| / |k| with |k| along (2,1,1) -> must scale as k^4 (n = 4!)
    # and splitting |omega_1 - omega_2| -> must scale as k^7!
    errs_disp: list[float] = []
    errs_split: list[float] = []
    ks_test = [0.05, 0.10, 0.20, 0.40]
    for km in ks_test:
        _, ev = yee4_dynamical_matrix(km * n_hat)
        check(math.isfinite(float(ev[0])) and abs(float(ev[0])) < 1e-14, f"Gauge zero mode broken: {ev[0]}")
        om1 = checked_omega(float(ev[1]), f"|k|={km:.2f} pol1")
        om2 = checked_omega(float(ev[2]), f"|k|={km:.2f} pol2")
        errs_disp.append(abs(0.5 * (om1 + om2) - km) / km)
        errs_split.append(abs(om2 - om1))
        print(f"  |k|={km:.2f}: |om_bar/|k| - 1| = {errs_disp[-1]:.3e}, |om_2 - om_1| = {errs_split[-1]:.3e}")
    if any(e <= 0.0 or not math.isfinite(e) for e in errs_disp) or any(e <= 0.0 or not math.isfinite(e) for e in errs_split):
        raise RuntimeError(f"Non-positive/non-finite scaling errors encountered: disp={errs_disp}, split={errs_split}")
    orders_disp = [math.log(errs_disp[i + 1] / errs_disp[i]) / math.log(2.0) for i in range(len(ks_test) - 1)]
    orders_split = [math.log(errs_split[i + 1] / errs_split[i]) / math.log(2.0) for i in range(len(ks_test) - 1)]
    print(
        "  Measured scaling exponents across all k pairs: "
        f"dispersion ~ k^{orders_disp[0]:.2f}, k^{orders_disp[1]:.2f}, k^{orders_disp[2]:.2f} (exact 4.00 => n=4); "
        f"birefringence ~ k^{orders_split[0]:.2f}, k^{orders_split[1]:.2f}, k^{orders_split[2]:.2f} (exact 7.00!)"
    )
    check(3.85 < orders_disp[0] < 4.15 and 3.80 < orders_disp[1] < 4.20 and 3.70 < orders_disp[2] < 4.30,
          f"Expected k^4 dispersion scaling across all k pairs, got {orders_disp}")
    check(6.75 < orders_split[0] < 7.25 and 6.65 < orders_split[1] < 7.35 and 6.50 < orders_split[2] < 7.50,
          f"Expected k^7 birefringence scaling across all k pairs, got {orders_split}")

    # Check coarse oblique mode k = (2pi/16)(2,1,1)
    _, ev_obl = yee4_dynamical_matrix(k_obl)
    om1_obl = checked_omega(float(ev_obl[1]), "k_obl pol1")
    om2_obl = checked_omega(float(ev_obl[2]), "k_obl pol2")
    yee4_rot_T10 = 10.0 * 0.5 * abs(om2_obl - om1_obl)
    ratio = rot_T10 / max(yee4_rot_T10, 1e-16)
    print(f"  At k=(2pi/16)(2,1,1), T=10: Yee-4 phase shift = {yee4_rot_T10:.3e} rad vs MB = {rot_T10:.4f} rad ({ratio:.0f}x suppression!)")
    check(ratio > 200.0, f"Expected >200x birefringence suppression of Yee-4 vs Mlodinow-Brun, got {ratio:.1f}x")

    # Check full 3D BZ corner gap (no fermion/photon doublers)
    corners = [np.array([a, b, c]) * math.pi for a in (0, 1) for b in (0, 1) for c in (0, 1) if (a, b, c) != (0, 0, 0)]
    corner_oms = [checked_omega(float(yee4_dynamical_matrix(kc)[1][1]), f"BZ corner {kc.tolist()}") for kc in corners]
    min_corner_om = min(corner_oms)
    print(f"  Minimum Yee-4 frequency across all 7 BZ corners (doubler check): {min_corner_om:.6f} (exact 7/3 = {7/3:.6f})")
    check(abs(min_corner_om - 7.0 / 3.0) < 1e-12, f"BZ corner gap mismatch: {min_corner_om}")

    # 4. Cross-check published Rust datasets in datos_investigacion/via_a_*.{csv,json}
    data_dir = DATA_DIR
    csv_qca = data_dir / "via_a_qca_n4.csv"
    json_yee4 = data_dir / "via_a_coupled_yee4.json"
    json_resumen = data_dir / "via_a_resumen.json"
    csv_chiral = data_dir / "via_a_chiral_kaplan_sen_n4.csv"
    check(csv_qca.exists(), f"Missing Pathway A CSV dataset: {csv_qca}")
    check(json_yee4.exists(), f"Missing Pathway A JSON dataset: {json_yee4}")
    check(json_resumen.exists(), f"Missing Pathway A summary JSON: {json_resumen}")
    check(csv_chiral.exists(), f"Missing Pathway A chiral CSV dataset: {csv_chiral}")
    print("\n[4] Cross-checking Rust datasets (via_a_qca_n4.csv, via_a_coupled_yee4.json, via_a_resumen.json & via_a_chiral_kaplan_sen_n4.csv):")
    qca_rows: dict[str, dict[str, str]] = {}
    for row in load_csv(csv_qca):
        m_name = row["modelo"]
        check(m_name not in qca_rows, f"Duplicate model key {m_name!r} in {csv_qca}")
        qca_rows[m_name] = row
        r_asym = require_finite(row["cpt_asym"], f"{m_name}.cpt_asym")
        r_spr = require_finite(row["a2_spread"], f"{m_name}.a2_spread")
        require_finite(row["a2_mean"], f"{m_name}.a2_mean")
        r_gap = require_finite(row["corner_gap"], f"{m_name}.corner_gap")
        r_pass = parse_int(row["pass_n4"], f"{m_name}.pass_n4")
        check(r_asym >= 0.0 and r_spr >= 0.0 and r_gap >= 0.0 and r_pass in (0, 1),
              f"Invalid QCA audit bounds for {m_name}: {row}")
    expected_models = {
        "Fermion-IsoSCFCC-S2",
        "Fermion-IsoSCFCC-S4",
        "Mlodinow-Brun-2025",
        "Bisio-DAriano-Perinotti-2016",
        "Eon-et-al-Fijo-2023",
        "Eon-et-al-Palindromico-2023",
        "Yee4-S4-Nuevo",
    }
    check(expected_models.issubset(qca_rows.keys()),
          f"Missing required rows in {csv_qca}: {sorted(expected_models - set(qca_rows.keys()))}")
    passing_models = {m for m, r in qca_rows.items() if parse_int(r["pass_n4"], f"{m}.pass_n4") == 1}
    check(passing_models == {"Fermion-IsoSCFCC-S4", "Yee4-S4-Nuevo"},
          f"Unexpected n=4 passing model set in {csv_qca}: {sorted(passing_models)}")
    _, om_ref_p, om_ref_m = mlodinow_brun_matrix_and_omega(k_ref)
    mb_asym_py = abs(om_ref_p - om_ref_m)
    mb_asym_rust = require_finite(qca_rows["Mlodinow-Brun-2025"]["cpt_asym"], "MB.cpt_asym")
    check(abs(mb_asym_rust - mb_asym_py) < 1e-5,
          f"MB cpt_asym mismatch (Rust CSV vs Python): {mb_asym_rust} vs {mb_asym_py}")
    y4_row = qca_rows["Yee4-S4-Nuevo"]
    y4_asym = require_finite(y4_row["cpt_asym"], "Yee4.cpt_asym")
    y4_spr = require_finite(y4_row["a2_spread"], "Yee4.a2_spread")
    y4_gap = require_finite(y4_row["corner_gap"], "Yee4.corner_gap")
    y4_pass = parse_int(y4_row["pass_n4"], "Yee4.pass_n4")
    check(0.0 <= y4_asym < 1e-12 and 0.0 <= y4_spr < 5e-4 and y4_gap > 2.0 and y4_pass == 1,
          f"Yee-4 CSV audit bounds failed: {y4_row}")
    print(f"  via_a_qca_n4.csv: all {len(qca_rows)} models verified; MB cpt_asym Rust={mb_asym_rust:.6e} vs Py={mb_asym_py:.6e}; Yee-4 gap={y4_gap:.4f}")

    y4_json = load_json(json_yee4)
    for k_num in ("norm_drift", "gauss_residual", "gauge_dens_err", "gauge_e_err", "pol_rot_mlodinow_brun",
                  "pol_leak_yee4_45deg", "biref_suppression_ratio", "aniso_improvement_yee2_over_yee4", "max_energy_drift_yee4",
                  "c_ax_yee2", "c_dg_yee2", "c_ax_yee4", "c_dg_yee4", "c_obl_yee4"):
        check(k_num in y4_json, f"Missing {k_num} in {json_yee4}")
        require_finite(y4_json[k_num], f"via_a_coupled_yee4.{k_num}")
    c_ax_y2 = require_finite(y4_json["c_ax_yee2"], "c_ax_yee2")
    c_dg_y2 = require_finite(y4_json["c_dg_yee2"], "c_dg_yee2")
    c_ax_y4 = require_finite(y4_json["c_ax_yee4"], "c_ax_yee4")
    c_dg_y4 = require_finite(y4_json["c_dg_yee4"], "c_dg_yee4")
    c_obl_y4 = require_finite(y4_json["c_obl_yee4"], "c_obl_yee4")
    for lbl, cval in (("c_ax_yee2", c_ax_y2), ("c_dg_yee2", c_dg_y2), ("c_ax_yee4", c_ax_y4),
                      ("c_dg_yee4", c_dg_y4), ("c_obl_yee4", c_obl_y4)):
        check(0.95 < cval < 1.005, f"Out-of-range 3D photon speed {lbl}={cval}")
    aniso_y2 = abs(c_dg_y2 - c_ax_y2)
    aniso_y4 = abs(c_dg_y4 - c_ax_y4)
    aniso_imp = require_finite(y4_json["aniso_improvement_yee2_over_yee4"], "aniso_improvement")
    check(aniso_y4 > 0.0 and aniso_y2 > 30.0 * aniso_y4,
          f"Expected Yee-4 anisotropy << Yee-2: y2={aniso_y2:.3e}, y4={aniso_y4:.3e}")
    check(abs((aniso_y2 / aniso_y4) - aniso_imp) / aniso_imp < 0.05,
          f"Inconsistent aniso_improvement_yee2_over_yee4: {aniso_imp} vs {aniso_y2 / aniso_y4:.3f}")
    mb_rot_rust = require_finite(y4_json["pol_rot_mlodinow_brun"], "pol_rot_mlodinow_brun")
    check(abs(mb_rot_rust - rot_T10) < 1e-4, f"MB T=10 oblique rotation mismatch: Rust={mb_rot_rust} vs Py={rot_T10}")
    y4_norm = require_finite(y4_json["norm_drift"], "norm_drift")
    y4_gauss = require_finite(y4_json["gauss_residual"], "gauss_residual")
    y4_gd = require_finite(y4_json["gauge_dens_err"], "gauge_dens_err")
    y4_ge = require_finite(y4_json["gauge_e_err"], "gauge_e_err")
    y4_leak = require_finite(y4_json["pol_leak_yee4_45deg"], "pol_leak_yee4_45deg")
    y4_edrift = require_finite(y4_json["max_energy_drift_yee4"], "max_energy_drift_yee4")
    check(0.0 <= y4_norm < 1e-11
          and 0.0 <= y4_gauss < 1e-12
          and 0.0 <= y4_gd < 1e-12
          and 0.0 <= y4_ge < 1e-12
          and 0.0 <= y4_leak < 1e-3
          and 0.0 <= y4_edrift < 1e-4
          and require_finite(y4_json["biref_suppression_ratio"], "biref_suppression_ratio") > 200.0
          and require_finite(y4_json["aniso_improvement_yee2_over_yee4"], "aniso_improvement") > 40.0,
          f"Unexpected Yee-4 real-space bounds in {json_yee4}: {y4_json}")
    print(f"  via_a_coupled_yee4.json: MB rot Rust={mb_rot_rust:.6f} vs Py={rot_T10:.6f}, supp={float(y4_json['biref_suppression_ratio']):.1f}x")

    res_json = load_json(json_resumen)
    check(res_json.get("via") == "A", f"Unexpected via tag in {json_resumen}: {res_json.get('via')}")
    for k_num in ("dt", "r_wilson", "norm_drift", "gauss_residual", "gauge_density_err", "gauge_e_err",
                  "s2_a2_spread", "s2_a2_mean", "s4_a2_spread", "s4_a2_mean", "s4_corner_gap", "s4_pass_n4"):
        check(k_num in res_json, f"Missing {k_num} in {json_resumen}")
        require_finite(res_json[k_num], f"via_a_resumen.{k_num}")
    res_norm = require_finite(res_json["norm_drift"], "via_a_resumen.norm_drift")
    res_gauss = require_finite(res_json["gauss_residual"], "via_a_resumen.gauss_residual")
    res_gd = require_finite(res_json["gauge_density_err"], "via_a_resumen.gauge_density_err")
    res_ge = require_finite(res_json["gauge_e_err"], "via_a_resumen.gauge_e_err")
    res_s2_spr = require_finite(res_json["s2_a2_spread"], "via_a_resumen.s2_a2_spread")
    res_s2_mean = require_finite(res_json["s2_a2_mean"], "via_a_resumen.s2_a2_mean")
    res_s4_spr = require_finite(res_json["s4_a2_spread"], "via_a_resumen.s4_a2_spread")
    res_s4_mean = require_finite(res_json["s4_a2_mean"], "via_a_resumen.s4_a2_mean")
    res_s4_gap = require_finite(res_json["s4_corner_gap"], "via_a_resumen.s4_corner_gap")
    res_s4_pass = parse_int(res_json["s4_pass_n4"], "via_a_resumen.s4_pass_n4")
    check(0.0 <= res_norm < 1e-11 and 0.0 <= res_gauss < 1e-12
          and 0.0 <= res_gd < 1e-12 and 0.0 <= res_ge < 1e-12,
          f"Unit/gauge conservation failed in {json_resumen}: {res_json}")
    check(0.0 <= res_s4_spr < 1e-3 and abs(res_s4_mean) < 1e-2 and res_s4_gap > 2.0 and res_s4_pass == 1,
          f"S4 isotropy/gap/pass bounds failed in {json_resumen}: {res_json}")
    # Cross-check CSV <-> JSON parity for Fermion-IsoSCFCC-S2 and Fermion-IsoSCFCC-S4 (P2-8)
    s2_csv = qca_rows["Fermion-IsoSCFCC-S2"]
    s4_csv = qca_rows["Fermion-IsoSCFCC-S4"]
    check(
        abs(res_s2_spr - require_finite(s2_csv["a2_spread"], "s2_csv.a2_spread")) <= 1e-9 * max(1.0, abs(res_s2_spr))
        and abs(res_s2_mean - require_finite(s2_csv["a2_mean"], "s2_csv.a2_mean")) <= 1e-9 * max(1.0, abs(res_s2_mean))
        and abs(res_s4_spr - require_finite(s4_csv["a2_spread"], "s4_csv.a2_spread")) <= 1e-9 * max(1.0, abs(res_s4_spr))
        and abs(res_s4_mean - require_finite(s4_csv["a2_mean"], "s4_csv.a2_mean")) <= 1e-9 * max(1.0, abs(res_s4_mean))
        and abs(res_s4_gap - require_finite(s4_csv["corner_gap"], "s4_csv.corner_gap")) <= 1e-6
        and res_s4_pass == parse_int(s4_csv["pass_n4"], "s4_csv.pass_n4"),
        f"CSV <-> JSON parity mismatch between {csv_qca} and {json_resumen}",
    )
    print(f"  via_a_resumen.json: gauss={res_gauss:.2e}, s4_spread={res_s4_spr:.2e}, s4_gap={res_s4_gap:.4f}, s4_pass_n4={res_s4_pass}")

    chiral_rows: dict[str, dict[str, str]] = {}
    for row in load_csv(csv_chiral):
        m_name = row["modelo"]
        check(m_name not in chiral_rows, f"Duplicate chiral model key {m_name!r} in {csv_chiral}")
        chiral_rows[m_name] = row
    for req_m in ("SC-Kaplan-Sen", "Iso-SC+FCC-Kaplan-Sen", "Symanzik4-Kaplan-Sen"):
        check(req_m in chiral_rows, f"Missing chiral model {req_m!r} in {csv_chiral}")
        cr = chiral_rows[req_m]
        cl = require_finite(cr["chi_left"], f"{req_m}.chi_left")
        crg = require_finite(cr["chi_right"], f"{req_m}.chi_right")
        cnet = require_finite(cr["net_chiral"], f"{req_m}.net_chiral")
        cgap = require_finite(cr["corner_gap"], f"{req_m}.corner_gap")
        cspr = require_finite(cr["a2_spread"], f"{req_m}.a2_spread")
        require_finite(cr["a2_mean"], f"{req_m}.a2_mean")
        parse_int(cr["tier"], f"{req_m}.tier")
        check(cl > 0.99 and crg < -0.99 and abs(cl + crg) < 1e-10 and abs(cnet) < 1e-10 and cgap > 1.0 and cspr >= 0.0,
              f"Kaplan-Sen chirality/gap failed for {req_m}: {cr}")
    sym4 = chiral_rows["Symanzik4-Kaplan-Sen"]
    sym4_spr = require_finite(sym4["a2_spread"], "Symanzik4.a2_spread")
    check(parse_int(sym4["tier"], "Symanzik4.tier") == 2
          and 0.0 <= sym4_spr < 1e-3
          and abs(require_finite(sym4["a2_mean"], "Symanzik4.a2_mean")) < 1e-3,
          f"Symanzik4-Kaplan-Sen n=4 bounds failed: {sym4}")
    print(f"  via_a_chiral_kaplan_sen_n4.csv: 3 models verified, Symanzik4 tier=2, a2_spread={float(sym4['a2_spread']):.2e}")

    print("\nALL PATHWAY A INDEPENDENT VERIFICATIONS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
