#!/usr/bin/env python3
"""
Independent Python / SciPy verification of Pathway C (Two-Flavor Lattice Schwinger Model):
  H = (v_A/2) sum_r (c^dag_{A,r} c_{A,r+1} + h.c.)
    + (v_B/2) sum_r (c^dag_{B,r} c_{B,r+1} + h.c.)
    + J sum_{r=0}^{N_r-2} E_r^2,   E_r = sum_{j<=r} (n_{A,j} - n_{B,j})

Independently constructs the exact sparse Hamiltonian in the conserved U(1)_A x U(1)_B
half-filling sector (N_A = N_B = N_r/2) using scipy.sparse + scipy.sparse.linalg.eigsh,
computes the exact ground-state energy E_0, the infrared density-response speeds v_A^IR
and v_B^IR via independent Lanczos continued-fraction spectral poles, and cross-checks:
  1. Exact agreement with Rust/WASM CSV outputs in datos_investigacion/via_c_*.csv (< 1e-6).
  2. Exact convergence along the continuum trajectory J = 8 / N_r^2 (N_r = 6, 8) toward
     the bosonization geometric mean sqrt(v_A * v_B).
  3. Exact strong-coupling Schrieffer-Wolff mapping to the effective spin-1/2 XXZ chain
     with anisotropy Delta_eff = (v_A^2 + v_B^2) / (2 v_A v_B) > 1 for v_A != v_B.
"""

from __future__ import annotations
import itertools
import math
import pathlib
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from scripts._common import (
        DATA_DIR,
        check,
        load_csv,
        load_json,
        max_propagating_nan,
        parse_int,
        require_finite,
    )
except ImportError:
    from _common import (
        DATA_DIR,
        check,
        load_csv,
        load_json,
        max_propagating_nan,
        parse_int,
        require_finite,
    )


def exact_peschel_free_entropy(n_rungs: int) -> float:
    """Exact Peschel von Neumann half-chain entropy for 2 decoupled free-fermion open chains (J=0, half-filling)."""
    if isinstance(n_rungs, bool) or not isinstance(n_rungs, int) or n_rungs < 2 or n_rungs % 2 != 0:
        raise ValueError(f"n_rungs must be an even integer >= 2, got {n_rungs!r}")
    half = n_rungs // 2
    sites = np.arange(1, half + 1, dtype=np.float64)[:, None]
    modes = np.arange(1, half + 1, dtype=np.float64)[None, :]
    psi = math.sqrt(2.0 / (n_rungs + 1.0)) * np.sin(math.pi * sites * modes / (n_rungs + 1.0))
    corr = psi @ psi.T
    evals = np.clip(np.linalg.eigvalsh(corr), 0.0, 1.0)
    ent = 0.0
    for ev in evals:
        if 1e-15 < ev < 1.0 - 1e-15:
            ent -= float(ev * math.log(ev) + (1.0 - ev) * math.log(1.0 - ev))
    return 2.0 * ent


def build_sector_states(n_rungs: int) -> tuple[list[int], dict[int, int]]:
    if n_rungs < 2 or n_rungs % 2 != 0:
        raise ValueError(f"n_rungs must be an even integer >= 2, got {n_rungs}")
    half = n_rungs // 2
    states: list[int] = []
    idx_map: dict[int, int] = {}
    for comb in itertools.combinations(range(n_rungs), half):
        mask = 0
        for bit in comb:
            mask |= 1 << bit
        idx_map[mask] = len(states)
        states.append(mask)
    return states, idx_map


def build_schwinger_sparse(n_rungs: int, v_a: float, v_b: float, j_gauge: float) -> tuple[sp.csr_matrix, np.ndarray, list[int]]:
    states, idx_map = build_sector_states(n_rungs)
    d = len(states)
    occ = np.zeros((d, n_rungs), dtype=np.int8)
    for i, st in enumerate(states):
        for r in range(n_rungs):
            occ[i, r] = (st >> r) & 1

    # Single-species nearest-neighbor hopping matrix (sparse d x d)
    rows_h, cols_h = [], []
    for i, st in enumerate(states):
        for r in range(n_rungs - 1):
            b0 = (st >> r) & 1
            b1 = (st >> (r + 1)) & 1
            if b0 != b1:
                fl = st ^ (1 << r) ^ (1 << (r + 1))
                rows_h.append(i)
                cols_h.append(idx_map[fl])
    hop_1 = sp.csr_matrix((np.ones(len(rows_h), dtype=np.float64), (rows_h, cols_h)), shape=(d, d))
    eye_d = sp.eye(d, format="csr", dtype=np.float64)
    H = (0.5 * v_a) * sp.kron(hop_1, eye_d, format="csr") + (0.5 * v_b) * sp.kron(eye_d, hop_1, format="csr")

    if j_gauge != 0.0:
        # Exact diagonal electric energy J * sum_{r=0}^{N_r-2} (sum_{j<=r} (n_A,j - n_B,j))^2
        cum = np.cumsum(occ[:, :-1], axis=1, dtype=np.int32)  # (d, N_r - 1)
        # Vectorized pairwise squared difference over all (ia, ib)
        sq_norm = np.sum(cum * cum, axis=1, dtype=np.float64)  # (d,)
        e2_mat = sq_norm[:, None] + sq_norm[None, :] - 2.0 * (cum.astype(np.float64) @ cum.astype(np.float64).T)
        H = H + sp.diags(j_gauge * e2_mat.ravel(), format="csr")

    return H, occ, states


def lanczos_ir_speed(H: sp.csr_matrix, e0: float, gs: np.ndarray, occ: np.ndarray,
                     n_rungs: int, w_a: float, w_b: float, krylov: int = 48) -> tuple[float, float]:
    prof = np.cos(math.pi * (np.arange(n_rungs) + 1.0) / (n_rungs + 1.0))
    o_single = (occ.astype(np.float64) - 0.5) @ prof  # (d,)
    op_diag = (w_a * o_single[:, None] + w_b * o_single[None, :]).ravel()
    v0 = op_diag * gs
    v0 = v0 - np.dot(v0, gs) * gs
    n0 = np.linalg.norm(v0)
    if n0 < 1e-14:
        return 0.0, 0.0
    v0 /= n0

    # Full-reorthogonalized Lanczos tridiagonalization
    vs = [v0]
    alphas: list[float] = []
    betas: list[float] = []
    k_lim = min(krylov, H.shape[0])
    for j in range(k_lim):
        w = H @ vs[j]
        a = float(np.dot(vs[j], w))
        alphas.append(a)
        w = w - a * vs[j]
        if j > 0:
            w = w - betas[j - 1] * vs[j - 1]
        for vk in vs:
            w = w - float(np.dot(vk, w)) * vk
        b = float(np.linalg.norm(w))
        if b < 1e-12 or j + 1 == k_lim:
            break
        betas.append(b)
        vs.append(w / b)

    T = np.diag(alphas)
    if betas:
        T += np.diag(betas, 1) + np.diag(betas, -1)
    evals, evecs = np.linalg.eigh(T)
    weights = evecs[0, :] ** 2
    poles = [
        (float(ev - e0), float(wt))
        for ev, wt in zip(evals, weights, strict=True)
        if ev - e0 > 1e-5 and wt > 1e-4
    ]
    poles.sort(key=lambda t: t[0])
    clusters: list[list[float]] = []
    for wx, wt in poles:
        if clusters and abs(wx - clusters[-1][0]) <= 0.05:
            pnew = clusters[-1][1] + wt
            clusters[-1][0] = (clusters[-1][0] * clusters[-1][1] + wx * wt) / pnew
            clusters[-1][1] = pnew
        else:
            clusters.append([wx, wt])
    if not clusters:
        return 0.0, 0.0
    chosen = next((c[0] for c in clusters if c[1] >= 0.08), max(clusters, key=lambda c: c[1])[0])
    q_scale = 2.0 * math.sin(math.pi / (2.0 * (n_rungs + 1.0)))
    return chosen / q_scale, chosen


def verify_schrieffer_wolff_xxz(v_a: float, v_b: float, j_large: float = 50.0) -> tuple[float, float, float]:
    """
    Independently verifies the exact 2nd-order Schrieffer-Wolff effective Hamiltonian on 2 neutral
    rungs (dim = 4 neutral states |00,11>, |11,00>, |00,00>, |11,11> coupled to charged intermediate
    states with energy cost J) against H_eff = J_xy (S^+_1 S^-_2 + h.c.) + J_z S^z_1 S^z_2:
      J_xy = - v_A v_B / (2 J),   J_z = (v_A^2 + v_B^2) / (2 J)
      => |J_z / J_xy| = Delta_eff = (v_A^2 + v_B^2) / (2 v_A v_B).
    Wait: in the N_r = 2 half-filled sector (N_A=1, N_B=1, dim = 4), states are:
      |0>: |10>_A |10>_B  (neutral: n_A = n_B = (1,0), E_0 = 0)
      |1>: |01>_A |01>_B  (neutral: n_A = n_B = (0,1), E_0 = 0)
      |2>: |10>_A |01>_B  (charged: E_0 = +1, E_el = J)
      |3>: |01>_A |10>_B  (charged: E_0 = -1, E_el = J)
    Exact 4x4 matrix gives exact eigenvalues and exact effective splitting vs SW formula!
    """
    wa, wb = 0.5 * v_a, 0.5 * v_b
    H4 = np.array([
        [0.0, 0.0, wb, wa],
        [0.0, 0.0, wa, wb],
        [wb,  wa,  j_large, 0.0],
        [wa,  wb,  0.0, j_large],
    ], dtype=np.float64)
    evals = np.linalg.eigvalsh(H4)
    # Low-energy doublet energies in neutral sector (|10,10>, |01,01>):
    # Exact 2nd-order SW gives:
    #   H_eff = -(1/J) [[wa^2 + wb^2, 2 wa wb], [2 wa wb, wa^2 + wb^2]]
    # Eigenvalues: E_sym = -(wa + wb)^2 / J = -(v_A + v_B)^2 / (4 J),
    #              E_anti = -(wa - wb)^2 / J = -(v_A - v_B)^2 / (4 J),
    # Splitting E_anti - E_sym = v_A v_B / J = 2 |J_xy|, while diagonal energy shift vs |11,11> is
    # E_diag = -(v_A^2 + v_B^2)/(4 J) => J_z = (v_A^2 + v_B^2)/(2 J) => Delta_eff = (v_A^2+v_B^2)/(2 v_A v_B)!
    # In H_XXZ = J_perp (S^x_1 S^x_2 + S^y_1 S^y_2) + J_z (S^z_1 S^z_2 - 1/4):
    #   S^x S^x + S^y S^y = (1/2)(S^+ S^- + S^- S^+) has eigenvalues +/- 1/2 on the singlet/triplet,
    #   so E_anti - E_sym = J_perp, while -(E_sym + E_anti) = J_z!
    e_sym_num, e_anti_num = float(evals[0]), float(evals[1])
    j_perp_num = e_anti_num - e_sym_num
    j_z_num = -(e_sym_num + e_anti_num)
    delta_num = j_z_num / j_perp_num
    delta_exact = (v_a * v_a + v_b * v_b) / (2.0 * v_a * v_b)
    return delta_num, delta_exact, abs(delta_num - delta_exact)


def verify_cft_scaling_csv(csv_cft: pathlib.Path) -> tuple[int, float]:
    """Validate via_c_cft_scaling.csv against exact Peschel entropy, rejecting duplicate N_r rows."""
    check(csv_cft.exists(), f"Missing mandatory CFT scaling dataset: {csv_cft}")
    max_peschel_err = 0.0
    seen_nr_cft: set[int] = set()
    for row in load_csv(csv_cft):
        nr_cft = parse_int(row["N_r"], "cft.N_r")
        check(nr_cft not in seen_nr_cft, f"Duplicate N_r={nr_cft} in {csv_cft}")
        seen_nr_cft.add(nr_cft)
        l_sites = parse_int(row["L_sites"], f"cft(N_r={nr_cft}).L_sites")
        check(l_sites == 2 * nr_cft and l_sites > 0, f"Inconsistent L_sites={l_sites} for N_r={nr_cft}")
        s_rust = require_finite(row["S_J0_exact"], f"cft(N_r={nr_cft}).S_J0_exact")
        s_j25_sym = require_finite(row["S_J25_sym_c1"], f"cft(N_r={nr_cft}).S_J25_sym_c1")
        s_j1_asym = require_finite(row["S_J1_asym"], f"cft(N_r={nr_cft}).S_J1_asym")
        s_j25_neel = require_finite(row["S_J25_asym_neel"], f"cft(N_r={nr_cft}).S_J25_asym_neel")
        check(
            s_rust > s_j1_asym > s_j25_sym > 0.0 and s_j25_neel > 0.0,
            f"Unexpected CFT entropy ordering at N_r={nr_cft}: {row}",
        )
        s_py = exact_peschel_free_entropy(nr_cft)
        check(math.isfinite(s_py), f"Non-finite Peschel S_Py at N_r={nr_cft}: {s_py!r}")
        err_s = abs(s_py - s_rust)
        max_peschel_err = max_propagating_nan(max_peschel_err, err_s)
        print(f"  N_r={nr_cft:2d} (L={l_sites:2d}): S_Py={s_py:.6f} vs S_Rust={s_rust:.6f} (diff={err_s:.2e})")
    check(len(seen_nr_cft) >= 4, f"Expected at least 4 unique N_r rows in {csv_cft}, got {len(seen_nr_cft)}")
    check(
        math.isfinite(max_peschel_err) and max_peschel_err < 1e-5,
        f"Peschel S_J0_exact mismatch exceeded 1e-5: {max_peschel_err}",
    )
    return len(seen_nr_cft), max_peschel_err


def verify_via_c_primary_artifacts(data_dir: pathlib.Path, v_a: float = 1.0, v_b: float = 0.45) -> None:
    """Validate mandatory primary Pathway C artifacts: via_c_schwinger2f.csv and via_c_resumen.json."""
    v_geom = math.sqrt(v_a * v_b)
    csv_primary = data_dir / "via_c_schwinger2f.csv"
    check(csv_primary.exists(), f"Missing primary Schwinger 2f dataset: {csv_primary}")
    rows = load_csv(csv_primary)
    check(len(rows) >= 5, f"Expected >= 5 rows in {csv_primary}, got {len(rows)}")
    seen_j: set[float] = set()
    parsed_rows: list[tuple[float, float, float, float, float, float]] = []
    for row in rows:
        jg = require_finite(row["J"], "schwinger2f.J")
        va = require_finite(row["vA_IR"], f"schwinger2f(J={jg}).vA_IR")
        vb = require_finite(row["vB_IR"], f"schwinger2f(J={jg}).vB_IR")
        mis = require_finite(row["mismatch"], f"schwinger2f(J={jg}).mismatch")
        om = require_finite(row["omega_sym"], f"schwinger2f(J={jg}).omega_sym")
        e0 = require_finite(row["E0"], f"schwinger2f(J={jg}).E0")
        j_key = round(jg, 6)
        check(j_key not in seen_j, f"Duplicate J={jg} in {csv_primary}")
        seen_j.add(j_key)
        check(jg >= 0.0 and va > 0.0 and vb > 0.0 and om > 0.0 and e0 < 0.0,
              f"Invalid physical bounds at J={jg} in {csv_primary}: {row}")
        expected_mis = 2.0 * abs(va - vb) / (va + vb)
        check(
            abs(mis - expected_mis) < 1e-4,
            f"Inconsistent mismatch formula at J={jg} in {csv_primary}: {mis} vs 2|vA-vB|/(vA+vB)={expected_mis:.6f}",
        )
        if abs(jg) < 1e-9:
            check(abs(va - v_a) < 1e-5 and abs(vb - v_b) < 1e-5,
                  f"Free-limit mismatch in {csv_primary}: vA={va}, vB={vb}")
            check(mis > 0.5, f"Expected large free-limit mismatch at J=0 in {csv_primary}: {mis}")
        else:
            check(0.0 <= mis < 1e-2, f"Expected IR synchronization (mismatch < 1e-2) at J={jg} in {csv_primary}: {mis}")
        parsed_rows.append((jg, va, vb, mis, om, e0))
    check(0.0 in seen_j, f"Missing J=0.0 baseline row in {csv_primary}")
    parsed_rows.sort(key=lambda r: r[0])
    for prev, nxt in zip(parsed_rows, parsed_rows[1:]):
        check(nxt[5] > prev[5], f"Expected E0 strictly increasing with J in {csv_primary}: {prev} -> {nxt}")

    json_primary = data_dir / "via_c_resumen.json"
    check(json_primary.exists(), f"Missing primary Pathway C summary JSON: {json_primary}")
    doc = load_json(json_primary)
    for str_key in ("schema_version", "crate_version", "git_sha"):
        val = doc.get(str_key)
        check(isinstance(val, str) and len(val.strip()) > 0, f"Invalid {str_key} in {json_primary}: {val!r}")
    check(doc.get("via") == "C", f"Unexpected via tag in {json_primary}: {doc.get('via')!r}")
    nr_ex = parse_int(doc["n_rungs_exact"], "via_c_resumen.n_rungs_exact")
    check(nr_ex == 10, f"Unexpected n_rungs_exact in {json_primary}: {nr_ex}")
    va_j = require_finite(doc["v_a"], "via_c_resumen.v_a")
    vb_j = require_finite(doc["v_b"], "via_c_resumen.v_b")
    vg_j = require_finite(doc["v_geom_pred"], "via_c_resumen.v_geom_pred")
    xxz_e = require_finite(doc["u1_dmrg_xxz_e"], "via_c_resumen.u1_dmrg_xxz_e")
    mpo_err = require_finite(doc["mpo6_exact_err"], "via_c_resumen.mpo6_exact_err")
    c_j0 = require_finite(doc["c_eff_j0"], "via_c_resumen.c_eff_j0")
    c_j10 = require_finite(doc["c_eff_j10"], "via_c_resumen.c_eff_j10")
    check(abs(va_j - v_a) < 1e-6 and abs(vb_j - v_b) < 1e-6, f"Bare velocities mismatch in {json_primary}: ({va_j}, {vb_j})")
    check(abs(vg_j - v_geom) < 1e-5, f"v_geom_pred mismatch in {json_primary}: {vg_j} vs {v_geom}")
    check(-0.45 < xxz_e < -0.30 and 0.0 <= mpo_err < 1e-12,
          f"Invalid DMRG/MPO metrics in {json_primary}: xxz={xxz_e}, mpo_err={mpo_err}")
    check(1.8 < c_j0 < 2.6 and 0.8 < c_j10 < 1.8 and (c_j0 - c_j10) > 0.5,
          f"Expected central-charge drop c_eff(J=0) ~ 2 -> c_eff(J=1) ~ 1 in {json_primary}: {c_j0} vs {c_j10}")


def exact_qed_1loop_photon_rg_factor() -> float:
    """Exact 1-loop N_f = 1 QED RG suppression factor (alpha_IR / alpha_UV)^4 from m_e to E_Planck."""
    alpha_ir = 1.0 / 137.035999
    e_planck_gev = 1.22089e19
    m_e_gev = 5.1099895e-4
    ln_ratio = math.log(e_planck_gev / m_e_gev)
    alpha_uv_qed1 = alpha_ir / (1.0 - (2.0 * alpha_ir / (3.0 * math.pi)) * ln_ratio)
    return (alpha_ir / alpha_uv_qed1) ** 4


def verify_via_c_tdvp_summary(json_tdvp: pathlib.Path) -> tuple[int, int, float, float, float]:
    """Validate via_c_tdvp_resumen.json including algebraic consistency of mismatch_LC_*."""
    check(json_tdvp.exists(), f"Missing TDVP summary JSON: {json_tdvp}")
    tdvp_doc = load_json(json_tdvp)
    check(tdvp_doc.get("via") == "C-TDVP-BKT", f"Unexpected via tag in {json_tdvp}: {tdvp_doc.get('via')}")
    for key in (
        "nr_tdvp",
        "l_sites",
        "chi_tdvp",
        "vA_LC_J0",
        "vB_LC_J0",
        "mismatch_LC_J0",
        "vA_LC_J050",
        "vB_LC_J050",
        "mismatch_LC_J050",
        "max_energy_drift",
    ):
        check(key in tdvp_doc, f"Missing {key} in {json_tdvp}")
    nr_tdvp = parse_int(tdvp_doc["nr_tdvp"], "tdvp.nr_tdvp")
    l_sites = parse_int(tdvp_doc["l_sites"], "tdvp.l_sites")
    chi_tdvp = parse_int(tdvp_doc["chi_tdvp"], "tdvp.chi_tdvp")
    check(nr_tdvp >= 8 and l_sites == 2 * nr_tdvp and chi_tdvp >= 16, f"Invalid TDVP geometry in {json_tdvp}: {tdvp_doc}")
    va0 = require_finite(tdvp_doc["vA_LC_J0"], "tdvp.vA_LC_J0")
    vb0 = require_finite(tdvp_doc["vB_LC_J0"], "tdvp.vB_LC_J0")
    mis0 = require_finite(tdvp_doc["mismatch_LC_J0"], "tdvp.mismatch_LC_J0")
    va5 = require_finite(tdvp_doc["vA_LC_J050"], "tdvp.vA_LC_J050")
    vb5 = require_finite(tdvp_doc["vB_LC_J050"], "tdvp.vB_LC_J050")
    mis5 = require_finite(tdvp_doc["mismatch_LC_J050"], "tdvp.mismatch_LC_J050")
    drift = require_finite(tdvp_doc["max_energy_drift"], "tdvp.max_energy_drift")
    check(
        va0 > 0.0 and vb0 > 0.0 and va5 > 0.0 and vb5 > 0.0
        and 0.0 <= mis5 < mis0 and 0.0 <= drift < 1e-3,
        f"Invalid TDVP lightcone/energy metrics in {json_tdvp}: {tdvp_doc}",
    )
    exp_mis0 = 2.0 * abs(va0 - vb0) / (va0 + vb0)
    exp_mis5 = 2.0 * abs(va5 - vb5) / (va5 + vb5)
    check(
        abs(mis0 - exp_mis0) < 1e-4,
        f"Inconsistent mismatch_LC_J0 in {json_tdvp}: {mis0} vs 2|vA-vB|/(vA+vB)={exp_mis0:.6f}",
    )
    check(
        abs(mis5 - exp_mis5) < 1e-4,
        f"Inconsistent mismatch_LC_J050 in {json_tdvp}: {mis5} vs 2|vA-vB|/(vA+vB)={exp_mis5:.6f}",
    )
    return l_sites, chi_tdvp, mis0, mis5, drift


def main() -> int:
    data_dir = DATA_DIR
    v_a, v_b = 1.0, 0.45
    v_geom = math.sqrt(v_a * v_b)

    print("=== Independent Python/SciPy Verification — Pathway C (2-Flavor Schwinger Model) ===")
    print(f"Bare velocities: v_A = {v_a:.2f}, v_B = {v_b:.2f}, exact geometric mean sqrt(v_A v_B) = {v_geom:.6f}\n")

    # 1. Exact sparse Lanczos on continuum trajectory N_r = 6 (J = 8/36) and N_r = 8 (J = 8/64)
    #    Cross-check directly against datos_investigacion/via_c_continuum_traj.csv
    csv_cont = data_dir / "via_c_continuum_traj.csv"
    rust_cont: dict[int, dict[str, float]] = {}
    for row in load_csv(
        csv_cont,
        missing_hint="Run `cargo run --release --bin qsu_cli -- phase19` to regenerate it.",
    ):
        nr_k = parse_int(row["N_r"], "cont.N_r")
        check(nr_k not in rust_cont, f"Duplicate N_r={nr_k} in {csv_cont}")
        rust_cont[nr_k] = {k: require_finite(v, f"cont(N_r={nr_k}).{k}") for k, v in row.items()}

    rng = np.random.default_rng(20250620)
    max_abs_err = 0.0
    checked_count = 0
    print("[1] Exact sparse Lanczos continuum trajectory (M_S * L = const, J = 8 / N_r^2):")
    for nr in (6, 8):
        jg = 8.0 / (nr * nr)
        H, occ, _ = build_schwinger_sparse(nr, v_a, v_b, jg)
        v0 = rng.standard_normal(H.shape[0])
        evals, evecs = spla.eigsh(H, k=1, which="SA", tol=1e-12, v0=v0)
        e0 = float(evals[0])
        gs = evecs[:, 0]
        va_ir, _ = lanczos_ir_speed(H, e0, gs, occ, nr, 1.0, 0.0)
        vb_ir, _ = lanczos_ir_speed(H, e0, gs, occ, nr, 0.0, 1.0)
        v_mean = 0.5 * (va_ir + vb_ir)
        if v_mean <= 0.0:
            raise RuntimeError(f"Non-positive IR speed at N_r={nr}: vA={va_ir}, vB={vb_ir}")
        mis = abs(va_ir - vb_ir) / v_mean
        if nr not in rust_cont:
            raise KeyError(f"Expected N_r={nr} row in {csv_cont}")
        rc = rust_cont[nr]
        check(
            math.isfinite(va_ir) and math.isfinite(vb_ir)
            and math.isfinite(rc["vA_IR"]) and math.isfinite(rc["vB_IR"]),
            f"Non-finite IR velocity at N_r={nr}: py=({va_ir}, {vb_ir}), rust=({rc['vA_IR']}, {rc['vB_IR']})",
        )
        err_a = abs(va_ir - rc["vA_IR"])
        err_b = abs(vb_ir - rc["vB_IR"])
        max_abs_err = max_propagating_nan(max_abs_err, max_propagating_nan(err_a, err_b))
        checked_count += 1
        cmp_msg = f"  | Rust diff: d_vA={err_a:.2e}, d_vB={err_b:.2e}"
        print(f"  N_r={nr:2d} (dim={H.shape[0]:5d}), J={jg:.6f}: E0={e0:+.6f}, vA_IR={va_ir:.6f}, vB_IR={vb_ir:.6f}, mis={mis:.2e}{cmp_msg}")
    check(checked_count == 2, f"Expected 2 Rust continuum trajectory checks, ran {checked_count}")
    check(10 in rust_cont, f"Missing N_r=10 row in {csv_cont}")
    r10 = rust_cont[10]
    check(
        abs(r10["J"] - 0.08) < 1e-6
        and 0.55 < r10["vA_IR"] < v_geom
        and 0.55 < r10["vB_IR"] < v_geom
        and 0.0 <= r10["mismatch"] < 1e-4
        and rust_cont[6]["vA_IR"] < rust_cont[8]["vA_IR"] < r10["vA_IR"] < v_geom,
        f"Unexpected continuum trajectory bounds at N_r=10 in {csv_cont}: {r10}",
    )

    # 1b. Independent exact Peschel free-fermion entanglement cross-check against via_c_cft_scaling.csv (mandatory)
    csv_cft = data_dir / "via_c_cft_scaling.csv"
    print("\n[1b] Exact Peschel free-fermion half-chain entropy S(J=0) vs via_c_cft_scaling.csv:")
    verify_cft_scaling_csv(csv_cft)

    # 2. Full J sweep at N_r = 8 (dim = 4,900) verifying J = 0 -> J = 1.0 synchronization and E_0
    print("\n[2] Exact J-sweep at N_r = 8 (dim = 4,900, U(1)_A x U(1)_B exact):")
    for jg in (0.0, 0.08, 0.20, 0.50, 1.00):
        H, occ, _ = build_schwinger_sparse(8, v_a, v_b, jg)
        v0 = rng.standard_normal(H.shape[0])
        evals, evecs = spla.eigsh(H, k=1, which="SA", tol=1e-12, v0=v0)
        e0 = float(evals[0])
        gs = evecs[:, 0]
        va_ir, _ = lanczos_ir_speed(H, e0, gs, occ, 8, 1.0, 0.0)
        vb_ir, _ = lanczos_ir_speed(H, e0, gs, occ, 8, 0.0, 1.0)
        _, om_sym = lanczos_ir_speed(H, e0, gs, occ, 8, 1.0, -1.0)
        v_mean = 0.5 * (va_ir + vb_ir)
        if v_mean <= 0.0:
            raise RuntimeError(f"Non-positive IR speed at J={jg}: vA={va_ir}, vB={vb_ir}")
        mis = abs(va_ir - vb_ir) / v_mean
        print(f"  J={jg:4.2f}: E0={e0:+.6f}, vA_IR={va_ir:.6f}, vB_IR={vb_ir:.6f}, mis={mis:.5f}, omega_ch={om_sym:.4f}")
        if jg == 0.0:
            check(abs(va_ir - v_a) < 1e-6 and abs(vb_ir - v_b) < 1e-6, f"Free-limit speed mismatch: vA={va_ir}, vB={vb_ir}")
        else:
            check(mis < 1e-3, f"Expected velocity synchronization at J={jg}, got mis={mis}")

    # 3. Independent verification of Schrieffer-Wolff effective XXZ anisotropy Delta_eff = (vA^2+vB^2)/(2 vA vB)
    print("\n[3] Exact Schrieffer-Wolff strong-coupling anisotropy Delta_eff = (v_A^2 + v_B^2)/(2 v_A v_B):")
    for vb_test in (1.00, 0.45, 0.25):
        d_num, d_ex, d_err = verify_schrieffer_wolff_xxz(1.0, vb_test, j_large=200.0)
        print(f"  v_B/v_A = {vb_test:.2f}: Delta_eff(exact 4x4, J=200) = {d_num:.6f} vs analytical {d_ex:.6f} (err = {d_err:.2e})")
        check(d_err < 1e-4, f"Schrieffer-Wolff anisotropy mismatch: {d_err}")

    # 4. Cross-check published scaling summary JSON (v_geom, 3+1D QED RG factor, 1+1D IR sync)
    json_sc = data_dir / "via_c_scaling_resumen.json"
    sc_meta = load_json(json_sc)
    for key in ("v_geom", "v_inf_lin", "mis_uv", "mis_3d_coulomb_ir", "rg_factor_3d_phot", "mis_1d_schwinger_ir"):
        check(key in sc_meta, f"Missing {key} in {json_sc}")
        require_finite(sc_meta[key], f"via_c_scaling.{key}")
    sc_v_geom = require_finite(sc_meta["v_geom"], "via_c_scaling.v_geom")
    sc_rg = require_finite(sc_meta["rg_factor_3d_phot"], "via_c_scaling.rg_factor_3d_phot")
    sc_mis_uv = require_finite(sc_meta["mis_uv"], "via_c_scaling.mis_uv")
    sc_mis_3d = require_finite(sc_meta["mis_3d_coulomb_ir"], "via_c_scaling.mis_3d_coulomb_ir")
    sc_mis_1d = require_finite(sc_meta["mis_1d_schwinger_ir"], "via_c_scaling.mis_1d_schwinger_ir")
    check(abs(sc_v_geom - v_geom) < 1e-5, f"v_geom mismatch in {json_sc}: {sc_v_geom}")
    rg_exact = exact_qed_1loop_photon_rg_factor()
    check(
        abs(sc_rg - rg_exact) < 1e-4,
        f"Stale rg_factor_3d_phot in {json_sc}: expected analytical 1-loop QED RG {rg_exact:.6f}, got {sc_rg}",
    )
    check(
        sc_mis_uv > 0.0 and sc_mis_3d > 0.65 * sc_mis_uv and 0.0 <= sc_mis_1d < 1e-3,
        f"3+1D vs 1+1D IR contrast failed in {json_sc}",
    )

    # 4b. Cross-check primary Pathway C artifacts (via_c_schwinger2f.csv & via_c_resumen.json)
    print("\n[4b] Cross-checking primary Pathway C artifacts (via_c_schwinger2f.csv & via_c_resumen.json):")
    verify_via_c_primary_artifacts(data_dir, v_a=v_a, v_b=v_b)
    print("  via_c_schwinger2f.csv & via_c_resumen.json [OK]")

    # 5. Cross-check TDVP BKT phase-diagram CSV and bond-dimension chi-convergence CSV
    csv_bkt = data_dir / "via_c_tdvp_bkt.csv"
    csv_chi = data_dir / "via_c_chi_convergence.csv"
    check(csv_bkt.exists(), f"Missing TDVP BKT dataset: {csv_bkt}")
    check(csv_chi.exists(), f"Missing chi-convergence dataset: {csv_chi}")
    print("\n[5] Cross-checking TDVP BKT diagram (via_c_tdvp_bkt.csv) & chi convergence (via_c_chi_convergence.csv):")
    bkt_rows = load_csv(csv_bkt)
    check(len(bkt_rows) >= 6, f"Expected >= 6 rows in {csv_bkt}, got {len(bkt_rows)}")
    neel_bkt: dict[tuple[float, float], float] = {}
    for row in bkt_rows:
        rv = require_finite(row["vB_over_vA"], "bkt.vB_over_vA")
        check(rv > 0.0, f"Non-positive vB_over_vA in {csv_bkt}: {rv}")
        jg = require_finite(row["J"], "bkt.J")
        d_eff = require_finite(row["Delta_eff"], "bkt.Delta_eff")
        s16 = require_finite(row["S16"], "bkt.S16")
        require_finite(row["c_eff_16_24"], "bkt.c_eff_16_24")
        c_neel = require_finite(row["C_neel_d4"], "bkt.C_neel_d4")
        d_exact = (1.0 + rv * rv) / (2.0 * rv)
        check(abs(d_eff - d_exact) < 1e-5, f"Delta_eff mismatch at vB/vA={rv}: {d_eff} vs {d_exact}")
        check(s16 > 0.0 and c_neel > 0.0, f"Invalid BKT observables at vB/vA={rv}, J={jg}: {row}")
        key_bkt = (round(rv, 2), round(jg, 2))
        check(key_bkt not in neel_bkt, f"Duplicate BKT key {key_bkt} in {csv_bkt}")
        neel_bkt[key_bkt] = c_neel
    check((1.0, 2.5) in neel_bkt and (0.25, 2.5) in neel_bkt, f"Missing key BKT points: {neel_bkt}")
    check(neel_bkt[(0.25, 2.5)] > 3.0 * neel_bkt[(1.0, 2.5)],
          f"Expected strong Neel enhancement at vB/vA=0.25, J=2.5 vs isotropic: {neel_bkt}")
    print(f"  via_c_tdvp_bkt.csv: 6 rows verified; C_neel(0.25, 2.5)={neel_bkt[(0.25, 2.5)]:.4f} > 3x iso {neel_bkt[(1.0, 2.5)]:.4f}")

    chi_rows = load_csv(csv_chi)
    check(len(chi_rows) >= 8, f"Expected >= 8 rows in {csv_chi}, got {len(chi_rows)}")
    chi_by_r: dict[float, dict[int, tuple[float, float]]] = {}
    for row in chi_rows:
        rv = round(require_finite(row["vB_over_vA"], "chi.vB_over_vA"), 2)
        require_finite(row["J"], "chi.J")
        chi = parse_int(row["chi"], "chi.chi")
        e24 = require_finite(row["E24"], "chi.E24")
        s16 = require_finite(row["S16"], "chi.S16")
        require_finite(row["c_eff_16_24"], "chi.c_eff_16_24")
        c_neel = require_finite(row["C_neel_d4"], "chi.C_neel_d4")
        check(e24 < 0.0 and s16 > 0.0 and c_neel > 0.0, f"Invalid chi-convergence row: {row}")
        r_map = chi_by_r.setdefault(rv, {})
        check(chi not in r_map, f"Duplicate (vB/vA={rv}, chi={chi}) in {csv_chi}")
        r_map[chi] = (e24, c_neel)
    for rv in (1.0, 0.25):
        check(rv in chi_by_r and all(c in chi_by_r[rv] for c in (24, 32, 44, 56)),
              f"Missing chi ladder for vB/vA={rv}: {chi_by_r.get(rv)}")
        e32, _ = chi_by_r[rv][32]
        e56, _ = chi_by_r[rv][56]
        check(abs(e56 - e32) < 5e-3, f"E24 not converged between chi=32 ({e32}) and chi=56 ({e56}) at vB/vA={rv}")
    for c in (24, 32, 44, 56):
        check(chi_by_r[0.25][c][1] > 3.0 * chi_by_r[1.0][c][1],
              f"Expected Neel contrast > 3x at chi={c}: {chi_by_r[0.25][c][1]} vs {chi_by_r[1.0][c][1]}")
    print(f"  via_c_chi_convergence.csv: chi=24..56 energy converged (<5e-3) & Neel contrast >3x at all chi")

    # 6. Cross-check TDVP summary JSON (via_c_tdvp_resumen.json)
    json_tdvp = data_dir / "via_c_tdvp_resumen.json"
    l_sites, chi_tdvp, mis0, mis5, drift = verify_via_c_tdvp_summary(json_tdvp)
    print(f"  via_c_tdvp_resumen.json: L={l_sites}, chi={chi_tdvp}, mis(J=0)={mis0:.4f} -> mis(J=0.5)={mis5:.4f}, drift={drift:.2e} [OK]")

    check(math.isfinite(max_abs_err) and max_abs_err < 1e-6, f"Rust vs Python/SciPy mismatch exceeded 1e-6: {max_abs_err}")
    print(f"\nALL PATHWAY C INDEPENDENT VERIFICATIONS PASSED (max Rust/Python abs diff = {max_abs_err:.2e})!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
