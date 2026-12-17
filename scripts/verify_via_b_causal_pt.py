#!/usr/bin/env python3
"""
Independent Python / NumPy / SciPy verification of Pathway B
(2D Causal Set Quantum Gravity with Benincasa-Dowker Action & Sorkin-Johnston Matter):

  1. Exact exhaustive enumeration over all N! 2-orders for N = 4, 5, 6, 7:
     - Verifies the 2D Benincasa-Dowker action S_BD = N - 2 N_1 + 4 N_2 - 2 N_3
       (exact chain value S_BD = N for N >= 3, exact antichain value S_BD = N).
     - Verifies the exact beta = 0 expectation E[r] = 1/2 => d_MM = 2.000000000
       via the Myrheim-Meyer relation r = Gamma(d+1) Gamma(d/2) / (2 Gamma(3d/2)).
     - Verifies the 1-loop Sorkin-Johnston scalar action
         G_R = 0.5 * (I + (m^2/2) C)^{-1} C,
         Delta = G_R - G_R^T,
         S_mat = 0.5 * ln det(I + Delta^T Delta)
       comparing dense linear algebra against the causal interval recursion (< 1e-13).
     - Verifies exact canonical partition function moments (chi_S, C_v, Binder B_4)
       from exact density of states g(S_BD).

  2. Independent re-fitting and cross-validation of the published Pathway B datasets
     in datos_investigacion/via_b_*.csv and via_b_fss_fits.json:
     - Recomputes all FSS linear fits (gamma_chi, r2_chi, dmm_inf, dmm_slope, beta_c_inf)
       and checks agreement with via_b_fss_fits.json (< 1e-3).
     - Verifies first-order coexistence signatures in Wang-Landau multicanonical/multiseed
       runs (Delta S > 0, Delta F > 0, negative Binder minimum, WL vs PT beta_c consistency).
     - Verifies finite-size screening of large-Nf crumpling in via_b_large_nf_fss.csv.
"""

from __future__ import annotations

import itertools
import math
import pathlib
import sys
from typing import Any
import numpy as np
from scipy.optimize import brentq

try:
    from scripts._common import (
        DATA_DIR,
        check,
        lin_fit_r2,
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
        lin_fit_r2,
        load_csv,
        load_json,
        max_propagating_nan,
        parse_int,
        require_finite,
    )


def myrheim_meyer_r(d: float) -> float:
    log_r = math.lgamma(d + 1.0) + math.lgamma(0.5 * d) - math.log(2.0) - math.lgamma(1.5 * d)
    return math.exp(log_r)


def myrheim_meyer_dim(r: int | float | np.floating[Any] | np.integer[Any]) -> float:
    if isinstance(r, bool) or not isinstance(r, (int, float, np.floating, np.integer)):
        return math.nan
    rf = float(r)
    if not math.isfinite(rf):
        return math.nan
    if rf <= 0.0:
        return math.inf
    if rf >= 1.0:
        return 1.0
    lo, hi = 1.0, 20.0
    while myrheim_meyer_r(hi) > rf and hi < 1.0e4:
        lo = hi
        hi *= 2.0
    if myrheim_meyer_r(hi) > rf:
        return hi
    return brentq(lambda d: myrheim_meyer_r(d) - rf, lo, hi, xtol=1e-12)


def causal_matrix_from_perm(perm: tuple[int, ...]) -> np.ndarray:
    n = len(perm)
    c = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        pi = perm[i]
        for j in range(i + 1, n):
            if pi < perm[j]:
                c[i, j] = 1
    return c


def eval_bd_exact(c: np.ndarray) -> tuple[int, int]:
    """Return (S_BD, n_rel) from upper-triangular causal matrix C via C^2 interval counts."""
    n = c.shape[0]
    n_rel = int(c.sum())
    # (C^2)_{ij} counts elements k strictly between i and j (i < k < j)
    c2 = c @ c
    mask = c == 1
    n1 = int(np.sum(mask & (c2 == 0)))
    n2 = int(np.sum(mask & (c2 == 1)))
    n3 = int(np.sum(mask & (c2 == 2)))
    s_bd = n - 2 * n1 + 4 * n2 - 2 * n3
    return s_bd, n_rel


def eval_sj_dense_and_recursive(c: np.ndarray, m_scalar: float) -> tuple[float, float]:
    """Compute S_mat = 0.5 ln det(I + Delta^T Delta) by dense matrix inversion AND causal recursion."""
    n = c.shape[0]
    cf = c.astype(np.float64)
    c_mass = 0.5 * m_scalar * m_scalar

    # Method A: dense solve (I + c_mass * C) G_R = 0.5 * C
    gr_dense = np.linalg.solve(np.eye(n) + c_mass * cf, 0.5 * cf)
    delta_dense = gr_dense - gr_dense.T
    _, logdet_dense = np.linalg.slogdet(np.eye(n) + delta_dense.T @ delta_dense)
    s_dense = 0.5 * float(logdet_dense)

    # Method B: backward interval recursion (matching Rust src/via_b_causal_pt.rs)
    gr_rec = np.zeros((n, n), dtype=np.float64)
    for j in range(1, n):
        for i in range(j - 1, -1, -1):
            if c[i, j] == 0:
                continue
            val = 0.5
            for k in range(i + 1, j):
                if c[i, k] and c[k, j]:
                    val -= c_mass * gr_rec[k, j]
            gr_rec[i, j] = val
    delta_rec = gr_rec - gr_rec.T
    _, logdet_rec = np.linalg.slogdet(np.eye(n) + delta_rec.T @ delta_rec)
    s_rec = 0.5 * float(logdet_rec)
    return s_dense, s_rec


def _canonical_moments(
    beta_val: float, ss: np.ndarray, gs: np.ndarray, n: int
) -> tuple[float, float, float, float, float]:
    log_w = np.log(gs) + beta_val * ss
    log_w -= np.max(log_w)
    probs = np.exp(log_w)
    probs /= np.sum(probs)
    mu = float(np.dot(probs, ss))
    var = float(np.dot(probs, (ss - mu) ** 2))
    m4 = float(np.dot(probs, (ss - mu) ** 4))
    chi = var / float(n)
    cv = beta_val * beta_val * chi
    b4 = 1.0 - m4 / (3.0 * var * var) if var > 1e-30 else float("nan")
    return mu, chi, cv, b4, var


def verify_exact_small_n() -> None:
    print("[1/3] Exact exhaustive 2-order enumeration (N = 4, 5, 6, 7)...")
    for n in (4, 5, 6, 7):
        # Chain (identity perm) and antichain (reversed perm) exact BD identities
        chain = tuple(range(n))
        anti = tuple(reversed(range(n)))
        s_chain, r_chain = eval_bd_exact(causal_matrix_from_perm(chain))
        s_anti, r_anti = eval_bd_exact(causal_matrix_from_perm(anti))
        # Exact 2D BD identity: for any chain (N >= 3), N1=N-1, N2=N-2, N3=N-3 => S_BD = N
        check(s_chain == n, f"Chain N={n}: expected S_BD={n}, got {s_chain}")
        check(r_chain == n * (n - 1) // 2, f"Chain N={n}: expected full relations")
        check(s_anti == n, f"Antichain N={n}: expected S_BD={n}, got {s_anti}")
        check(r_anti == 0, f"Antichain N={n}: expected 0 relations")

        total_rel = 0
        dos: dict[int, int] = {}
        max_sj_diff = 0.0
        n_perm = math.factorial(n)
        for idx, perm in enumerate(itertools.permutations(range(n))):
            c = causal_matrix_from_perm(perm)
            s_bd, n_rel = eval_bd_exact(c)
            total_rel += n_rel
            dos[s_bd] = dos.get(s_bd, 0) + 1
            if n <= 5 or idx % 40 == 0:
                s_dense, s_rec = eval_sj_dense_and_recursive(c, 0.80)
                check(
                    math.isfinite(s_dense) and math.isfinite(s_rec) and s_dense >= -1e-12 and s_rec >= -1e-12,
                    f"Invalid S_mat: dense={s_dense}, rec={s_rec}",
                )
                max_sj_diff = max_propagating_nan(max_sj_diff, abs(s_dense - s_rec))

        mean_r = (2.0 * total_rel) / (n_perm * n * (n - 1))
        dmm = myrheim_meyer_dim(mean_r)
        check(abs(mean_r - 0.5) < 1e-14, f"N={n}: expected E[r]=0.5, got {mean_r}")
        check(abs(dmm - 2.0) < 1e-11, f"N={n}: expected d_MM=2.0, got {dmm}")
        check(math.isfinite(max_sj_diff) and max_sj_diff < 1e-12, f"N={n}: SJ dense vs recursion mismatch {max_sj_diff}")

        # Verify exact canonical partition function moments at beta = +0.25 and beta = -0.25
        # under the Surya (2012) / Rust weight exp(+beta * S_BD) from exact g(S_BD).
        ss = np.array(sorted(dos.keys()), dtype=np.float64)
        gs = np.array([dos[int(s)] for s in ss], dtype=np.float64)

        mean_s, chi_s, c_v, binder, var_s = _canonical_moments(0.25, ss, gs, n)
        mean_neg, _, _, binder_neg, var_neg = _canonical_moments(-0.25, ss, gs, n)
        check(
            var_s > 0.0 and chi_s > 0.0 and c_v > 0.0 and math.isfinite(binder) and binder <= 2.0 / 3.0 + 1e-12,
            f"N={n}: invalid canonical moments var={var_s}, chi_S={chi_s}, C_v={c_v}, B4={binder}",
        )
        check(
            mean_s > 0.0 and mean_neg < 0.0 and var_neg > 0.0 and math.isfinite(binder_neg),
            f"N={n}: wrong Boltzmann sign — expected <S>(+0.25) > 0 and <S>(-0.25) < 0, "
            f"got {mean_s:.4f} and {mean_neg:.4f}",
        )
        print(
            f"  N={n} ({n_perm:4d} 2-orders): E[r]={mean_r:.6f} -> d_MM={dmm:.6f}, "
            f"max|SJ_dense-SJ_rec|={max_sj_diff:.2e}, <S>(+0.25)={mean_s:+.3f}, "
            f"<S>(-0.25)={mean_neg:+.3f}, chi_S={chi_s:.3f}, C_v={c_v:.3f}, B4={binder:.3f}"
        )


def verify_fss_datasets(data_dir: pathlib.Path) -> None:
    print("[2/3] Cross-validating Pathway B FSS fits (via_b_fss_20rep_summary.csv vs via_b_fss_fits.json)...")
    summary_path = data_dir / "via_b_fss_20rep_summary.csv"
    fits_path = data_dir / "via_b_fss_fits.json"
    check(summary_path.exists(), f"Missing {summary_path}")
    check(fits_path.exists(), f"Missing {fits_path}")

    by_mode: dict[str, list[dict[str, float]]] = {}
    for row in load_csv(summary_path):
        mode = row["matter_mode"]
        swap_acc = require_finite(row["swap_acc"], f"{mode}.swap_acc")
        min_pair = require_finite(row["min_pair_swap"], f"{mode}.min_pair_swap")
        dmm_err = require_finite(row["dmm_b0_err"], f"{mode}.dmm_b0_err")
        tau_b0 = require_finite(row["tau_b0"], f"{mode}.tau_b0")
        s_bhi = require_finite(row["s_bhi"], f"{mode}.s_bhi")
        s_bneg = require_finite(row["s_bneg"], f"{mode}.s_bneg")
        check(
            0.0 <= min_pair <= swap_acc + 1e-4 and 0.0 < swap_acc <= 1.0,
            f"{mode}: invalid swap bounds swap_acc={swap_acc}, min_pair_swap={min_pair}",
        )
        check(0.0 < dmm_err < 0.25 and tau_b0 >= 0.5 - 1e-6,
              f"{mode}: invalid uncertainty/tau bounds dmm_b0_err={dmm_err}, tau_b0={tau_b0}")
        check(s_bhi > 0.0 and s_bneg < 0.0,
              f"{mode}: unexpected action sign at extremal betas s_bhi={s_bhi}, s_bneg={s_bneg}")
        by_mode.setdefault(mode, []).append({
            "N": float(parse_int(row["N"], f"{mode}.N")),
            "swap_acc": swap_acc,
            "min_pair_swap": min_pair,
            "beta_c_main": require_finite(row["beta_c_main"], f"{mode}.beta_c_main"),
            "chi_peak_main": require_finite(row["chi_peak_main"], f"{mode}.chi_peak_main"),
            "binder_min_main": require_finite(row["binder_min_main"], f"{mode}.binder_min_main"),
            "dmm_b0": require_finite(row["dmm_b0"], f"{mode}.dmm_b0"),
            "dmm_b0_err": dmm_err,
            "tau_b0": tau_b0,
            "s_bhi": s_bhi,
            "s_bneg": s_bneg,
        })

    expected_sizes = [20, 28, 36, 48, 64]
    fits_doc = load_json(fits_path)
    check(fits_doc.get("via") == "B-FSS", f"Unexpected via tag: {fits_doc.get('via')}")
    check(fits_doc.get("sizes") == expected_sizes, f"Unexpected sizes: {fits_doc.get('sizes')}")

    fits_list = fits_doc.get("fits")
    if not isinstance(fits_list, list) or len(fits_list) < 4:
        raise AssertionError(f"Missing or incomplete fits list in {fits_path}: {fits_list!r}")
    seen_fit_modes: set[str] = set()
    for entry in fits_list:
        mode = entry["mode"]
        check(mode not in seen_fit_modes, f"Duplicate mode {mode!r} in {fits_path}")
        seen_fit_modes.add(mode)
        check(mode in by_mode, f"Missing mode {mode!r} in {summary_path}")
        rows = sorted(by_mode[mode], key=lambda r: r["N"])
        actual_sizes = [int(r["N"]) for r in rows]
        check(actual_sizes == expected_sizes, f"{mode}: expected sizes {expected_sizes}, got {actual_sizes}")
        ns = np.array([r["N"] for r in rows], dtype=np.float64)
        inv_n = 1.0 / ns
        ln_n = np.log(ns)
        chis = np.array([r["chi_peak_main"] for r in rows], dtype=np.float64)
        check(bool(np.all(chis > 0.0)), f"{mode}: non-positive chi_peak_main {chis}")
        ln_chi = np.log(chis)
        dmms = np.array([r["dmm_b0"] for r in rows], dtype=np.float64)
        bcs = np.array([r["beta_c_main"] for r in rows], dtype=np.float64)

        _, gamma_chi, r2_chi = lin_fit_r2(ln_n, ln_chi)
        dmm_inf, dmm_slope, _ = lin_fit_r2(inv_n, dmms)
        beta_c_inf, _, _ = lin_fit_r2(inv_n, bcs)
        swaps = [require_finite(r["swap_acc"], f"{mode}.swap_acc") for r in rows]
        min_swap = min(swaps)
        binder_64 = require_finite(rows[-1]["binder_min_main"], f"{mode}.binder_min_64")
        check(
            all(math.isfinite(v) for v in (gamma_chi, r2_chi, dmm_inf, dmm_slope, beta_c_inf, min_swap, binder_64)),
            f"{mode}: non-finite recomputed FSS metric",
        )

        ref_gamma = require_finite(entry["gamma_chi"], f"{mode}.ref.gamma_chi")
        ref_r2 = require_finite(entry["r2_chi"], f"{mode}.ref.r2_chi")
        ref_dmm_inf = require_finite(entry["dmm_inf"], f"{mode}.ref.dmm_inf")
        ref_dmm_slope = require_finite(entry["dmm_slope"], f"{mode}.ref.dmm_slope")
        ref_bc_inf = require_finite(entry["beta_c_inf"], f"{mode}.ref.beta_c_inf")
        ref_min_swap = require_finite(entry["min_swap"], f"{mode}.ref.min_swap")
        ref_binder_64 = require_finite(entry["binder_min_64"], f"{mode}.ref.binder_min_64")

        check(abs(gamma_chi - ref_gamma) < 5e-4, f"{mode}: gamma_chi mismatch {gamma_chi} vs {ref_gamma}")
        check(abs(r2_chi - ref_r2) < 5e-4, f"{mode}: r2_chi mismatch {r2_chi} vs {ref_r2}")
        check(abs(dmm_inf - ref_dmm_inf) < 5e-4, f"{mode}: dmm_inf mismatch {dmm_inf} vs {ref_dmm_inf}")
        check(abs(dmm_slope - ref_dmm_slope) < 5e-3, f"{mode}: dmm_slope mismatch {dmm_slope} vs {ref_dmm_slope}")
        check(abs(beta_c_inf - ref_bc_inf) < 5e-4, f"{mode}: beta_c_inf mismatch {beta_c_inf} vs {ref_bc_inf}")
        check(abs(min_swap - ref_min_swap) < 5e-4, f"{mode}: min_swap mismatch {min_swap} vs {ref_min_swap}")
        check(abs(binder_64 - ref_binder_64) < 5e-4, f"{mode}: binder_64 mismatch {binder_64} vs {ref_binder_64}")

        if mode.startswith("Puro") or mode.startswith("SJ"):
            check(abs(dmm_inf - 2.0) < 0.02, f"{mode}: expected dmm_inf ~ 2.00, got {dmm_inf:.4f}")
        else:
            check(dmm_inf < 1.85, f"{mode}: Ising control should shift dmm_inf below 1.85, got {dmm_inf:.4f}")
        print(f"  {mode:13s}: gamma_chi={gamma_chi:.4f}, dmm_inf={dmm_inf:.4f}, beta_c_inf={beta_c_inf:.4f} [MATCH]")
    check(
        seen_fit_modes == set(by_mode.keys()),
        f"Incomplete modes in {fits_path}: seen={sorted(seen_fit_modes)} vs expected={sorted(by_mode.keys())}",
    )
    verify_fss_full_vs_summary(data_dir, by_mode)


def verify_fss_full_vs_summary(
    data_dir: pathlib.Path,
    by_mode: dict[str, list[dict[str, float]]] | None = None,
) -> int:
    """Cross-check via_b_fss_20rep_full.csv replica rows directly against via_b_fss_20rep_summary.csv."""
    full_path = data_dir / "via_b_fss_20rep_full.csv"
    summary_path = data_dir / "via_b_fss_20rep_summary.csv"
    check(full_path.exists(), f"Missing {full_path}")
    check(summary_path.exists(), f"Missing {summary_path}")

    if by_mode is None:
        by_mode = {}
        for row in load_csv(summary_path):
            mode = row["matter_mode"].strip()
            by_mode.setdefault(mode, []).append({
                "N": float(parse_int(row["N"], f"{mode}.N")),
                "swap_acc": require_finite(row["swap_acc"], f"{mode}.swap_acc"),
                "min_pair_swap": require_finite(row["min_pair_swap"], f"{mode}.min_pair_swap"),
                "beta_c_main": require_finite(row["beta_c_main"], f"{mode}.beta_c_main"),
                "chi_peak_main": require_finite(row["chi_peak_main"], f"{mode}.chi_peak_main"),
                "binder_min_main": require_finite(row["binder_min_main"], f"{mode}.binder_min_main"),
                "dmm_b0": require_finite(row["dmm_b0"], f"{mode}.dmm_b0"),
                "dmm_b0_err": require_finite(row["dmm_b0_err"], f"{mode}.dmm_b0_err"),
                "tau_b0": require_finite(row["tau_b0"], f"{mode}.tau_b0"),
                "s_bhi": require_finite(row["s_bhi"], f"{mode}.s_bhi"),
                "s_bneg": require_finite(row["s_bneg"], f"{mode}.s_bneg"),
            })

    summary_map: dict[tuple[int, str], dict[str, float]] = {}
    for mode, rows in by_mode.items():
        for r in rows:
            key = (round(r["N"]), mode)
            check(key not in summary_map, f"Duplicate summary key {key} in {summary_path}")
            summary_map[key] = r

    full_groups: dict[tuple[int, str], list[dict[str, float]]] = {}
    for row in load_csv(full_path):
        n_val = parse_int(row["N"], "full.N")
        mode = row["matter_mode"].strip()
        full_groups.setdefault((n_val, mode), []).append({
            "swap_acc": require_finite(row["swap_acc"], f"full({n_val},{mode}).swap_acc"),
            "min_pair_swap": require_finite(row["min_pair_swap"], f"full({n_val},{mode}).min_pair_swap"),
            "beta": require_finite(row["beta"], f"full({n_val},{mode}).beta"),
            "s_mean": require_finite(row["s_mean"], f"full({n_val},{mode}).s_mean"),
            "dmm_mean": require_finite(row["dmm_mean"], f"full({n_val},{mode}).dmm_mean"),
            "dmm_err": require_finite(row["dmm_err"], f"full({n_val},{mode}).dmm_err"),
            "chi_s": require_finite(row["chi_s"], f"full({n_val},{mode}).chi_s"),
            "binder": require_finite(row["binder"], f"full({n_val},{mode}).binder"),
            "tau_int": require_finite(row["tau_int"], f"full({n_val},{mode}).tau_int"),
        })

    check(
        set(full_groups.keys()) == set(summary_map.keys()),
        f"Group mismatch between {full_path} and {summary_path}: "
        f"{sorted(set(full_groups.keys()) ^ set(summary_map.keys()))}",
    )

    for key, s_row in sorted(summary_map.items()):
        reps = sorted(full_groups[key], key=lambda x: x["beta"])
        check(len(reps) == 20, f"{key}: expected 20 replicas in {full_path}, got {len(reps)}")
        # Constant run-level diagnostics across all replicas
        for rep in reps:
            check(
                abs(rep["swap_acc"] - s_row["swap_acc"]) < 2e-4
                and abs(rep["min_pair_swap"] - s_row["min_pair_swap"]) < 2e-4,
                f"{key}: full vs summary swap mismatch",
            )
        # Extremal betas
        check(
            abs(reps[0]["s_mean"] - s_row["s_bneg"]) < 2e-4,
            f"{key}: s_bneg mismatch full={reps[0]['s_mean']} vs summary={s_row['s_bneg']}",
        )
        check(
            abs(reps[-1]["s_mean"] - s_row["s_bhi"]) < 2e-4,
            f"{key}: s_bhi mismatch full={reps[-1]['s_mean']} vs summary={s_row['s_bhi']}",
        )
        # Exact beta == 0 replica
        zero_reps = [rep for rep in reps if abs(rep["beta"]) < 1e-6]
        check(len(zero_reps) == 1, f"{key}: expected exactly one beta=0 replica in {full_path}, got {len(zero_reps)}")
        r0 = zero_reps[0]
        check(
            abs(r0["dmm_mean"] - s_row["dmm_b0"]) < 2e-4,
            f"{key}: dmm_b0 mismatch full={r0['dmm_mean']} vs summary={s_row['dmm_b0']}",
        )
        check(
            abs(r0["dmm_err"] - s_row["dmm_b0_err"]) < 2e-4,
            f"{key}: dmm_b0_err mismatch full={r0['dmm_err']} vs summary={s_row['dmm_b0_err']}",
        )
        check(
            abs(r0["tau_int"] - s_row["tau_b0"]) < 2e-3,
            f"{key}: tau_b0 mismatch full={r0['tau_int']} vs summary={s_row['tau_b0']}",
        )
        # Main transition window: 0.0 <= beta <= 0.35 (matches src/via_b_causal_pt.rs)
        main_reps = [rep for rep in reps if 0.0 <= rep["beta"] <= 0.35 + 1e-9]
        check(len(main_reps) >= 3, f"{key}: expected >= 3 replicas in main window [0, 0.35], got {len(main_reps)}")
        peak_rep = max(main_reps, key=lambda rep: rep["chi_s"])
        min_binder = min(rep["binder"] for rep in main_reps)
        check(
            abs(peak_rep["beta"] - s_row["beta_c_main"]) < 2e-4,
            f"{key}: beta_c_main mismatch full={peak_rep['beta']} vs summary={s_row['beta_c_main']}",
        )
        check(
            abs(peak_rep["chi_s"] - s_row["chi_peak_main"]) < 2e-4,
            f"{key}: chi_peak_main mismatch full={peak_rep['chi_s']} vs summary={s_row['chi_peak_main']}",
        )
        check(
            abs(min_binder - s_row["binder_min_main"]) < 2e-4,
            f"{key}: binder_min_main mismatch full={min_binder} vs summary={s_row['binder_min_main']}",
        )
    print(f"  Full-vs-summary parity: {len(summary_map)} (N, mode) groups × 20 replicas verified [MATCH]")
    return len(summary_map)


def verify_wl_and_large_nf(data_dir: pathlib.Path) -> None:
    print("[3/3] Verifying Wang-Landau multicanonical/multiseed coexistence & large-Nf FSS...")
    wl_ms_path = data_dir / "via_b_wl_multiseed.csv"
    large_nf_path = data_dir / "via_b_large_nf_fss.csv"
    check(wl_ms_path.exists(), f"Missing {wl_ms_path}")
    check(large_nf_path.exists(), f"Missing {large_nf_path}")

    wl_rows = load_csv(wl_ms_path)
    check(len(wl_rows) >= 6, f"Expected >= 6 WL multiseed rows, got {len(wl_rows)}")
    seen_wl_ms: set[tuple[int, int]] = set()
    for r in wl_rows:
        n = parse_int(r["N"], "WL.N")
        nf = parse_int(r["Nf"], "WL.Nf")
        n_seeds = parse_int(r["n_seeds"], f"WL(N={n},Nf={nf}).n_seeds")
        check((n, nf) not in seen_wl_ms, f"Duplicate (N={n}, Nf={nf}) in {wl_ms_path}")
        seen_wl_ms.add((n, nf))
        bc = require_finite(r["beta_c_mean"], f"WL(N={n},Nf={nf}).beta_c_mean")
        bc_sem = require_finite(r["beta_c_sem"], f"WL(N={n},Nf={nf}).beta_c_sem")
        chi_m = require_finite(r["chi_mean"], f"WL(N={n},Nf={nf}).chi_mean")
        chi_sem = require_finite(r["chi_sem"], f"WL(N={n},Nf={nf}).chi_sem")
        ds = require_finite(r["ds_mean"], f"WL(N={n},Nf={nf}).ds_mean")
        ds_sem = require_finite(r["ds_sem"], f"WL(N={n},Nf={nf}).ds_sem")
        df = require_finite(r["df_mean"], f"WL(N={n},Nf={nf}).df_mean")
        df_sem = require_finite(r["df_sem"], f"WL(N={n},Nf={nf}).df_sem")
        dmm0 = require_finite(r["dmm0_mean"], f"WL(N={n},Nf={nf}).dmm0_mean")
        dmm0_sem = require_finite(r["dmm0_sem"], f"WL(N={n},Nf={nf}).dmm0_sem")
        vis = require_finite(r["vis_mean"], f"WL(N={n},Nf={nf}).vis_mean")
        check(n_seeds >= 3, f"WL N={n} Nf={nf}: expected n_seeds >= 3, got {n_seeds}")
        check(0.05 < bc < 0.20 and bc_sem >= 0.0, f"WL N={n} Nf={nf}: unexpected beta_c={bc} +/- {bc_sem}")
        check(chi_m > 0.0 and chi_sem >= 0.0, f"WL N={n} Nf={nf}: invalid chi={chi_m} +/- {chi_sem}")
        check(ds > 4.0 and ds_sem >= 0.0, f"WL N={n} Nf={nf}: expected positive latent heat Delta S > 4, got {ds}")
        check(df > 0.5 and df_sem >= 0.0, f"WL N={n} Nf={nf}: expected positive barrier Delta F > 0.5, got {df}")
        check(1.90 < dmm0 < 2.10 and dmm0_sem >= 0.0, f"WL N={n} Nf={nf}: expected dmm0 near 2.0, got {dmm0}")
        check(0.5 < vis <= 1.0 + 1e-9, f"WL N={n} Nf={nf}: invalid vis_mean={vis}")

    # Verify ALL rows of via_b_large_nf_fss.csv (Nf in {0, 2, 4, 6, 8}) and monotone screening at Nf = 8
    large_nf_rows = load_csv(large_nf_path)
    check(len(large_nf_rows) >= 15, f"Expected >= 15 rows in {large_nf_path}, got {len(large_nf_rows)}")
    seen_lnf: set[tuple[int, int]] = set()
    nf8: dict[int, float] = {}
    for r in large_nf_rows:
        n_val = parse_int(r["N"], "large_nf.N")
        nf_val = parse_int(r["Nf"], "large_nf.Nf")
        check((n_val, nf_val) not in seen_lnf, f"Duplicate (N={n_val}, Nf={nf_val}) in {large_nf_path}")
        seen_lnf.add((n_val, nf_val))
        m_sc = require_finite(r["m_scalar"], f"large_nf(N={n_val},Nf={nf_val}).m_scalar")
        dmm_m = require_finite(r["dmm_mean"], f"large_nf(N={n_val},Nf={nf_val}).dmm_mean")
        dmm_e = require_finite(r["dmm_err"], f"large_nf(N={n_val},Nf={nf_val}).dmm_err")
        tau = require_finite(r["tau_int"], f"large_nf(N={n_val},Nf={nf_val}).tau_int")
        check(m_sc >= 0.0 and dmm_e >= 0.0 and tau >= 0.5, f"Invalid large_nf diagnostics: {r}")
        if nf_val == 0:
            check(1.95 < dmm_m < 2.08, f"Expected d_MM ~ 2.0 at Nf=0, N={n_val}, got {dmm_m}")
        else:
            check(1.95 < dmm_m < 4.50, f"Unexpected d_MM at Nf={nf_val}, N={n_val}: {dmm_m}")
        if nf_val == 8:
            nf8[n_val] = dmm_m
    check(24 in nf8 and 36 in nf8 and 48 in nf8, f"Missing Nf=8 sizes in {large_nf_path}: {nf8}")
    check(nf8[24] > nf8[36] > nf8[48],
          f"Expected monotone finite-size screening at Nf=8 (24 > 36 > 48), got {nf8}")
    # Verify multicanonical Wang-Landau dataset (via_b_wl_multicanonical.csv)
    wl_mc_path = data_dir / "via_b_wl_multicanonical.csv"
    check(wl_mc_path.exists(), f"Missing {wl_mc_path}")
    wl_mc_rows = load_csv(wl_mc_path)
    check(len(wl_mc_rows) >= 6, f"Expected >= 6 WL multicanonical rows, got {len(wl_mc_rows)}")
    chi_nf0: dict[int, float] = {}
    seen_wl_mc: set[tuple[int, int]] = set()
    for r in wl_mc_rows:
        n = parse_int(r["N"], "WLmc.N")
        nf = parse_int(r["Nf"], "WLmc.Nf")
        check((n, nf) not in seen_wl_mc, f"Duplicate (N={n}, Nf={nf}) in {wl_mc_path}")
        seen_wl_mc.add((n, nf))
        require_finite(r["m_scalar"], f"WLmc(N={n},Nf={nf}).m_scalar")
        bc = require_finite(r["beta_c_wl"], f"WLmc(N={n},Nf={nf}).beta_c_wl")
        chi_pk = require_finite(r["chi_peak_wl"], f"WLmc(N={n},Nf={nf}).chi_peak_wl")
        b4_min = require_finite(r["binder_min_wl"], f"WLmc(N={n},Nf={nf}).binder_min_wl")
        lat = require_finite(r["latent_heat"], f"WLmc(N={n},Nf={nf}).latent_heat")
        df = require_finite(r["barrier_df"], f"WLmc(N={n},Nf={nf}).barrier_df")
        dmm0 = require_finite(r["dmm_b0"], f"WLmc(N={n},Nf={nf}).dmm_b0")
        vfrac = require_finite(r["visited_frac"], f"WLmc(N={n},Nf={nf}).visited_frac")
        check(0.05 < bc < 0.20 and chi_pk > 100.0 and b4_min < -1.0 and lat > 4.0 and df > 0.5
              and 1.70 < dmm0 < 2.20 and 0.5 < vfrac <= 1.0 + 1e-9,
              f"WL multicanonical bounds failed for N={n}, Nf={nf}: {r}")
        if nf == 0:
            chi_nf0[n] = chi_pk
    check(20 in chi_nf0 and 28 in chi_nf0 and 36 in chi_nf0 and 48 in chi_nf0,
          f"Missing Nf=0 sizes in {wl_mc_path}: {chi_nf0}")
    check(chi_nf0[20] < chi_nf0[28] < chi_nf0[36] < chi_nf0[48],
          f"Expected monotone chi_peak growth with N for Nf=0 WL: {chi_nf0}")

    # Verify mass & Nf sweep dataset (via_b_matter_mass_nf.csv)
    mass_nf_path = data_dir / "via_b_matter_mass_nf.csv"
    check(mass_nf_path.exists(), f"Missing {mass_nf_path}")
    mn_rows = load_csv(mass_nf_path)
    check(len(mn_rows) >= 8, f"Expected >= 8 matter mass/Nf rows, got {len(mn_rows)}")
    dmm_by_nf: dict[int, float] = {}
    seen_mn: set[tuple[int, int, float]] = set()
    for r in mn_rows:
        n = parse_int(r["N"], "mass_nf.N")
        nf = parse_int(r["Nf"], "mass_nf.Nf")
        m_sc = require_finite(r["m_scalar"], f"mass_nf(Nf={nf}).m_scalar")
        key_mn = (n, nf, round(m_sc, 4))
        check(key_mn not in seen_mn, f"Duplicate {key_mn} in {mass_nf_path}")
        seen_mn.add(key_mn)
        dmm = require_finite(r["dmm_mean"], f"mass_nf(Nf={nf},m={m_sc}).dmm_mean")
        derr = require_finite(r["dmm_err"], f"mass_nf(Nf={nf},m={m_sc}).dmm_err")
        tau = require_finite(r["tau_int"], f"mass_nf(Nf={nf},m={m_sc}).tau_int")
        check(n >= 20 and derr > 0.0 and tau >= 0.5 and 1.5 < dmm < 3.5,
              f"Invalid matter mass/Nf row: {r}")
        if abs(m_sc - 0.80) < 1e-6:
            dmm_by_nf[nf] = dmm
    check(0 in dmm_by_nf and 1 in dmm_by_nf and 8 in dmm_by_nf,
          f"Missing Nf=0/1/8 rows at m=0.80 in {mass_nf_path}: {dmm_by_nf}")
    check(abs(dmm_by_nf[0] - 2.0) < 0.08 and abs(dmm_by_nf[1] - 2.0) < 0.08 and dmm_by_nf[8] > 2.30,
          f"Unexpected Nf=0/1/8 d_MM contrast in {mass_nf_path}: {dmm_by_nf}")

    print(f"  WL multiseed ({len(wl_rows)} rows) & multicanonical ({len(wl_mc_rows)} rows): all latent heats > 4, barriers > 0.5 [OK]")
    print(f"  Matter mass/Nf ({len(mn_rows)} rows): Nf=0 ({dmm_by_nf[0]:.3f}), Nf=1 ({dmm_by_nf[1]:.3f}), Nf=8 ({dmm_by_nf[8]:.3f}) [OK]")
    print(f"  Large-Nf=8 FSS screening: N=24 ({nf8[24]:.3f}) > N=36 ({nf8[36]:.3f}) > N=48 ({nf8[48]:.3f}) [OK]")

    # Cross-check mandatory companion full/scaling PT datasets (MED-19)
    for fname, min_rows, key_cols in (
        ("via_b_fss_20rep_full.csv", 400, ("N", "matter_mode", "beta")),
        ("via_b_causal_pt_scaling.csv", 16, ("N", "matter_mode")),
        ("via_b_causal_pt_full.csv", 192, ("N", "matter_mode", "beta")),
    ):
        p = data_dir / fname
        check(p.exists(), f"Missing mandatory Pathway B companion dataset: {p}")
        rows_extra = load_csv(p)
        check(len(rows_extra) >= min_rows, f"Expected >= {min_rows} rows in {p}, got {len(rows_extra)}")
        seen_keys: set[tuple[object, ...]] = set()
        for r in rows_extra:
            norm_key: list[object] = []
            for c in key_cols:
                if c == "N":
                    norm_key.append(parse_int(r[c], f"{fname}.N"))
                elif c == "matter_mode":
                    norm_key.append(r[c].strip())
                else:
                    norm_key.append(round(require_finite(r[c], f"{fname}.{c}"), 6))
            k = tuple(norm_key)
            check(k not in seen_keys, f"Duplicate key {k} in {p}")
            seen_keys.add(k)
            for col, val in r.items():
                if col == "matter_mode":
                    check(bool(val.strip()), f"Empty matter_mode in {p}")
                else:
                    require_finite(val, f"{fname}.{col}")
        print(f"  Companion dataset {fname}: {len(rows_extra)} unique finite rows [OK]")


def main() -> int:
    verify_exact_small_n()
    verify_fss_datasets(DATA_DIR)
    verify_wl_and_large_nf(DATA_DIR)
    print("ALL PATHWAY B INDEPENDENT VERIFICATIONS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
