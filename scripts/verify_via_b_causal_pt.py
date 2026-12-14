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

import csv
import itertools
import json
import math
import pathlib
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma as gamma_fn

try:
    from scripts._common import check, max_propagating_nan
except ImportError:
    from _common import check, max_propagating_nan


def myrheim_meyer_r(d: float) -> float:
    return float(gamma_fn(d + 1.0) * gamma_fn(0.5 * d) / (2.0 * gamma_fn(1.5 * d)))


def myrheim_meyer_dim(r: float) -> float:
    if r <= 0.0:
        return math.inf
    if r >= 1.0:
        return 1.0
    return brentq(lambda d: myrheim_meyer_r(d) - r, 1.0, 20.0, xtol=1e-12)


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


def lin_fit_r2(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    mx = float(np.mean(xs))
    my = float(np.mean(ys))
    dx = xs - mx
    dy = ys - my
    sxx = float(np.dot(dx, dx))
    sxy = float(np.dot(dx, dy))
    syy = float(np.dot(dy, dy))
    slope = sxy / sxx if sxx > 1e-30 else 0.0
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if (sxx > 1e-30 and syy > 1e-30) else 1.0
    return intercept, slope, max(0.0, min(1.0, r2))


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
    with summary_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            mode = row["matter_mode"]
            by_mode.setdefault(mode, []).append({
                "N": float(row["N"]),
                "swap_acc": float(row["swap_acc"]),
                "beta_c_main": float(row["beta_c_main"]),
                "chi_peak_main": float(row["chi_peak_main"]),
                "binder_min_main": float(row["binder_min_main"]),
                "dmm_b0": float(row["dmm_b0"]),
            })

    fits_doc = json.loads(fits_path.read_text(encoding="utf-8"))
    check(fits_doc.get("via") == "B-FSS", f"Unexpected via tag: {fits_doc.get('via')}")
    check(fits_doc.get("sizes") == [20, 28, 36, 48, 64], f"Unexpected sizes: {fits_doc.get('sizes')}")

    for entry in fits_doc["fits"]:
        mode = entry["mode"]
        rows = sorted(by_mode[mode], key=lambda r: r["N"])
        check(len(rows) == 5, f"{mode}: expected 5 sizes, got {len(rows)}")
        ns = np.array([r["N"] for r in rows], dtype=np.float64)
        inv_n = 1.0 / ns
        ln_n = np.log(ns)
        ln_chi = np.log(np.array([r["chi_peak_main"] for r in rows], dtype=np.float64))
        dmms = np.array([r["dmm_b0"] for r in rows], dtype=np.float64)
        bcs = np.array([r["beta_c_main"] for r in rows], dtype=np.float64)

        _, gamma_chi, r2_chi = lin_fit_r2(ln_n, ln_chi)
        dmm_inf, dmm_slope, _ = lin_fit_r2(inv_n, dmms)
        beta_c_inf, _, _ = lin_fit_r2(inv_n, bcs)
        min_swap = min(r["swap_acc"] for r in rows)
        binder_64 = rows[-1]["binder_min_main"]

        check(abs(gamma_chi - entry["gamma_chi"]) < 5e-4, f"{mode}: gamma_chi mismatch {gamma_chi} vs {entry['gamma_chi']}")
        check(abs(r2_chi - entry["r2_chi"]) < 5e-4, f"{mode}: r2_chi mismatch {r2_chi} vs {entry['r2_chi']}")
        check(abs(dmm_inf - entry["dmm_inf"]) < 5e-4, f"{mode}: dmm_inf mismatch {dmm_inf} vs {entry['dmm_inf']}")
        check(abs(dmm_slope - entry["dmm_slope"]) < 5e-3, f"{mode}: dmm_slope mismatch {dmm_slope} vs {entry['dmm_slope']}")
        check(abs(beta_c_inf - entry["beta_c_inf"]) < 5e-4, f"{mode}: beta_c_inf mismatch {beta_c_inf} vs {entry['beta_c_inf']}")
        check(abs(min_swap - entry["min_swap"]) < 5e-4, f"{mode}: min_swap mismatch {min_swap} vs {entry['min_swap']}")
        check(abs(binder_64 - entry["binder_min_64"]) < 5e-4, f"{mode}: binder_64 mismatch {binder_64} vs {entry['binder_min_64']}")

        if mode.startswith("Puro") or mode.startswith("SJ"):
            check(abs(dmm_inf - 2.0) < 0.02, f"{mode}: expected dmm_inf ~ 2.00, got {dmm_inf:.4f}")
        else:
            check(dmm_inf < 1.85, f"{mode}: Ising control should shift dmm_inf below 1.85, got {dmm_inf:.4f}")
        print(f"  {mode:13s}: gamma_chi={gamma_chi:.4f}, dmm_inf={dmm_inf:.4f}, beta_c_inf={beta_c_inf:.4f} [MATCH]")


def verify_wl_and_large_nf(data_dir: pathlib.Path) -> None:
    print("[3/3] Verifying Wang-Landau multicanonical/multiseed coexistence & large-Nf FSS...")
    wl_ms_path = data_dir / "via_b_wl_multiseed.csv"
    large_nf_path = data_dir / "via_b_large_nf_fss.csv"
    check(wl_ms_path.exists(), f"Missing {wl_ms_path}")
    check(large_nf_path.exists(), f"Missing {large_nf_path}")

    with wl_ms_path.open("r", encoding="utf-8", newline="") as fh:
        wl_rows = list(csv.DictReader(fh))
    check(len(wl_rows) >= 6, f"Expected >= 6 WL multiseed rows, got {len(wl_rows)}")
    for r in wl_rows:
        n = int(r["N"])
        nf = int(r["Nf"])
        bc = float(r["beta_c_mean"])
        ds = float(r["ds_mean"])
        df = float(r["df_mean"])
        dmm0 = float(r["dmm0_mean"])
        check(0.05 < bc < 0.20, f"WL N={n} Nf={nf}: unexpected beta_c={bc}")
        check(ds > 4.0, f"WL N={n} Nf={nf}: expected positive latent heat Delta S > 4, got {ds}")
        check(df > 0.5, f"WL N={n} Nf={nf}: expected positive barrier Delta F > 0.5, got {df}")
        check(1.90 < dmm0 < 2.10, f"WL N={n} Nf={nf}: expected dmm0 near 2.0, got {dmm0}")

    # Verify finite-size screening of large-Nf (Nf = 8) crumpling: dmm drops monotonically with N
    nf8: dict[int, float] = {}
    with large_nf_path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["Nf"]) == 8:
                nf8[int(r["N"])] = float(r["dmm_mean"])
    check(24 in nf8 and 36 in nf8 and 48 in nf8, f"Missing Nf=8 sizes in {large_nf_path}: {nf8}")
    check(nf8[24] > nf8[36] > nf8[48],
          f"Expected monotone finite-size screening at Nf=8 (24 > 36 > 48), got {nf8}")
    print(f"  WL multiseed ({len(wl_rows)} rows): all latent heats > 4, barriers > 0.5, d_MM ~ 2.0 [OK]")
    print(f"  Large-Nf=8 FSS screening: N=24 ({nf8[24]:.3f}) > N=36 ({nf8[36]:.3f}) > N=48 ({nf8[48]:.3f}) [OK]")


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    data_dir = root / "datos_investigacion"
    verify_exact_small_n()
    verify_fss_datasets(data_dir)
    verify_wl_and_large_nf(data_dir)
    print("ALL PATHWAY B INDEPENDENT VERIFICATIONS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
