//! Subcomandos de la Vía C (`via-c`, `via-c-scaling`, `via-c-tdvp`, `via-c-chi-conv`).

use crate::common::CliCtx;
use qca_spacetime_lab::research_io::{
    build_provenance_json_fields, escape_json_str, format_json_exp, format_json_f64,
};
use qca_spacetime_lab::via_c_schwinger2f::{
    run_via_c_chi_convergence, run_via_c_continuum_and_scaling, run_via_c_schwinger2f_lorentz,
    run_via_c_tdvp_and_bkt_diagram,
};
use std::fmt::Write as _;
use std::time::Instant;

// Esquema de salida empaquetada de `run_via_c_continuum_and_scaling`.
const SCALING_HEADER_LEN: usize = 14;
const SCALING_CONT_ROWS: usize = 3;
const SCALING_ROW_STRIDE: usize = 5;
const SCALING_CFT_OFFSET: usize = SCALING_HEADER_LEN + SCALING_CONT_ROWS * SCALING_ROW_STRIDE;
const SCALING_LAST_CONT_MIS_IDX: usize = SCALING_HEADER_LEN + (SCALING_CONT_ROWS - 1) * SCALING_ROW_STRIDE + 4;

pub fn run_via_c(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 18. [Fase 18 — Vía C] Schwinger 2 sabores (N_r = 10 ⇒ 63 504 estados exactos + DMRG por bloques U(1) χ = 48) ===");
    let out = run_via_c_schwinger2f_lorentz(10, 48);
    if !ctx.check_len("run_via_c_schwinger2f_lorentz", &out, 14) {
        return;
    }
    let Some(nj) = ctx.check_nonempty_count_and_len("run_via_c_schwinger2f_lorentz(rows)", &out, 14, out[13], 6) else {
        return;
    };
    println!(
        "  Media geométrica analítica √(v_A v_B) = {:.4} | U(1)-DMRG XXZ L=24: e={:.5}, S={:.3} | MPO6 exact err={:.2e}",
        out[0], out[2], out[3], out[6]
    );
    println!(
        "  Caída carga central U(1)-DMRG (N_r=8→16, cortes pares): J=0: S={:.3}→{:.3} (c_eff={:.3}) | J=1.0: S={:.3}→{:.3} (c_eff={:.3})",
        out[7], out[8], out[9], out[10], out[11], out[12]
    );
    let mut ok = ctx.check_all_finite("run_via_c_schwinger2f_lorentz(hdr)", &out[..14]);
    let mut csv = String::from("J,vA_IR,vB_IR,mismatch,omega_sym,E0\n");
    for i in 0..nj {
        let r = &out[(14 + 6 * i)..(14 + 6 * (i + 1))];
        if !ctx.check_all_finite(&format!("run_via_c_schwinger2f_lorentz(row {i})"), r) {
            ok = false;
            continue;
        }
        println!(
            "  J={:.2}: vA_IR={:.4}, vB_IR={:.4}, mismatch={:.4}, ω_sym={:.4}, E0={:.5}",
            r[0], r[1], r[2], r[3], r[4], r[5]
        );
        let _ = writeln!(csv, "{:.4},{:.6},{:.6},{:.6},{:.6},{:.6}", r[0], r[1], r[2], r[3], r[4], r[5]);
    }
    if !ok {
        eprintln!("Error [via-c]: omitiendo escritura de artefactos para preservar datos previos válidos.");
        return;
    }
    let prov = build_provenance_json_fields();
    let json = format!(
        "{{\n{prov}  \"via\": {},\n  \"n_rungs_exact\": {},\n  \"v_a\": 1.0,\n  \"v_b\": 0.45,\n  \"v_geom_pred\": {},\n  \"u1_dmrg_xxz_e\": {},\n  \"mpo6_exact_err\": {},\n  \"c_eff_j0\": {},\n  \"c_eff_j10\": {}\n}}\n",
        escape_json_str("C"),
        format_json_f64(out[1], 0),
        format_json_f64(out[0], 6),
        format_json_f64(out[2], 6),
        format_json_exp(out[6], 6),
        format_json_f64(out[9], 4),
        format_json_f64(out[12], 4),
    );
    let ok1 = ctx.save_research("via_c_schwinger2f.csv", &csv);
    let ok2 = ctx.save_research("via_c_resumen.json", &json);
    if ok1 && ok2 {
        println!(
            "  Exportado datos_investigacion/via_c_schwinger2f.csv + via_c_resumen.json ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

pub fn run_via_c_scaling(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 21. [Fase 19 — Vía C escalado] Continuo v_IR → √(v_A v_B) + Calabrese–Cardy N_r = 8..32 (L = 64, χ = 56) + 3+1D Coulomb ===");
    let out = run_via_c_continuum_and_scaling(true, 56);
    if !ctx.check_len("run_via_c_continuum_and_scaling", &out, SCALING_CFT_OFFSET) {
        return;
    }
    let Some(n_sz) = ctx.check_nonempty_count_and_len(
        "run_via_c_continuum_and_scaling(cft)",
        &out,
        SCALING_CFT_OFFSET,
        out[13],
        SCALING_ROW_STRIDE,
    ) else {
        return;
    };
    println!(
        "  Continuo (M_S·L = const, κ = 8,0): √(v_A v_B)={:.4} | v_inf_lin={:.4}, v_inf_quad={:.4} (R²={:.4})",
        out[0], out[1], out[2], out[3]
    );
    let mut ok = ctx.check_all_finite("run_via_c_continuum_and_scaling(hdr)", &out[..SCALING_HEADER_LEN]);
    let mut csv_cont = String::from("N_r,J,vA_IR,vB_IR,mismatch\n");
    for k in 0..SCALING_CONT_ROWS {
        let base = SCALING_HEADER_LEN + SCALING_ROW_STRIDE * k;
        let r = &out[base..(base + SCALING_ROW_STRIDE)];
        if !ctx.check_all_finite(&format!("run_via_c_continuum_and_scaling(cont {k})"), r) {
            ok = false;
            continue;
        }
        let nr_u = if r[0].is_finite() && r[0] >= 0.0 && r[0] <= 1.0e6 {
            r[0].round() as usize
        } else {
            0
        };
        println!("    N_r={:2}, J={:.4}: vA={:.4}, vB={:.4}, mis={:.5}", nr_u, r[1], r[2], r[3], r[4]);
        let _ = writeln!(csv_cont, "{:.0},{:.6},{:.6},{:.6},{:.6}", r[0], r[1], r[2], r[3], r[4]);
    }
    println!(
        "  Calabrese–Cardy U(1)-DMRG (N_r = 8..32, χ = 56): J=0 exacto c_fit={:.3} (R²={:.4}, c_hi={:.3}) | J=2.50 simétrico (Δ_ef=1) c_fit={:.3} (R²={:.4}, c_hi={:.3})",
        out[4], out[5], out[6], out[7], out[8], out[9]
    );
    let mut csv_cft = String::from("N_r,L_sites,S_J0_exact,S_J25_sym_c1,S_J1_asym,S_J25_asym_neel\n");
    for k in 0..n_sz {
        let base = SCALING_CFT_OFFSET + SCALING_ROW_STRIDE * k;
        let r = &out[base..(base + SCALING_ROW_STRIDE)];
        if !ctx.check_all_finite(&format!("run_via_c_continuum_and_scaling(cft {k})"), r) {
            ok = false;
            continue;
        }
        let nr_u = if r[0].is_finite() && r[0] >= 0.0 && r[0] <= 1.0e6 {
            r[0].round() as usize
        } else {
            0
        };
        let l_u = nr_u.saturating_mul(2);
        println!(
            "    N_r={:2} (L={:2}): S_ex(J=0)={:.4} | S(J=2.5,vA=vB,Δ=1)={:.4} | S(J=1.0,vA≠vB)={:.4} | S(J=2.5,vA≠vB,Δ=1.336)={:.4}",
            nr_u, l_u, r[1], r[2], r[3], r[4]
        );
        let _ = writeln!(csv_cft, "{:.0},{:.0},{:.6},{:.6},{:.6},{:.6}", r[0], 2.0 * r[0], r[1], r[2], r[3], r[4]);
    }
    let mis_1d = out[SCALING_LAST_CONT_MIS_IDX];
    if !ok || !ctx.check_all_finite("mis_1d", &[mis_1d]) {
        eprintln!("Error [via-c-scaling]: omitiendo escritura de artefactos para preservar datos previos válidos.");
        return;
    }
    println!(
        "  Contraste 3+1D Coulomb vs 1+1D Schwinger: mis_UV={:.4} → 3+1D QED RG (M_P→m_e)={:.4} (phot_fac={:.4}) vs 1+1D Schwinger={:.5}",
        out[10], out[11], out[12], mis_1d
    );
    let prov = build_provenance_json_fields();
    let json = format!(
        "{{\n{prov}  \"via\": {},\n  \"v_geom\": {},\n  \"v_inf_lin\": {},\n  \"v_inf_quad\": {},\n  \"r2_cont\": {},\n  \"c_fit_j0\": {},\n  \"r2_j0\": {},\n  \"c_hi_j0\": {},\n  \"c_fit_j25_sym\": {},\n  \"r2_j25_sym\": {},\n  \"c_hi_j25_sym\": {},\n  \"mis_uv\": {},\n  \"mis_3d_coulomb_ir\": {},\n  \"rg_factor_3d_phot\": {},\n  \"mis_1d_schwinger_ir\": {}\n}}\n",
        escape_json_str("C-scaling"),
        format_json_f64(out[0], 6),
        format_json_f64(out[1], 6),
        format_json_f64(out[2], 6),
        format_json_f64(out[3], 6),
        format_json_f64(out[4], 4),
        format_json_f64(out[5], 5),
        format_json_f64(out[6], 4),
        format_json_f64(out[7], 4),
        format_json_f64(out[8], 5),
        format_json_f64(out[9], 4),
        format_json_f64(out[10], 4),
        format_json_f64(out[11], 4),
        format_json_f64(out[12], 4),
        format_json_f64(mis_1d, 6),
    );
    let ok1 = ctx.save_research("via_c_continuum_traj.csv", &csv_cont);
    let ok2 = ctx.save_research("via_c_cft_scaling.csv", &csv_cft);
    let ok3 = ctx.save_research("via_c_scaling_resumen.json", &json);
    if ok1 && ok2 && ok3 {
        println!(
            "  Exportado datos_investigacion/via_c_continuum_traj.csv + via_c_cft_scaling.csv + via_c_scaling_resumen.json ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

pub fn run_via_c_tdvp(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 24. [Fase 20 — Vía C TDVP + BKT] 2-site U(1)-TDVP en tiempo real (L = 32 sitios, 2³² estados) + diagrama BKT ===");
    let out = run_via_c_tdvp_and_bkt_diagram(16, 36);
    if !ctx.check_len("run_via_c_tdvp_and_bkt_diagram", &out, 9) {
        return;
    }
    let Some(n_bkt) = ctx.check_nonempty_count_and_len("run_via_c_tdvp_and_bkt_diagram(bkt)", &out, 9, out[8], 6) else {
        return;
    };
    println!(
        "  2-site U(1)-TDVP (N_r = {:.0}, L = {:.0}, χ = 36): J=0 vA={:.4}, vB={:.4} (mis={:.3}) | J=0,50 vA={:.4}, vB={:.4} (mis={:.3}) | drift_E={:.2e}",
        out[0], 2.0 * out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]
    );
    let mut ok = ctx.check_all_finite("run_via_c_tdvp_and_bkt_diagram(hdr)", &out[..9]);
    let mut csv_bkt = String::from("vB_over_vA,J,Delta_eff,S16,c_eff_16_24,C_neel_d4\n");
    println!("  --- Diagrama de fases BKT (N_r = 16 → 24, χ = 36) ---");
    for i in 0..n_bkt {
        let r = &out[(9 + 6 * i)..(9 + 6 * (i + 1))];
        if !ctx.check_all_finite(&format!("run_via_c_tdvp_and_bkt_diagram(bkt {i})"), r) {
            ok = false;
            continue;
        }
        println!(
            "  vB/vA={:.2}, J={:.2} (Δ_ef={:.3}): S16={:.4}, c_eff(16→24)={:+.3}, C_Néel(d=4)={:+.4}",
            r[0], r[1], r[2], r[3], r[4], r[5]
        );
        let _ = writeln!(csv_bkt, "{:.4},{:.4},{:.6},{:.6},{:.6},{:.6}", r[0], r[1], r[2], r[3], r[4], r[5]);
    }
    if !ok {
        eprintln!("Error [via-c-tdvp]: omitiendo escritura de artefactos para preservar datos previos válidos.");
        return;
    }
    let prov = build_provenance_json_fields();
    let json = format!(
        "{{\n{prov}  \"via\": {},\n  \"nr_tdvp\": {},\n  \"l_sites\": {},\n  \"chi_tdvp\": 36,\n  \"vA_LC_J0\": {},\n  \"vB_LC_J0\": {},\n  \"mismatch_LC_J0\": {},\n  \"vA_LC_J050\": {},\n  \"vB_LC_J050\": {},\n  \"mismatch_LC_J050\": {},\n  \"max_energy_drift\": {}\n}}\n",
        escape_json_str("C-TDVP-BKT"),
        format_json_f64(out[0], 0),
        format_json_f64(2.0 * out[0], 0),
        format_json_f64(out[1], 6),
        format_json_f64(out[2], 6),
        format_json_f64(out[3], 6),
        format_json_f64(out[4], 6),
        format_json_f64(out[5], 6),
        format_json_f64(out[6], 6),
        format_json_exp(out[7], 6),
    );
    let ok1 = ctx.save_research("via_c_tdvp_bkt.csv", &csv_bkt);
    let ok2 = ctx.save_research("via_c_tdvp_resumen.json", &json);
    if ok1 && ok2 {
        println!(
            "  Exportado datos_investigacion/via_c_tdvp_bkt.csv + via_c_tdvp_resumen.json ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

pub fn run_via_c_chi_conv(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 25. [Auditoría publicación — Vía C] Convergencia en dimensión de enlace χ ∈ {{24, 32, 44, 56}} (J = 2,50, N_r = 16 → 24) ===");
    let rows = run_via_c_chi_convergence();
    let mut ok = !rows.is_empty();
    if rows.is_empty() {
        eprintln!("Error [via-c-chi-conv]: run_via_c_chi_convergence devolvió 0 filas.");
        ctx.had_err = true;
    }
    let mut csv = String::from("vB_over_vA,J,chi,E24,S16,c_eff_16_24,C_neel_d4\n");
    for r in &rows {
        if !ctx.check_len("run_via_c_chi_convergence(row)", r, 7)
            || !ctx.check_all_finite("run_via_c_chi_convergence(row)", &r[..7])
        {
            ok = false;
            continue;
        }
        println!(
            "  vB/vA={:.2}, J={:.2}, χ={:2.0}: E24={:+.6}, S16={:.5}, c_eff(16→24)={:+.4}, C_Néel(d=4)={:+.5}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6]
        );
        let _ = writeln!(csv, "{:.4},{:.4},{:.0},{:.6},{:.6},{:.6},{:.6}", r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
    }
    if !ok {
        eprintln!("Error [via-c-chi-conv]: omitiendo escritura de via_c_chi_convergence.csv para preservar datos previos válidos.");
        return;
    }
    if ctx.save_research("via_c_chi_convergence.csv", &csv) {
        println!(
            "  Exportado datos_investigacion/via_c_chi_convergence.csv ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}
