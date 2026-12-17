//! Subcomandos de la Vía B (`via-b`, `via-b-fss`, `via-b-wl`, `via-b-multiseed`).

use crate::common::CliCtx;
use qca_spacetime_lab::par_map_indexed;
use qca_spacetime_lab::research_io::{
    build_provenance_json_fields, escape_csv_field, escape_json_str, format_json_f64, mean_and_sem,
};
use qca_spacetime_lab::via_b_causal_pt::{
    pt_checkpoint_io_error_count, run_parallel_tempering_2d, run_via_b_fss_suite_ex,
    run_via_b_large_nf_point, run_via_b_matter_mass_nf_sweep, run_via_b_wang_landau_2d,
    validate_via_b_fss_checkpoints, VIA_B_BETAS,
};
use std::fmt::Write as _;
use std::time::Instant;

fn find_replica_near(
    replicas: &[qca_spacetime_lab::via_b_causal_pt::PtReplicaResult],
    target_beta: f64,
) -> Option<&qca_spacetime_lab::via_b_causal_pt::PtReplicaResult> {
    replicas
        .iter()
        .min_by(|a, b| (a.beta - target_beta).abs().total_cmp(&(b.beta - target_beta).abs()))
}

fn select_beta_zero_replica(
    replicas: &[qca_spacetime_lab::via_b_causal_pt::PtReplicaResult],
    beta_zero_idx: usize,
) -> Option<&qca_spacetime_lab::via_b_causal_pt::PtReplicaResult> {
    let r = replicas.get(beta_zero_idx)?;
    if r.beta.is_finite() && r.beta.abs() < 1e-9 {
        Some(r)
    } else {
        None
    }
}

fn matter_mode_label(m: i32) -> &'static str {
    match m {
        0 => "Puro(Nf=0)",
        1 => "SJ(Nf=1)",
        2 => "SJ(Nf=2)",
        _ => "Ising(J=0.45)",
    }
}

pub fn run_via_b(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 17. [Fase 18 — Vía B] Parallel Tempering 2D Causal Sets + Sorkin–Johnston + Ising (N = 20, 28, 36, 48) ===");
    let sizes = [20usize, 28, 36, 48];
    let modes = [0i32, 1, 2, -1];
    let mut tasks = Vec::new();
    for &n in &sizes {
        let sw = if n <= 28 { 900 } else if n <= 36 { 650 } else { 420 };
        for &m in &modes {
            tasks.push((tasks.len(), n, m, sw));
        }
    }
    // Regla LPT: despachar primero los N más pesados preservando semilla y orden canónico final.
    let mut dispatch = tasks.clone();
    dispatch.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut runs_with_idx = par_map_indexed(&dispatch, |_, &(idx, n, m, sw)| {
        (idx, run_parallel_tempering_2d(n, &VIA_B_BETAS, sw, m, 0x18B0_9001 ^ (idx as u64 * 104729)))
    });
    runs_with_idx.sort_by_key(|(idx, _)| *idx);
    let runs: Vec<_> = runs_with_idx.into_iter().map(|(_, r)| r).collect();
    let mut csv = String::from("N,matter_mode,swap_acc,beta,s_mean,s_err,dmm_mean,dmm_err,chi_s,cv,binder,tau_int,mat_mean\n");
    let mut summary = String::from("N,matter_mode,swap_acc,beta_c_est,chi_peak,dmm_b0,dmm_b0_err,s_bhi,s_bhi_err,s_bneg,s_bneg_err\n");
    let mut ok = true;
    if runs.len() != tasks.len() {
        eprintln!("Error [via-b]: se esperaban {} corridas PT, se obtuvieron {}.", tasks.len(), runs.len());
        ctx.had_err = true;
        ok = false;
    }
    for run in &runs {
        if run.replicas.len() < 12 {
            eprintln!(
                "Error [via-b]: corrida incompleta para N={}, modo={} ({} réplicas < 12).",
                run.n_elem,
                run.matter_mode,
                run.replicas.len()
            );
            ctx.had_err = true;
            ok = false;
            continue;
        }
        let mode_lbl = matter_mode_label(run.matter_mode);
        let Some(r0) = find_replica_near(&run.replicas, 0.0) else { continue; };
        let Some(rhi) = run.replicas.last() else { continue; };
        let Some(rneg) = run.replicas.first() else { continue; };
        let sum_vals = [
            run.swap_acceptance,
            run.beta_c_est,
            run.chi_peak,
            r0.dmm_mean,
            r0.dmm_err,
            rhi.s_mean,
            rhi.s_err,
            rneg.s_mean,
            rneg.s_err,
        ];
        if !ctx.check_all_finite(&format!("via-b(N={},mode={})", run.n_elem, run.matter_mode), &sum_vals) {
            ok = false;
            continue;
        }
        println!(
            "  N={:2} {:<13}: swap={:.2}, β_c={:.2} (χ_pk={:5.1}) | β=0: dMM={:.3}±{:.3} (τ={:.1}) | β=+1.35: S/N={:+.2}±{:.2} | β=-0.25: S/N={:+.2}±{:.2}",
            run.n_elem, mode_lbl, run.swap_acceptance, run.beta_c_est, run.chi_peak,
            r0.dmm_mean, r0.dmm_err, r0.tau_int, rhi.s_mean, rhi.s_err, rneg.s_mean, rneg.s_err
        );
        let mode_csv = escape_csv_field(mode_lbl);
        let _ = writeln!(
            summary,
            "{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
            run.n_elem, mode_csv, run.swap_acceptance, run.beta_c_est, run.chi_peak,
            r0.dmm_mean, r0.dmm_err, rhi.s_mean, rhi.s_err, rneg.s_mean, rneg.s_err
        );
        for rep in &run.replicas {
            let rep_vals = [
                rep.beta, rep.s_mean, rep.s_err, rep.dmm_mean, rep.dmm_err,
                rep.chi_s, rep.cv, rep.binder, rep.tau_int, rep.mat_mean,
            ];
            if !ctx.check_all_finite(&format!("via-b(N={},mode={},rep)", run.n_elem, run.matter_mode), &rep_vals) {
                ok = false;
                break;
            }
            let _ = writeln!(
                csv,
                "{},{},{:.4},{:.4},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6}",
                run.n_elem, mode_csv, run.swap_acceptance, rep.beta, rep.s_mean, rep.s_err,
                rep.dmm_mean, rep.dmm_err, rep.chi_s, rep.cv, rep.binder, rep.tau_int, rep.mat_mean
            );
        }
    }
    if !ok {
        eprintln!("Error [via-b]: omitiendo escritura de CSV para preservar artefactos previos válidos.");
        return;
    }
    let ok1 = ctx.save_research("via_b_causal_pt_full.csv", &csv);
    let ok2 = ctx.save_research("via_b_causal_pt_scaling.csv", &summary);
    if ok1 && ok2 {
        println!(
            "  Exportado datos_investigacion/via_b_causal_pt_full.csv + via_b_causal_pt_scaling.csv ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

fn check_resume_precheck<F>(ctx: &mut CliCtx, resume: bool, validate_fn: F) -> bool
where
    F: FnOnce() -> Vec<String>,
{
    if !resume {
        return true;
    }
    let pre_errs = validate_fn();
    if !pre_errs.is_empty() {
        for e in &pre_errs {
            eprintln!("Error [via-b-fss --resume]: {e}");
        }
        ctx.had_err = true;
        return false;
    }
    true
}

pub fn run_via_b_fss(ctx: &mut CliCtx, resume: bool) {
    let t0 = Instant::now();
    println!(
        "=== 20. [Fase 19 — Vía B FSS] Parallel Tempering adaptativo 20 réplicas + checkpoints (N = 20, 28, 36, 48, 64, resume={}) ===",
        resume
    );
    let sizes = [20usize, 28, 36, 48, 64];
    let sweeps = [1600usize, 1400, 1200, 950, 650];
    if !check_resume_precheck(ctx, resume, || validate_via_b_fss_checkpoints(&sizes)) {
        return;
    }
    let ckpt_errs_before = pt_checkpoint_io_error_count();
    let (runs, fits) = run_via_b_fss_suite_ex(&sizes, &sweeps, true, resume);
    let ckpt_errs_runs: usize = runs.iter().map(|r| r.checkpoint_io_errors).sum();
    let ckpt_errs_new = ckpt_errs_runs.max(pt_checkpoint_io_error_count().saturating_sub(ckpt_errs_before));
    let mut csv_full = String::from("N,matter_mode,swap_acc,min_pair_swap,beta,s_mean,s_err,dmm_mean,dmm_err,chi_s,cv,binder,tau_int,mat_mean\n");
    let mut csv_sum = String::from("N,matter_mode,swap_acc,min_pair_swap,beta_c_main,chi_peak_main,binder_min_main,dmm_b0,dmm_b0_err,tau_b0,s_bhi,s_bneg\n");
    let mut ok = true;
    if ckpt_errs_new > 0 {
        eprintln!(
            "Error [via-b-fss]: se registraron {ckpt_errs_new} errores de E/S o corrupción de checkpoints durante la corrida."
        );
        ctx.had_err = true;
        ok = false;
    }
    if runs.is_empty() {
        eprintln!("Error [via-b-fss]: ninguna corrida FSS devolvió resultados.");
        ctx.had_err = true;
        ok = false;
    }
    for run in &runs {
        if run.replicas.is_empty() {
            eprintln!(
                "Error [via-b-fss]: corrida vacía para N={}, modo={}.",
                run.n_elem, run.matter_mode
            );
            ctx.had_err = true;
            ok = false;
            continue;
        }
        let lbl = matter_mode_label(run.matter_mode);
        let Some(r0) = select_beta_zero_replica(&run.replicas, run.beta_zero_idx) else {
            eprintln!(
                "Error [via-b-fss]: beta_zero_idx={} inválido o no corresponde a β=0 para N={}, modo={}.",
                run.beta_zero_idx, run.n_elem, run.matter_mode
            );
            ctx.had_err = true;
            ok = false;
            continue;
        };
        let rhi = &run.replicas[run.replicas.len() - 1];
        let rneg = &run.replicas[0];
        let sum_vals = [
            run.swap_acceptance, run.min_pair_swap, run.beta_c_main, run.chi_peak_main,
            run.binder_min_main, r0.dmm_mean, r0.dmm_err, r0.tau_int, rhi.s_mean, rneg.s_mean,
        ];
        if !ctx.check_all_finite(&format!("via-b-fss(N={},mode={})", run.n_elem, run.matter_mode), &sum_vals) {
            ok = false;
            continue;
        }
        println!(
            "  N={:2} {:<13}: swap={:.2} (min={:.2}), β_c={:.3} (χ={:6.1}, B4_min={:+.2}) | β=0: dMM={:.3}±{:.3} (τ={:.1})",
            run.n_elem, lbl, run.swap_acceptance, run.min_pair_swap, run.beta_c_main, run.chi_peak_main,
            run.binder_min_main, r0.dmm_mean, r0.dmm_err, r0.tau_int
        );
        let lbl_csv = escape_csv_field(lbl);
        let _ = writeln!(
            csv_sum,
            "{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3},{:.4},{:.4}",
            run.n_elem, lbl_csv, run.swap_acceptance, run.min_pair_swap, run.beta_c_main, run.chi_peak_main,
            run.binder_min_main, r0.dmm_mean, r0.dmm_err, r0.tau_int, rhi.s_mean, rneg.s_mean
        );
        for rep in &run.replicas {
            let rep_vals = [
                rep.beta, rep.s_mean, rep.s_err, rep.dmm_mean, rep.dmm_err,
                rep.chi_s, rep.cv, rep.binder, rep.tau_int, rep.mat_mean,
            ];
            if !ctx.check_all_finite(&format!("via-b-fss(N={},mode={},rep)", run.n_elem, run.matter_mode), &rep_vals) {
                ok = false;
                break;
            }
            let _ = writeln!(
                csv_full,
                "{},{},{:.4},{:.4},{:.5},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6}",
                run.n_elem, lbl_csv, run.swap_acceptance, run.min_pair_swap, rep.beta, rep.s_mean, rep.s_err,
                rep.dmm_mean, rep.dmm_err, rep.chi_s, rep.cv, rep.binder, rep.tau_int, rep.mat_mean
            );
        }
    }
    let prov = build_provenance_json_fields();
    let mut json = format!(
        "{{\n{prov}  \"via\": {},\n  \"replicas\": 20,\n  \"resume\": {},\n  \"sizes\": [20, 28, 36, 48, 64],\n  \"fits\": [\n",
        escape_json_str("B-FSS"),
        resume
    );
    println!("  --- Ajustes FSS (N = 20..64) ---");
    for (idx, f) in fits.iter().enumerate() {
        let lbl = matter_mode_label(f.matter_mode);
        let fit_vals = [
            f.gamma_chi, f.r2_chi, f.dmm_inf, f.dmm_slope, f.beta_c_inf, f.min_swap_all_n, f.binder_min_largest,
        ];
        if !ctx.check_all_finite(&format!("via-b-fss(fit,mode={})", f.matter_mode), &fit_vals) {
            ok = false;
        }
        println!(
            "  {:<13}: χ_pk ∝ N^{:.3} (R²={:.3}) | d_MM(∞)={:.4} (b={:+.2}/N) | β_c(∞)={:.4} | min_swap={:.2} | B4_min(64)={:+.3}",
            lbl, f.gamma_chi, f.r2_chi, f.dmm_inf, f.dmm_slope, f.beta_c_inf, f.min_swap_all_n, f.binder_min_largest
        );
        let _ = writeln!(
            json,
            "    {{\"mode\": {}, \"gamma_chi\": {}, \"r2_chi\": {}, \"dmm_inf\": {}, \"dmm_slope\": {}, \"beta_c_inf\": {}, \"min_swap\": {}, \"binder_min_64\": {}}}{}",
            escape_json_str(lbl),
            format_json_f64(f.gamma_chi, 4),
            format_json_f64(f.r2_chi, 4),
            format_json_f64(f.dmm_inf, 4),
            format_json_f64(f.dmm_slope, 4),
            format_json_f64(f.beta_c_inf, 4),
            format_json_f64(f.min_swap_all_n, 4),
            format_json_f64(f.binder_min_largest, 4),
            if idx + 1 < fits.len() { "," } else { "" }
        );
    }
    json.push_str("  ]\n}\n");
    if !ok || fits.is_empty() {
        if fits.is_empty() {
            eprintln!("Error [via-b-fss]: no se generaron ajustes FSS.");
            ctx.had_err = true;
        }
        eprintln!("Error [via-b-fss]: omitiendo escritura de artefactos FSS para preservar datos previos válidos.");
        return;
    }
    let ok1 = ctx.save_research("via_b_fss_20rep_full.csv", &csv_full);
    let ok2 = ctx.save_research("via_b_fss_20rep_summary.csv", &csv_sum);
    let ok3 = ctx.save_research("via_b_fss_fits.json", &json);
    if ok1 && ok2 && ok3 {
        println!(
            "  Exportado datos_investigacion/via_b_fss_20rep_*.csv + via_b_fss_fits.json + checkpoints/ ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

pub fn run_via_b_wl(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 23. [Fase 20 — Vía B Wang–Landau + m/N_f] Reponderación continua sobre barrera 1.er orden + barrido masa/N_f ===");
    let wl_tasks: [(usize, usize, usize); 7] = [
        (20, 0, 5000),
        (28, 0, 5000),
        (36, 0, 4500),
        (48, 0, 4000),
        (20, 1, 4500),
        (28, 1, 4000),
        (36, 1, 3500),
    ];
    let mut wl_dispatch: Vec<(usize, usize, usize, usize)> = wl_tasks
        .iter()
        .enumerate()
        .map(|(i, &(n, nf, st))| (i, n, nf, st))
        .collect();
    wl_dispatch.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0)));
    let mut wl_runs_idx = par_map_indexed(&wl_dispatch, |_, &(i, n, nf, st)| {
        (i, run_via_b_wang_landau_2d(n, nf, 0.80, st, 0x20B0_7777 ^ (i as u64 * 104729)))
    });
    wl_runs_idx.sort_by_key(|(i, _)| *i);
    let wl_runs: Vec<_> = wl_runs_idx.into_iter().map(|(_, w)| w).collect();
    let mut wl_ok = true;
    if wl_runs.len() != wl_tasks.len() {
        eprintln!(
            "Error [via-b-wl]: se esperaban {} corridas WL, se obtuvieron {}.",
            wl_tasks.len(),
            wl_runs.len()
        );
        ctx.had_err = true;
        wl_ok = false;
    }
    let mut csv_wl = String::from("N,Nf,m_scalar,beta_c_wl,chi_peak_wl,binder_min_wl,latent_heat,barrier_df,dmm_b0,visited_frac\n");
    for w in &wl_runs {
        let vals = [
            w.m_scalar, w.beta_c_wl, w.chi_peak_wl, w.binder_min_wl,
            w.latent_heat, w.barrier_df, w.dmm_b0, w.visited_frac,
        ];
        if !ctx.check_all_finite(&format!("via-b-wl(N={},Nf={})", w.n_elem, w.nf), &vals) {
            wl_ok = false;
            continue;
        }
        println!(
            "  WL N={:2}, Nf={}: β_c={:.3}, χ_pk={:6.1}, B4_min={:+.3}, Δs={:.2}, ΔF={:.2}, d_MM(0)={:.3}, vis={:.2}",
            w.n_elem, w.nf, w.beta_c_wl, w.chi_peak_wl, w.binder_min_wl, w.latent_heat, w.barrier_df, w.dmm_b0, w.visited_frac
        );
        let _ = writeln!(
            csv_wl,
            "{},{},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
            w.n_elem, w.nf, w.m_scalar, w.beta_c_wl, w.chi_peak_wl, w.binder_min_wl, w.latent_heat, w.barrier_df, w.dmm_b0, w.visited_frac
        );
    }
    let sweep = run_via_b_matter_mass_nf_sweep(36, 900, 0x20B0_9999);
    let mut sw_ok = !sweep.is_empty();
    if sweep.is_empty() {
        eprintln!("Error [via-b-wl]: barrido de masa/N_f devolvió 0 filas.");
        ctx.had_err = true;
    }
    let mut csv_sw = String::from("N,Nf,m_scalar,dmm_mean,dmm_err,tau_int\n");
    println!("  --- Barrido de masa m y especies N_f = 0..8 en β = 0 (N = 36) ---");
    for r in &sweep {
        if !ctx.check_len("run_via_b_matter_mass_nf_sweep(row)", r, 5)
            || !ctx.check_all_finite("run_via_b_matter_mass_nf_sweep(row)", &r[..5])
        {
            sw_ok = false;
            continue;
        }
        println!(
            "  Nf={:.0}, m={:.2}: d_MM={:.4}±{:.4} (τ_int={:.2})",
            r[0], r[1], r[2], r[3], r[4]
        );
        let _ = writeln!(csv_sw, "36,{:.0},{:.2},{:.6},{:.6},{:.4}", r[0], r[1], r[2], r[3], r[4]);
    }
    let saved_wl = if wl_ok {
        ctx.save_research("via_b_wl_multicanonical.csv", &csv_wl)
    } else {
        eprintln!("Error [via-b-wl]: omitiendo escritura de via_b_wl_multicanonical.csv para preservar datos previos válidos.");
        false
    };
    let saved_sw = if sw_ok {
        ctx.save_research("via_b_matter_mass_nf.csv", &csv_sw)
    } else {
        eprintln!("Error [via-b-wl]: omitiendo escritura de via_b_matter_mass_nf.csv para preservar datos previos válidos.");
        false
    };
    if saved_wl && saved_sw {
        println!(
            "  Exportado datos_investigacion/via_b_wl_multicanonical.csv + via_b_matter_mass_nf.csv ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

pub fn run_via_b_multiseed(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 26. [Auditoría publicación — Vía B] Wang–Landau multi-semilla (5 semillas × 6 puntos) + escalado gran N_f (N = 24, 36, 48) ===");
    let wl_specs: [(usize, usize, usize); 6] = [
        (20, 0, 4200),
        (28, 0, 4200),
        (36, 0, 3800),
        (20, 1, 3800),
        (28, 1, 3500),
        (36, 1, 3000),
    ];
    let n_seeds = 5usize;
    let mut wl_jobs = Vec::new();
    for (gi, &(n, nf, st)) in wl_specs.iter().enumerate() {
        for s in 0..n_seeds {
            let seed = 0x20B5_0001u64
                ^ ((gi as u64 + 1).wrapping_mul(104729))
                ^ ((s as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            wl_jobs.push((wl_jobs.len(), gi, n, nf, st, seed));
        }
    }
    let mut wl_dispatch = wl_jobs.clone();
    wl_dispatch.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.3.cmp(&a.3)).then_with(|| a.0.cmp(&b.0)));
    let mut wl_all_idx = par_map_indexed(&wl_dispatch, |_, &(ord, gi, n, nf, st, sd)| {
        (ord, gi, run_via_b_wang_landau_2d(n, nf, 0.80, st, sd))
    });
    wl_all_idx.sort_by_key(|(ord, _, _)| *ord);
    let wl_all: Vec<_> = wl_all_idx.into_iter().map(|(_, gi, w)| (gi, w)).collect();
    let mut wl_ok = true;
    if wl_all.len() != wl_jobs.len() {
        eprintln!(
            "Error [via-b-multiseed]: se esperaban {} corridas WL, se obtuvieron {}.",
            wl_jobs.len(),
            wl_all.len()
        );
        ctx.had_err = true;
        wl_ok = false;
    }
    // Paralelizar los 6 diagnósticos multi-cadena Gelman–Rubin R̂ (orden LPT por N y Nf descendente)
    let mut rhat_dispatch: Vec<(usize, usize, usize)> = wl_specs
        .iter()
        .enumerate()
        .map(|(gi, &(n, nf, _))| (gi, n, nf))
        .collect();
    rhat_dispatch.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0)));
    let mut rhat_idx = par_map_indexed(&rhat_dispatch, |_, &(gi, n, nf)| {
        let diag = qca_spacetime_lab::via_b_causal_pt::run_via_b_multichain_rhat(
            n,
            nf,
            0.80,
            600,
            4,
            0x20B5_AA01 ^ ((gi as u64 + 1).wrapping_mul(7919)),
        );
        (gi, diag.get(3).copied().unwrap_or(f64::NAN))
    });
    rhat_idx.sort_by_key(|(gi, _)| *gi);
    let rhat_by_group: Vec<f64> = rhat_idx.into_iter().map(|(_, v)| v).collect();

    let mut csv_ms = String::from("N,Nf,n_seeds,beta_c_mean,beta_c_sem,chi_mean,chi_sem,ds_mean,ds_sem,df_mean,df_sem,dmm0_mean,dmm0_sem,vis_mean\n");
    for (gi, &(n, nf, _)) in wl_specs.iter().enumerate() {
        let sub: Vec<_> = wl_all.iter().filter(|(i, _)| *i == gi).map(|(_, w)| w).collect();
        if sub.len() != n_seeds {
            eprintln!(
                "Error [via-b-multiseed]: N={n}, Nf={nf} devolvió {} semillas (esperadas {n_seeds}).",
                sub.len()
            );
            ctx.had_err = true;
            wl_ok = false;
        }
        if sub.is_empty() {
            continue;
        }
        let (bc_m, bc_e) = mean_and_sem(&sub.iter().map(|w| w.beta_c_wl).collect::<Vec<_>>());
        let (ch_m, ch_e) = mean_and_sem(&sub.iter().map(|w| w.chi_peak_wl).collect::<Vec<_>>());
        let (ds_m, ds_e) = mean_and_sem(&sub.iter().map(|w| w.latent_heat).collect::<Vec<_>>());
        let (df_m, df_e) = mean_and_sem(&sub.iter().map(|w| w.barrier_df).collect::<Vec<_>>());
        let (d0_m, d0_e) = mean_and_sem(&sub.iter().map(|w| w.dmm_b0).collect::<Vec<_>>());
        let (vs_m, _) = mean_and_sem(&sub.iter().map(|w| w.visited_frac).collect::<Vec<_>>());
        let rhat_d0 = rhat_by_group.get(gi).copied().unwrap_or(f64::NAN);
        let ms_vals = [bc_m, bc_e, ch_m, ch_e, ds_m, ds_e, df_m, df_e, d0_m, d0_e, vs_m];
        if !ctx.check_all_finite(&format!("via-b-multiseed(N={n},Nf={nf})"), &ms_vals) {
            wl_ok = false;
            continue;
        }
        if !rhat_d0.is_finite() {
            eprintln!(
                "Aviso [via-b-multiseed]: R̂(β=0) diagnóstico no finito para N={n}, Nf={nf} (no afecta a las columnas exportadas)."
            );
        }
        println!(
            "  WL {}-seed N={:2}, Nf={}: β_c={:.4}±{:.4}, χ={:6.1}±{:4.1}, Δs={:.2}±{:.2}, ΔF={:.2}±{:.2}, d_MM(0)={:.3}±{:.3}, vis={:.0}%, R̂(β=0)={:.4}",
            sub.len(), n, nf, bc_m, bc_e, ch_m, ch_e, ds_m, ds_e, df_m, df_e, d0_m, d0_e, 100.0 * vs_m, rhat_d0
        );
        let _ = writeln!(
            csv_ms,
            "{},{},{},{:.5},{:.5},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
            n, nf, sub.len(), bc_m, bc_e, ch_m, ch_e, ds_m, ds_e, df_m, df_e, d0_m, d0_e, vs_m
        );
    }

    let mut nf_jobs = Vec::new();
    for &n in &[24usize, 36, 48] {
        let sw = if n <= 24 { 1000usize } else if n <= 36 { 800 } else { 550 };
        for &nf in &[0usize, 2, 4, 6, 8] {
            nf_jobs.push((nf_jobs.len(), n, nf, sw));
        }
    }
    let mut nf_dispatch = nf_jobs.clone();
    nf_dispatch.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0)));
    let mut nf_rows_idx = par_map_indexed(&nf_dispatch, |_, &(i, n, nf, sw)| {
        (i, run_via_b_large_nf_point(n, nf, 0.80, sw, 0x20B6_1111 ^ (i as u64 * 7919)))
    });
    nf_rows_idx.sort_by_key(|(i, _)| *i);
    let nf_rows: Vec<_> = nf_rows_idx.into_iter().map(|(_, r)| r).collect();
    let mut nf_ok = true;
    if nf_rows.len() != nf_jobs.len() {
        eprintln!(
            "Error [via-b-multiseed]: se esperaban {} puntos gran-Nf, se obtuvieron {}.",
            nf_jobs.len(),
            nf_rows.len()
        );
        ctx.had_err = true;
        nf_ok = false;
    }
    let mut csv_nf = String::from("N,Nf,m_scalar,dmm_mean,dmm_err,tau_int\n");
    println!("  --- Escalado finito de la transición a gran N_f (β = 0, m = 0,80) ---");
    for r in &nf_rows {
        if !ctx.check_len("run_via_b_large_nf_point(row)", r, 5)
            || !ctx.check_all_finite("run_via_b_large_nf_point(row)", &r[..5])
        {
            nf_ok = false;
            continue;
        }
        println!("  N={:2.0}, Nf={:.0}: d_MM={:.4}±{:.4} (τ_int={:.2})", r[0], r[1], r[2], r[3], r[4]);
        let _ = writeln!(csv_nf, "{:.0},{:.0},0.80,{:.6},{:.6},{:.4}", r[0], r[1], r[2], r[3], r[4]);
    }
    let saved_ms = if wl_ok {
        ctx.save_research("via_b_wl_multiseed.csv", &csv_ms)
    } else {
        eprintln!("Error [via-b-multiseed]: omitiendo escritura de via_b_wl_multiseed.csv para preservar datos previos válidos.");
        false
    };
    let saved_nf = if nf_ok {
        ctx.save_research("via_b_large_nf_fss.csv", &csv_nf)
    } else {
        eprintln!("Error [via-b-multiseed]: omitiendo escritura de via_b_large_nf_fss.csv para preservar datos previos válidos.");
        false
    };
    if saved_ms && saved_nf {
        println!(
            "  Exportado datos_investigacion/via_b_wl_multiseed.csv + via_b_large_nf_fss.csv ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{check_resume_precheck, select_beta_zero_replica};
    use crate::common::CliCtx;
    use qca_spacetime_lab::via_b_causal_pt::{validate_via_b_fss_checkpoints, PtReplicaResult};

    fn make_rep(beta: f64, dmm: f64) -> PtReplicaResult {
        PtReplicaResult {
            beta,
            s_mean: 0.0,
            s_err: 0.0,
            dmm_mean: dmm,
            dmm_err: 0.01,
            chi_s: 1.0,
            cv: 1.0,
            binder: 0.5,
            tau_int: 1.0,
            mat_mean: 0.0,
        }
    }

    #[test]
    fn select_beta_zero_replica_validates_bounds_and_zero_beta() {
        let reps = vec![make_rep(-0.1, 1.9), make_rep(0.0, 2.01), make_rep(1.35, 1.1)];
        let rep = select_beta_zero_replica(&reps, 1).expect("exact beta==0.0 replica must be selected");
        assert!((rep.dmm_mean - 2.01).abs() < 1e-12);

        // P2-8: índice fuera de rango nunca debe clampar silenciosamente a la última réplica cristalina (beta=1.35)
        assert!(select_beta_zero_replica(&reps, 99).is_none());

        // P2-8: índice que apunta a beta != 0 debe rechazarse
        assert!(select_beta_zero_replica(&reps, 2).is_none());

        // P2-8: beta no finito debe rechazarse
        let nan_reps = vec![make_rep(f64::NAN, 2.0)];
        assert!(select_beta_zero_replica(&nan_reps, 0).is_none());

        // P3-3: slice vacío debe rechazarse
        assert!(select_beta_zero_replica(&[], 0).is_none());
    }

    #[test]
    fn resume_precheck_aborts_on_errors_and_skips_when_disabled() {
        // P3-3: con resume=true y errores de checkpoint, aborta y marca ctx.had_err = true
        let mut ctx = CliCtx::new();
        let ok = check_resume_precheck(&mut ctx, true, || {
            vec!["checkpoint 'via_b_N20_m0' corrupto: JSON inválido".to_string()]
        });
        assert!(!ok, "resume=true con errores debe abortar");
        assert!(ctx.had_err, "resume=true con errores debe activar ctx.had_err");

        // Con resume=true y sin errores, permite continuar
        let mut ctx_ok = CliCtx::new();
        assert!(check_resume_precheck(&mut ctx_ok, true, Vec::new));
        assert!(!ctx_ok.had_err);

        // Con resume=false, ni siquiera invoca el validador
        let mut ctx_fresh = CliCtx::new();
        let mut called = false;
        let fresh_ok = check_resume_precheck(&mut ctx_fresh, false, || {
            called = true;
            vec!["should not be called".to_string()]
        });
        assert!(fresh_ok && !called && !ctx_fresh.had_err);
    }

    #[test]
    fn validate_repo_via_b_fss_checkpoints_has_no_corruption() {
        // Verifica los checkpoints publicados en datos_investigacion/checkpoints/ (o NotFound si ausentes)
        let errs = validate_via_b_fss_checkpoints(&[20, 28, 36, 48, 64]);
        assert!(errs.is_empty(), "Checkpoints publicados corruptos: {errs:?}");
    }
}
