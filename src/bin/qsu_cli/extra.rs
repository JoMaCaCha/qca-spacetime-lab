//! Subcomando `reverse-physics` (Fase 14 — Carcassi, Aidala et al. 2026).

use crate::common::CliCtx;
use qca_spacetime_lab::batch;
use std::time::Instant;

pub fn run_reverse_physics(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== [Fase 14 — Reverse Physics] Carcassi, Aidala et al. (2026) ===");
    let he = batch::run_reverse_physics_high_entropy_limit(1.6, 0.5, 2.0);
    if ctx.check_len("reverse_physics_high_entropy_limit", &he, 8) {
        println!(
            "  1) Límite clásico de alta entropía (arXiv:2411.00972, gato α=1,6, γ_th=0,5, n_th=2,0):"
        );
        println!(
            "     Vacío |S_Wig−S_vN| = {:.4} (exacto 1−ln2 = 0,3069); gato t=0→4: S_vN = {:.2e}→{:.4}, N_W = {:.4}→{:.2e}, |S_Wig−S_vN| = {:.4}, ΔqΔp = {:.3}, tr_err = {:.2e}",
            he[0], he[3], he[4], he[1], he[2], he[5], he[6], he[7]
        );
    }
    let cmp = batch::run_gaussian_same_purity_comparison(0.75, 0.10, 0.35, 0.2, 2.0);
    if ctx.check_len("gaussian_same_purity_comparison", &cmp, 8) {
        println!(
            "     Matiz 2 modos (Micheli et al., PRD 2026): igual pureza γ_A={:.6} = γ_B={:.6}, pero E_NA={:.4} (entrelazado) vs E_NB={:.4} (separable)",
            cmp[0], cmp[4], cmp[3], cmp[7]
        );
    }
    let ht = batch::run_reverse_physics_hilbert_topology();
    let (na, nb) = if ht.len() >= 3 && ht[0].is_finite() && ht[1].is_finite() && ht[0] >= 1.0 && ht[1] >= 1.0 {
        (ht[0] as usize, ht[1] as usize)
    } else {
        (0, 0)
    };
    let need_ht = na.checked_add(nb).and_then(|s| s.checked_mul(7)).and_then(|k| k.checked_add(3));
    if na == 0 || nb == 0 || need_ht.is_none_or(|need| ht.len() < need) {
        eprintln!(
            "ERROR: salida incompleta de reverse_physics_hilbert_topology (len={}, na={}, nb={})",
            ht.len(),
            na,
            nb
        );
        ctx.had_err = true;
    } else {
        let a0 = &ht[3..10];
        let af = &ht[3 + 7 * (na - 1)..3 + 7 * na];
        let b0 = &ht[3 + 7 * na..3 + 7 * (na + 1)];
        let bf = &ht[3 + 7 * (na + nb - 1)..3 + 7 * (na + nb)];
        println!(
            "  2a) Patología L² (ε=0,005 fija, n={:.0}→{:.0}): d_L2={:.4}→{:.4} (F={:.4}), Δ⟨H⟩={:.3}→{:.3}, W1_q={:.4}→{:.4}, d_H1={:.3}→{:.3}",
            a0[0], af[0], a0[2], af[2], af[3], a0[4], af[4], a0[5], af[5], a0[6], af[6]
        );
        println!(
            "  2b) Patología L² (ε_n=0,2/√n, n={:.0}→{:.0}): d_L2={:.4}→{:.4} (F={:.4}), Δ⟨H⟩={:.3}→{:.3}, W1_q={:.4}→{:.4}, d_H1={:.3}→{:.3} (err_quad={:.2e})",
            b0[0], bf[0], b0[2], bf[2], bf[3], b0[4], bf[4], b0[5], bf[5], b0[6], bf[6], ht[2]
        );
    }
    let lm = batch::run_reverse_physics_lindblad_measurement(2.5, 12.0);
    if ctx.check_len("reverse_physics_lindblad_measurement", &lm, 9) {
        println!(
            "  3) Medida no selectiva (Lüders degenerada) como Lindblad: dist_Lüders = {:.2e}, err_coh_deg = {:.2e}, err_Born = {:.2e}, S_vN = {:.2e}→{:.6} (H_Born={:.6}), mono_viol = {:.2e}, S_unit = {:.2e} ({:.2} s)",
            lm[0], lm[1], lm[2], lm[3], lm[4], lm[5], lm[6], lm[8], t0.elapsed().as_secs_f64()
        );
    }
}
