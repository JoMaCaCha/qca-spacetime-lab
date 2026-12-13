//! Subcomandos de la Vía A (`via-a`, `via-a-chiral`, `via-a-yee4`).

use crate::common::CliCtx;
use qca_spacetime_lab::research_io::{
    build_provenance_json_fields, escape_json_str, format_json_exp, format_json_f64,
};
use qca_spacetime_lab::via_a_qca4::{
    run_via_a_chiral_kaplan_sen_n4, run_via_a_coupled_yee4_3d, run_via_a_realspace_n4_qca,
};
use std::time::Instant;

pub fn run_via_a(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 16. [Fase 18 — Vía A] QCA 3+1D isotrópico n = 4 en espacio real (U(1) exacto, S₂ vs S₄) + auditoría fotones ===");
    let out = run_via_a_realspace_n4_qca(0.25);
    if !ctx.check_len("run_via_a_realspace_n4_qca", &out, 39) {
        return;
    }
    println!(
        "  Espacio real 6³ (U(1) + Maxwell): norm_drift={:.2e}, gauss={:.2e}, gauge_dens={:.2e}, gauge_E={:.2e}",
        out[0], out[1], out[2], out[3]
    );
    println!(
        "  Circuito local 2×2×2 Bloch: S₂(spr={:.3e}, mean={:+.3e}, |c-1|={:.2e}, asym={:.2e}) | S₄(spr={:.3e}, mean={:+.3e}, |c-1|={:.2e}, asym={:.2e}, corner_gap={:.4})",
        out[4], out[5], out[37], out[6], out[7], out[8], out[38], out[9], out[10]
    );
    let pnames = [
        "Mlodinow-Brun-2025",
        "Bisio-DAriano-Perinotti-2016",
        "Eon-et-al-Fijo-2023",
        "Eon-et-al-Palindromico-2023",
        "Yee4-S4-Nuevo",
    ];
    let mut csv = String::from("modelo,cpt_asym,a2_spread,a2_mean,corner_gap,pass_n4\n");
    csv.push_str(&format!(
        "Fermion-IsoSCFCC-S2,{:.6e},{:.6e},{:.6e},0.0,0\n",
        out[6], out[4], out[5]
    ));
    let s4_pass_n4 = u8::from(
        out[9].is_finite()
            && out[7].is_finite()
            && out[8].is_finite()
            && out[10].is_finite()
            && out[9] < 1e-12
            && out[7] < 5e-4
            && out[8].abs() < 5e-4
            && out[10] > 1.0,
    );
    csv.push_str(&format!(
        "Fermion-IsoSCFCC-S4,{:.6e},{:.6e},{:.6e},{:.6},{}\n",
        out[9], out[7], out[8], out[10], s4_pass_n4
    ));
    for (i, nm) in pnames.iter().enumerate() {
        let r = &out[(12 + 5 * i)..(12 + 5 * (i + 1))];
        println!(
            "  {:<30}: asym={:.2e}, A2_spr={:.2e}, A2_mean={:+.2e}, corner_gap={:.3}, pass_n4={:.0}",
            nm, r[0], r[1], r[2], r[3], r[4]
        );
        csv.push_str(&format!(
            "{},{:.6e},{:.6e},{:.6e},{:.6},{:.0}\n",
            nm, r[0], r[1], r[2], r[3], r[4]
        ));
    }
    let prov = build_provenance_json_fields();
    let json = format!(
        "{{\n{prov}  \"via\": {},\n  \"dt\": {},\n  \"r_wilson\": {},\n  \"grid_realspace\": {},\n  \"norm_drift\": {},\n  \"gauss_residual\": {},\n  \"gauge_density_err\": {},\n  \"gauge_e_err\": {},\n  \"s2_a2_spread\": {},\n  \"s2_a2_mean\": {},\n  \"s4_a2_spread\": {},\n  \"s4_a2_mean\": {},\n  \"s4_corner_gap\": {},\n  \"s4_pass_n4\": {}\n}}\n",
        escape_json_str("A"),
        format_json_f64(0.25, 2),
        format_json_f64(2.0 / 3.0f64.sqrt(), 16),
        escape_json_str("6x6x6"),
        format_json_exp(out[0], 6),
        format_json_exp(out[1], 6),
        format_json_exp(out[2], 6),
        format_json_exp(out[3], 6),
        format_json_exp(out[4], 6),
        format_json_exp(out[5], 6),
        format_json_exp(out[7], 6),
        format_json_exp(out[8], 6),
        format_json_f64(out[10], 6),
        s4_pass_n4,
    );
    ctx.save_research("via_a_qca_n4.csv", &csv);
    ctx.save_research("via_a_resumen.json", &json);
    println!(
        "  Exportado datos_investigacion/via_a_qca_n4.csv + via_a_resumen.json ({:.2} s)",
        t0.elapsed().as_secs_f64()
    );
}

pub fn run_via_a_chiral(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 19. [Fase 19 — Vía A quiral 4+1D] Kaplan–Sen en losa abierta (SC vs Iso-SC+FCC vs Symanzik-4 n = 4) ===");
    let out = run_via_a_chiral_kaplan_sen_n4(14, 0.55);
    let names = ["SC-Kaplan-Sen", "Iso-SC+FCC-Kaplan-Sen", "Symanzik4-Kaplan-Sen"];
    if !ctx.check_len("run_via_a_chiral_kaplan_sen_n4", &out, 7 * names.len()) {
        return;
    }
    let mut csv = String::from("modelo,chi_left,chi_right,net_chiral,a2_spread,a2_mean,corner_gap,tier\n");
    for (i, nm) in names.iter().enumerate() {
        let r = &out[(7 * i)..(7 * (i + 1))];
        println!(
            "  {:<24}: ⟨γ⁵⟩_L={:+.4}, ⟨γ⁵⟩_R={:+.4}, suma={:+.2e}, spr(A₂)={:.3e}, ⟨A₂⟩={:+.3e}, gap={:.3}, tier={:.0}",
            nm, r[0], r[1], r[2], r[3], r[4], r[5], r[6]
        );
        csv.push_str(&format!(
            "{},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6},{:.0}\n",
            nm, r[0], r[1], r[2], r[3], r[4], r[5], r[6]
        ));
    }
    ctx.save_research("via_a_chiral_kaplan_sen_n4.csv", &csv);
    println!(
        "  Exportado datos_investigacion/via_a_chiral_kaplan_sen_n4.csv ({:.2} s)",
        t0.elapsed().as_secs_f64()
    );
}

pub fn run_via_a_yee4(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 22. [Fase 20 — Vía A Yee-4 S₄] Acoplamiento real 6³ (Iso-SC+FCC S₄ + Yee-4 S₄) + propagación polarizada 16³ ===");
    let out = run_via_a_coupled_yee4_3d(0.25);
    if !ctx.check_len("run_via_a_coupled_yee4_3d", &out, 13) {
        return;
    }
    println!(
        "  Malla 6³ acoplada: norm_drift={:.2e}, gauss={:.2e}, gauge_ρ={:.2e}, gauge_E={:.2e}",
        out[0], out[1], out[2], out[3]
    );
    println!(
        "  Malla 16³ real: Yee-2 c_ax={:.6}, c_dg={:.6} (Δ={:.2e}) | Yee-4 S₄ c_ax={:.6}, c_dg={:.6}, c_obl={:.6} (Δ={:.2e}, mejora {:.1}×)",
        out[4], out[5], (out[5] - out[4]).abs(), out[6], out[7], out[8], (out[7] - out[6]).abs(), out[12]
    );
    let biref_ratio = out[10] / out[9].max(1e-16);
    println!(
        "  Birrefringencia 45° k=(2π/16)(2,1,1), T=10: Yee-4 fuga={:.2e} vs Mlodinow–Brun Δθ={:.4} rad ({:.0}× menor), drift_E={:.2e}",
        out[9], out[10], biref_ratio, out[11]
    );
    let prov = build_provenance_json_fields();
    let json = format!(
        "{{\n{prov}  \"via\": {},\n  \"norm_drift\": {},\n  \"gauss_residual\": {},\n  \"gauge_dens_err\": {},\n  \"gauge_e_err\": {},\n  \"c_ax_yee2\": {},\n  \"c_dg_yee2\": {},\n  \"c_ax_yee4\": {},\n  \"c_dg_yee4\": {},\n  \"c_obl_yee4\": {},\n  \"pol_leak_yee4_45deg\": {},\n  \"pol_rot_mlodinow_brun\": {},\n  \"biref_suppression_ratio\": {},\n  \"max_energy_drift_yee4\": {},\n  \"aniso_improvement_yee2_over_yee4\": {}\n}}\n",
        escape_json_str("A-Yee4"),
        format_json_exp(out[0], 6),
        format_json_exp(out[1], 6),
        format_json_exp(out[2], 6),
        format_json_exp(out[3], 6),
        format_json_f64(out[4], 8),
        format_json_f64(out[5], 8),
        format_json_f64(out[6], 8),
        format_json_f64(out[7], 8),
        format_json_f64(out[8], 8),
        format_json_exp(out[9], 6),
        format_json_f64(out[10], 6),
        format_json_f64(biref_ratio, 2),
        format_json_exp(out[11], 6),
        format_json_f64(out[12], 2),
    );
    ctx.save_research("via_a_coupled_yee4.json", &json);
    println!(
        "  Exportado datos_investigacion/via_a_coupled_yee4.json ({:.2} s)",
        t0.elapsed().as_secs_f64()
    );
}
