//! Subcomandos de la Vía A (`via-a`, `via-a-chiral`, `via-a-yee4`).

use crate::common::CliCtx;
use qca_spacetime_lab::research_io::{
    build_provenance_json_fields, escape_csv_field, escape_json_str, format_json_exp, format_json_f64,
};
use qca_spacetime_lab::via_a_qca4::{
    run_via_a_chiral_kaplan_sen_n4, run_via_a_coupled_yee4_3d, run_via_a_realspace_n4_qca,
};
use std::fmt::Write as _;
use std::time::Instant;

struct ViaARealspaceView<'a> {
    norm_drift: f64,
    gauss_res: f64,
    gauge_dens_err: f64,
    gauge_e_err: f64,
    s2_spread: f64,
    s2_mean: f64,
    s2_asym: f64,
    s2_dc: f64,
    s4_spread: f64,
    s4_mean: f64,
    s4_asym: f64,
    s4_dc: f64,
    s4_corner_gap: f64,
    photons_raw: &'a [f64],
}

impl<'a> ViaARealspaceView<'a> {
    fn from_slice(out: &'a [f64]) -> Option<Self> {
        if out.len() < 39 {
            return None;
        }
        Some(Self {
            norm_drift: out[0],
            gauss_res: out[1],
            gauge_dens_err: out[2],
            gauge_e_err: out[3],
            s2_spread: out[4],
            s2_mean: out[5],
            s2_asym: out[6],
            s2_dc: out[37],
            s4_spread: out[7],
            s4_mean: out[8],
            s4_asym: out[9],
            s4_dc: out[38],
            s4_corner_gap: out[10],
            photons_raw: &out[12..37],
        })
    }

    fn photon_row(&self, idx: usize) -> &[f64] {
        &self.photons_raw[(5 * idx)..(5 * (idx + 1))]
    }
}

struct ViaAYee4View {
    norm_drift: f64,
    gauss_res: f64,
    gauge_dens_err: f64,
    gauge_e_err: f64,
    c_ax_yee2: f64,
    c_dg_yee2: f64,
    c_ax_yee4: f64,
    c_dg_yee4: f64,
    c_obl_yee4: f64,
    pol_leak_yee4: f64,
    pol_rot_mb: f64,
    max_energy_drift: f64,
    aniso_improvement: f64,
}

impl ViaAYee4View {
    fn from_slice(out: &[f64]) -> Option<Self> {
        if out.len() < 13 {
            return None;
        }
        Some(Self {
            norm_drift: out[0],
            gauss_res: out[1],
            gauge_dens_err: out[2],
            gauge_e_err: out[3],
            c_ax_yee2: out[4],
            c_dg_yee2: out[5],
            c_ax_yee4: out[6],
            c_dg_yee4: out[7],
            c_obl_yee4: out[8],
            pol_leak_yee4: out[9],
            pol_rot_mb: out[10],
            max_energy_drift: out[11],
            aniso_improvement: out[12],
        })
    }
}

/// Criterio de aprobación `n = 4` para el circuito fermiónico local `Fermion-IsoSCFCC-S4`
/// en `dt = 0.25` (alineado con `tests::phase18::t186`: asimetría CPT < 1e-12, `A₂` suprimido
/// `< 5e-3` en dispersión y media, y ausencia de dobladores con `corner_gap > 1.0`).
pub(crate) fn fermion_s4_pass_n4(asym: f64, spread: f64, mean: f64, corner_gap: f64) -> u8 {
    u8::from(
        asym.is_finite()
            && spread.is_finite()
            && mean.is_finite()
            && corner_gap.is_finite()
            && asym < 1e-12
            && spread < 5e-3
            && mean.abs() < 5e-3
            && corner_gap > 1.0,
    )
}

pub fn run_via_a(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 16. [Fase 18 — Vía A] QCA 3+1D isotrópico n = 4 en espacio real (U(1) exacto, S₂ vs S₄) + auditoría fotones ===");
    let out = run_via_a_realspace_n4_qca(0.25);
    if !ctx.check_len("run_via_a_realspace_n4_qca", &out, 39) {
        return;
    }
    let Some(v) = ViaARealspaceView::from_slice(&out) else {
        return;
    };
    println!(
        "  Espacio real 6³ (U(1) + Maxwell): norm_drift={:.2e}, gauss={:.2e}, gauge_dens={:.2e}, gauge_E={:.2e}",
        v.norm_drift, v.gauss_res, v.gauge_dens_err, v.gauge_e_err
    );
    println!(
        "  Circuito local 2×2×2 Bloch: S₂(spr={:.3e}, mean={:+.3e}, |c-1|={:.2e}, asym={:.2e}) | S₄(spr={:.3e}, mean={:+.3e}, |c-1|={:.2e}, asym={:.2e}, corner_gap={:.4})",
        v.s2_spread, v.s2_mean, v.s2_dc, v.s2_asym, v.s4_spread, v.s4_mean, v.s4_dc, v.s4_asym, v.s4_corner_gap
    );
    let pnames = [
        "Mlodinow-Brun-2025",
        "Bisio-DAriano-Perinotti-2016",
        "Eon-et-al-Fijo-2023",
        "Eon-et-al-Palindromico-2023",
        "Yee4-S4-Nuevo",
    ];
    let mut csv = String::from("modelo,cpt_asym,a2_spread,a2_mean,corner_gap,pass_n4\n");
    let _ = writeln!(
        csv,
        "{},{:.6e},{:.6e},{:.6e},0.0,0",
        escape_csv_field("Fermion-IsoSCFCC-S2"),
        v.s2_asym, v.s2_spread, v.s2_mean
    );
    let s4_pass_n4 = fermion_s4_pass_n4(v.s4_asym, v.s4_spread, v.s4_mean, v.s4_corner_gap);
    let _ = writeln!(
        csv,
        "{},{:.6e},{:.6e},{:.6e},{:.6},{}",
        escape_csv_field("Fermion-IsoSCFCC-S4"),
        v.s4_asym, v.s4_spread, v.s4_mean, v.s4_corner_gap, s4_pass_n4
    );
    for (i, nm) in pnames.iter().enumerate() {
        let r = v.photon_row(i);
        println!(
            "  {:<30}: asym={:.2e}, A2_spr={:.2e}, A2_mean={:+.2e}, corner_gap={:.3}, pass_n4={:.0}",
            nm, r[0], r[1], r[2], r[3], r[4]
        );
        let _ = writeln!(
            csv,
            "{},{:.6e},{:.6e},{:.6e},{:.6},{:.0}",
            escape_csv_field(nm), r[0], r[1], r[2], r[3], r[4]
        );
    }
    if !ctx.check_all_finite("run_via_a_realspace_n4_qca", &out[..39]) {
        return;
    }
    let prov = build_provenance_json_fields();
    let json = format!(
        "{{\n{prov}  \"via\": {},\n  \"dt\": {},\n  \"r_wilson\": {},\n  \"grid_realspace\": {},\n  \"norm_drift\": {},\n  \"gauss_residual\": {},\n  \"gauge_density_err\": {},\n  \"gauge_e_err\": {},\n  \"s2_a2_spread\": {},\n  \"s2_a2_mean\": {},\n  \"s4_a2_spread\": {},\n  \"s4_a2_mean\": {},\n  \"s4_corner_gap\": {},\n  \"s4_pass_n4\": {}\n}}\n",
        escape_json_str("A"),
        format_json_f64(0.25, 2),
        format_json_f64(2.0 / 3.0f64.sqrt(), 16),
        escape_json_str("6x6x6"),
        format_json_exp(v.norm_drift, 6),
        format_json_exp(v.gauss_res, 6),
        format_json_exp(v.gauge_dens_err, 6),
        format_json_exp(v.gauge_e_err, 6),
        format_json_exp(v.s2_spread, 6),
        format_json_exp(v.s2_mean, 6),
        format_json_exp(v.s4_spread, 6),
        format_json_exp(v.s4_mean, 6),
        format_json_f64(v.s4_corner_gap, 6),
        s4_pass_n4,
    );
    let ok_csv = ctx.save_research("via_a_qca_n4.csv", &csv);
    let ok_json = ctx.save_research("via_a_resumen.json", &json);
    if ok_csv && ok_json {
        println!(
            "  Exportado datos_investigacion/via_a_qca_n4.csv + via_a_resumen.json ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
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
        let _ = writeln!(
            csv,
            "{},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6},{:.0}",
            escape_csv_field(nm), r[0], r[1], r[2], r[3], r[4], r[5], r[6]
        );
    }
    if !ctx.check_all_finite("run_via_a_chiral_kaplan_sen_n4", &out[..(7 * names.len())]) {
        return;
    }
    if ctx.save_research("via_a_chiral_kaplan_sen_n4.csv", &csv) {
        println!(
            "  Exportado datos_investigacion/via_a_chiral_kaplan_sen_n4.csv ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

pub fn run_via_a_yee4(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== 22. [Fase 20 — Vía A Yee-4 S₄] Acoplamiento real 6³ (Iso-SC+FCC S₄ + Yee-4 S₄) + propagación polarizada 16³ ===");
    let out = run_via_a_coupled_yee4_3d(0.25);
    if !ctx.check_len("run_via_a_coupled_yee4_3d", &out, 13) {
        return;
    }
    let Some(v) = ViaAYee4View::from_slice(&out) else {
        return;
    };
    println!(
        "  Malla 6³ acoplada: norm_drift={:.2e}, gauss={:.2e}, gauge_ρ={:.2e}, gauge_E={:.2e}",
        v.norm_drift, v.gauss_res, v.gauge_dens_err, v.gauge_e_err
    );
    println!(
        "  Malla 16³ real: Yee-2 c_ax={:.6}, c_dg={:.6} (Δ={:.2e}) | Yee-4 S₄ c_ax={:.6}, c_dg={:.6}, c_obl={:.6} (Δ={:.2e}, mejora {:.1}×)",
        v.c_ax_yee2, v.c_dg_yee2, (v.c_dg_yee2 - v.c_ax_yee2).abs(),
        v.c_ax_yee4, v.c_dg_yee4, v.c_obl_yee4, (v.c_dg_yee4 - v.c_ax_yee4).abs(), v.aniso_improvement
    );
    let biref_ratio = v.pol_rot_mb / qca_spacetime_lab::max_propagating_nan(v.pol_leak_yee4, 1e-16);
    println!(
        "  Birrefringencia 45° k=(2π/16)(2,1,1), T=10: Yee-4 fuga={:.2e} vs Mlodinow–Brun Δθ={:.4} rad ({:.0}× menor), drift_E={:.2e}",
        v.pol_leak_yee4, v.pol_rot_mb, biref_ratio, v.max_energy_drift
    );
    if !ctx.check_all_finite("run_via_a_coupled_yee4_3d", &out[..13]) || !ctx.check_all_finite("biref_ratio", &[biref_ratio]) {
        return;
    }
    let prov = build_provenance_json_fields();
    let json = format!(
        "{{\n{prov}  \"via\": {},\n  \"norm_drift\": {},\n  \"gauss_residual\": {},\n  \"gauge_dens_err\": {},\n  \"gauge_e_err\": {},\n  \"c_ax_yee2\": {},\n  \"c_dg_yee2\": {},\n  \"c_ax_yee4\": {},\n  \"c_dg_yee4\": {},\n  \"c_obl_yee4\": {},\n  \"pol_leak_yee4_45deg\": {},\n  \"pol_rot_mlodinow_brun\": {},\n  \"biref_suppression_ratio\": {},\n  \"max_energy_drift_yee4\": {},\n  \"aniso_improvement_yee2_over_yee4\": {}\n}}\n",
        escape_json_str("A-Yee4"),
        format_json_exp(v.norm_drift, 6),
        format_json_exp(v.gauss_res, 6),
        format_json_exp(v.gauge_dens_err, 6),
        format_json_exp(v.gauge_e_err, 6),
        format_json_f64(v.c_ax_yee2, 8),
        format_json_f64(v.c_dg_yee2, 8),
        format_json_f64(v.c_ax_yee4, 8),
        format_json_f64(v.c_dg_yee4, 8),
        format_json_f64(v.c_obl_yee4, 8),
        format_json_exp(v.pol_leak_yee4, 6),
        format_json_f64(v.pol_rot_mb, 6),
        format_json_f64(biref_ratio, 2),
        format_json_exp(v.max_energy_drift, 6),
        format_json_f64(v.aniso_improvement, 2),
    );
    if ctx.save_research("via_a_coupled_yee4.json", &json) {
        println!(
            "  Exportado datos_investigacion/via_a_coupled_yee4.json ({:.2} s)",
            t0.elapsed().as_secs_f64()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::fermion_s4_pass_n4;

    #[test]
    fn fermion_s4_pass_n4_matches_published_threshold() {
        // Valores publicados de Fermion-IsoSCFCC-S4 en dt = 0.25 (datos_investigacion/via_a_qca_n4.csv).
        assert_eq!(fermion_s4_pass_n4(6.328_271e-15, 6.055_284e-4, -1.860_622e-3, 2.309_536), 1);
        // Límite exacto del criterio (< 5e-3, < 1e-12, > 1.0): rechaza valores por encima o no finitos.
        assert_eq!(fermion_s4_pass_n4(6.3e-15, 5.0e-3, -1.0e-3, 2.3), 0);
        assert_eq!(fermion_s4_pass_n4(6.3e-15, 6.0e-4, -5.0e-3, 2.3), 0);
        assert_eq!(fermion_s4_pass_n4(1.0e-12, 6.0e-4, -1.0e-3, 2.3), 0);
        assert_eq!(fermion_s4_pass_n4(0.0, 6.0e-4, -1.0e-3, 1.0), 0);
        assert_eq!(fermion_s4_pass_n4(f64::NAN, 6.0e-4, -1.0e-3, 2.3), 0);
        assert_eq!(fermion_s4_pass_n4(0.0, f64::INFINITY, -1.0e-3, 2.3), 0);
    }
}
