//! Subcomandos de las Fases 15, 16 y 17 (`schwinger` .. `study3`).

use crate::common::CliCtx;
use qca_spacetime_lab::batch;
use std::fmt::Write as _;
use std::time::Instant;

pub fn run_phase15_to_17(ctx: &mut CliCtx, task: &str, run_p15: bool, run_p16: bool, run_p17: bool) {
    if run_p15 || task == "schwinger" {
        let t0 = Instant::now();
        println!("=== 1. QFT 1+1D muchos cuerpos (MPS + MPO flujo eléctrico exacto): Modelo de Schwinger ===");
        let conf = batch::run_mps_schwinger_confinement(12, 0.5, 0.6, 0.5, 16);
        if ctx.check_len("mps_schwinger_confinement", &conf, 7)
            && ctx.check_all_finite("mps_schwinger_confinement", &conf[..7])
        {
            println!(
                "  Confinamiento (L=12, m=0,6, J=0,5): E0={:.4}, V(2)={:.4}, V(4)={:.4}, V(6)={:.4}, S_vN(0)={:.4}, S_vN(4)={:.4}, E_centro(4)={:.4}",
                conf[0], conf[1], conf[2], conf[3], conf[4], conf[5], conf[6]
            );
        }
        let sb = batch::run_mps_schwinger_string_breaking(12, 0.8, 0.15, 0.9, 6, 16, 0.08, 45);
        if ctx.check_len("mps_schwinger_string_breaking", &sb, 4)
            && ctx.check_all_finite("mps_schwinger_string_breaking", &sb[..4])
        {
            println!(
                "  Rotura cuántica de cuerda (L=12, d=6, m=0,15, J=0,9): E_c {:.3} → mín {:.3} → fin {:.3}; S_vN máx={:.4} ({:.2} s)",
                sb[0], sb[1], sb[2], sb[3], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "collins" {
        let t0 = Instant::now();
        println!("=== 2. Violación de Lorentz radiativa a un lazo (Collins et al., 2004) + MPS interactuante ===");
        let lv = batch::compute_collins_one_loop_lv(0.25, 1.2, 0.5, 1.0);
        if ctx.check_len("collins_one_loop_lv", &lv, 5) && ctx.check_all_finite("collins_one_loop_lv", &lv[..5]) {
            println!(
                "  Un lazo Yukawa 1+1D: δc²_cont(Λ=120)={:.3e}, δc²_red(r=1)={:.4e}, δc²_red(r=0)={:.4e}, Δc_especies={:.4e}",
                lv[0], lv[2], lv[3], lv[4]
            );
        }
        let v0 = batch::run_mps_interacting_velocity(16, 0.5, 0.0, 16, 0.08, 30);
        let v1 = batch::run_mps_interacting_velocity(16, 0.5, 0.22, 16, 0.08, 30);
        if ctx.check_len("mps_interacting_velocity(Δ=0)", &v0, 2)
            && ctx.check_all_finite("mps_interacting_velocity(Δ=0)", &v0[..2])
            && ctx.check_len("mps_interacting_velocity(Δ=0.22)", &v1, 2)
            && ctx.check_all_finite("mps_interacting_velocity(Δ=0.22)", &v1[..2])
        {
            println!(
                "  Cono de luz MPS XXZ: libre (Δ=0) v={:.4} (Bethe {:.4}); interactuante (Δ=0,22) v={:.4} (Bethe {:.4}) ({:.2} s)",
                v0[0], v0[1], v1[0], v1[1], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "causal-set" {
        let t0 = Instant::now();
        println!("=== 3. Espacio-tiempo discreto covariante (Conjuntos Causales + Grafo Dinámico) ===");
        let cs = batch::run_causal_set_analysis(200, 0.8, 24, 7);
        if ctx.check_len("causal_set_lorentz_test", &cs, 6) && ctx.check_all_finite("causal_set_lorentz_test", &cs[..6])
        {
            println!(
                "  Conjunto causal (N=200, boost η=0,8): d_MM={:.4} (exacto 2), Δenlaces={:.0}, grado_medio={:.2}, □_BD reposo={:.3} / boost={:.3} (exacto 2,0), distorsión cúbica={:.2}×",
                cs[0], cs[1], cs[2], cs[3], cs[4], cs[5]
            );
        }
        let dg = batch::run_dynamic_graph_walk(96, 0.25, 0.85, 0.35, 1.0, 55);
        if ctx.check_len("dynamic_graph_walk_test", &dg, 6) && ctx.check_all_finite("dynamic_graph_walk_test", &dg[..6])
        {
            println!(
                "  Grafo dinámico: x_plano={:.2}, x_curvo={:.2}, retraso_Shapiro={:.2} celdas, c_centro={:.3} vs c_plano={:.3}, err_norma={:.2e} ({:.2} s)",
                dg[0], dg[1], dg[2], dg[4], dg[3], dg[5], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "scan-3d" {
        let t0 = Instant::now();
        println!("=== 4. Búsqueda multihilo de caminatas 3D de tipo luz sin dobladores (§8.6) ===");
        let sr = batch::search_3d_lightlike_obstruction(24);
        if ctx.check_len("search_3d_lightlike_doublers", &sr, 7)
            && ctx.check_all_finite("search_3d_lightlike_doublers", &sr[..7])
        {
            println!(
                "  Weyl θ=0 hueco={:.4}; Gupta–Short simétrico (0,4) hueco={:.4}; mejor barrido 3D hueco={:.4} en θ=({:.2},{:.2},{:.2}), c={:.3} ({:.2} s)",
                sr[5], sr[6], sr[0], sr[1], sr[2], sr[3], sr[4], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "floquet-map" {
        let t0 = Instant::now();
        println!("=== 5. Aprendizaje del mapa discreto multicomponente de Floquet (§8.10) ===");
        let fm = batch::run_discover_discrete_floquet_map(0.5, -0.05, 0.5, 1);
        if ctx.check_len("discover_discrete_floquet_map", &fm, 7)
            && ctx.check_all_finite("discover_discrete_floquet_map", &fm[..7])
        {
            println!(
                "  Mapa aprendido: tasa={:.4e} (exacta {:.4e}, razón {:.4}) en q={:.3} (exacto {:.3}); err_moneda={:.2e}; EDP continua={:.1} ({:.2} s)",
                fm[0], fm[1], fm[0] / qca_spacetime_lab::max_propagating_nan(fm[1], 1e-30), fm[2], fm[3], fm[4], fm[6], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "fermion-lv" {
        println!("=== 6. Fermiones CPT-impares y umbral de Cohen–Glashow (§8.11) ===");
        let flv = batch::fermion_cpt_cohen_glashow_bounds();
        if ctx.check_len("fermion_cpt_lorentz_bounds", &flv, 5)
            && ctx.check_all_finite("fermion_cpt_lorentz_bounds", &flv[..5])
        {
            println!(
                "  A1_rms={:.4}; E_th(Δx=ℓ_P)={:.3e} GeV; Δx/ℓ_P < {:.3e} (IceCube 6 PeV), < {:.3e} (KM3NeT 220 PeV); asimetría palindrómica={:.2e}",
                flv[0], flv[1], flv[2], flv[3], flv[4]
            );
        }
    }

    if run_p16 || task == "dmrg" {
        let t0 = Instant::now();
        println!("=== 7. [Fase 16] DMRG variacional (Bethe + CFT c=1) y flujo RG de Lorentz (Chadha–Nielsen) ===");
        let r = batch::run_dmrg_xxz_cft_scaling(32, 4);
        if ctx.check_len("dmrg_xxz_cft_scaling", &r, 4) && ctx.check_all_finite("dmrg_xxz_cft_scaling", &r[..4]) {
            println!(
                "  DMRG XXZ Δ=1/2 (L=16..48): e_∞={:.6} (Bethe {:.6}, err={:.2e}), c_CFT={:.4} (exacto 1,0)",
                r[0], r[1], r[2], r[3]
            );
        }
        let rg = batch::run_two_species_lorentz_rg(10, 1.0, 0.5, 0.8, 24);
        if ctx.check_len("two_species_lorentz_rg_study", &rg, 9)
            && ctx.check_all_finite("two_species_lorentz_rg_study", &rg[..9])
        {
            println!(
                "  Dos especies DMRG + RG: ΔE_lig={:.4}, ⟨S^z_A S^z_B⟩={:.4}→{:.4}; QED M_P→m_e ratio={:.4} (falla); fuerte γ_*=0,90 δc_IR={:.2e} (γ_min={:.3}) ({:.2} s)",
                rg[0], rg[1], rg[2], rg[5], rg[7], rg[8], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p16 || task == "causal-mc" {
        let t0 = Instant::now();
        println!("=== 8. [Fase 16] Monte Carlo dinámico de conjuntos causales 2D (acción Benincasa–Dowker, Surya 2012) ===");
        let r = batch::run_causal_set_bd_mc(32, 1800, 16);
        if ctx.check_len("causal_set_bd_mc", &r, 8) && ctx.check_all_finite("causal_set_bd_mc", &r[..8]) {
            println!(
                "  β=0 (variedad 2D): S/N={:.3}, d_MM={:.3}, R={:.3} | β=2,0 (fase ordenada): S/N={:.3}, R={:.3} | β=-0,25 (bipartito): S/N={:.2}, N1/N={:.2} ({:.2} s)",
                r[0], r[1], r[2], r[3], r[5], r[6], r[7], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p16 || task == "su2-4d" {
        let t0 = Instant::now();
        println!("=== 9. [Fase 16] Yang–Mills cuántico SU(2) 3+1D euclídeo (Creutz 1980, baño térmico) ===");
        let r = batch::run_su2_4d_mc(6, 30, 50, 16);
        if ctx.check_len("lattice_su2_4d_mc", &r, 6) && ctx.check_all_finite("lattice_su2_4d_mc", &r[..6]) {
            println!(
                "  Malla 6⁴: β=1,0 ⟨P⟩={:.4} (fuerte {:.4}); β=3,0 ⟨P⟩={:.4} (débil {:.4}); confinamiento χ(2,2) β=1,5: {:.3}, β=2,0: {:.3} ({:.2} s)",
                r[0], r[1], r[2], r[3], r[4], r[5], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p16 || task == "spin2" {
        println!("=== 10. [Fase 16] Espín 2 frente a modelos escalares y teorema de Weinberg–Witten ===");
        let r = batch::run_spin2_emergent_gravity_check();
        if ctx.check_len("spin2_emergent_gravity_check", &r, 7)
            && ctx.check_all_finite("spin2_emergent_gravity_check", &r[..7])
        {
            println!(
                "  Polarizaciones TT err={:.1e}, rot45° espín-2 err={:.1e}, deflexión luz (Einstein/Nordström/Refract)=({:.1}, {:.1}, {:.1}), proy_WW(|h|=2)={:.1e}",
                r[0], r[1], r[2], r[3], r[4], r[6]
            );
        }
    }

    if run_p16 || task == "noncubic" {
        let t0 = Instant::now();
        println!("=== 11. [Fase 16] Redes 3D no cúbicas (SC/BCC/FCC/isotrópica) y verosimilitud sobre catálogos reales ===");
        let m = batch::run_noncubic_lattice_lv_map();
        if ctx.check_len("noncubic_lattice_lv_map", &m, 11)
            && ctx.check_all_finite("noncubic_lattice_lv_map", &m[..11])
        {
            println!(
                "  Anisotropía A₂: SC={:.4}, BCC={:.4}, FCC={:.4}, SC+FCC isotrópica={:.2e} (O(k⁴)={:.4}); asim CPT BCC fija={:.3e}",
                m[1], m[2], m[3], m[4], m[10], m[5]
            );
        }
        let r = batch::run_real_catalog_lv_likelihood(1500);
        if ctx.check_len("real_catalog_lv_likelihood", &r, 4)
            && ctx.check_all_finite("real_catalog_lv_likelihood", &r[..4])
        {
            println!(
                "  Perfil χ² catálogos (1500 orient.): 95%CL < {:.3e}·ℓ_P, 5σ < {:.3e}·ℓ_P; KM3NeT conservador(110 PeV) < {:.3e}·ℓ_P ({:.2} s)",
                r[0], r[1], r[3], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p16 || task == "kaplan-sen" {
        let t0 = Instant::now();
        println!("=== 12. [Fase 16] Fermiones quirales en frontera finita (Kaplan–Sen 2024 / Golterman–Shamir 2025) ===");
        let r = batch::run_kaplan_sen_and_4comp_qca(14, 0.45);
        if ctx.check_len("chiral_4comp_kaplan_sen_test", &r, 10)
            && ctx.check_all_finite("chiral_4comp_kaplan_sen_test", &r[..10])
        {
            println!(
                "  Losa L=14: ω_borde={:.5} (sin k_x={:.5}), ⟨γ⁵⟩_L={:.4}, ⟨γ⁵⟩_R={:.4} (suma={:.2e}), hueco doblador={:.3}, QCA4(r=1)={:.2} ({:.2} s)",
                r[0], r[1], r[2], r[3], r[4], r[7], r[9], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p17 || task == "study1" {
        let t0 = Instant::now();
        println!("=== 13. [Fase 17 — Estudio 1] Restauración de Lorentz vs hueco de masa en dos especies acopladas (Lanczos exacto + S(q,ω) + DMRG) ===");
        let out = batch::run_study1_two_species_lorentz_phases(24);
        let names = ["Control (g=0)", "1A Dens-Dens (g_z=0.6)", "1B Heisenberg (g=1.4)", "1C Mezcla (g_xy=0.75)"];
        let need_s1 = 2 + 8 * names.len();
        if ctx.check_len("study1_two_species_lorentz_phases", &out, need_s1)
            && ctx.check_all_finite("study1_two_species_lorentz_phases", &out[..need_s1])
        {
            println!("  Media armónica analítica 1C: v_harm = {:.4}", out[1]);
            for (i, name) in names.iter().enumerate() {
                let r = &out[(2 + 8 * i)..(2 + 8 * (i + 1))];
                println!(
                    "  {:<23}: Δ_∞={:.4}, S(8)={:.3}→S(16)={:.3} (ΔS={:+.3}), vA_IR={:.3}, vB_IR={:.3}, mismatch={:.3}, max|ΔN_B|={:.4}",
                    name, r[0], r[1], r[2], r[7], r[3], r[4], r[5], r[6]
                );
            }
        }
        println!("  Tiempo Estudio 1: {:.2} s", t0.elapsed().as_secs_f64());
    }

    if run_p17 || task == "study2" {
        let t0 = Instant::now();
        println!("=== 14. [Fase 17 — Estudio 2] Clasificación triple de 8 familias QCA 3+1D + QCA isotrópico n = 4 ===");
        let out = batch::run_study2_3d_qca_triple_classification(22);
        let names = [
            "0: SC-Weyl-Fijo (2c)",
            "1: SC-Weyl-Pal (2c)",
            "2: BCC-Weyl-Fijo (2c)",
            "3: BCC-Weyl-Pal (2c)",
            "4: FCC-Weyl-Pal (2c)",
            "5: SC-Foton-MB (6c)",
            "6: SC-Wilson-Dirac (4c)",
            "7: Iso-SC+FCC-WD n=4 (4c)",
        ];
        let need_s2 = 1 + 6 * names.len();
        if ctx.check_len("study2_3d_qca_triple_classification", &out, need_s2)
            && ctx.check_all_finite("study2_3d_qca_triple_classification", &out[..need_s2])
        {
            for (i, name) in names.iter().enumerate() {
                let r = &out[(1 + 6 * i)..(1 + 6 * (i + 1))];
                println!(
                    "  {:<26}: asym={:.2e}, gap={:.4}, A2_spr={:.2e}, A2_mean={:+.2e}, A4_max={:.4}, pass3={:.0}",
                    name, r[0], r[1], r[2], r[3], r[4], r[5]
                );
            }
        }
        println!("  Tiempo Estudio 2: {:.2} s", t0.elapsed().as_secs_f64());
    }

    if run_p17 || task == "study3" {
        let t0 = Instant::now();
        println!("=== 15. [Fase 17 — Estudio 3] Conjuntos causales dinámicos + materia cuántica (Johnston + Sorkin–Johnston) ===");
        let out = batch::run_study3_causal_set_matter_backreaction(20, 600, 6);
        if ctx.check_len("study3_causal_set_matter_backreaction", &out, 14) {
            println!(
                "  Propagador Johnston vs ½J₀(mτ): err_rms={:.4}; σ_G(cono)={:.4}, σ_G(bulk)={:.4}",
                out[0], out[1], out[2]
            );
            if let Some(nb_gr) = ctx.check_count_and_len("study3(gr_bins)", &out, 14, out[11], 4) {
                let base = 14 + 4 * nb_gr;
                if let (Some(n_betas), Some(n_nfs)) = (
                    ctx.check_count_and_len("study3(n_betas)", &out, base, out[12], 0),
                    ctx.check_count_and_len("study3(n_nfs)", &out, base, out[13], 0),
                ) {
                    let need = n_nfs
                        .checked_mul(n_betas)
                        .and_then(|rt| rt.checked_mul(7))
                        .and_then(|k| k.checked_add(base));
                    match need {
                        Some(n) if out.len() >= n => {
                            if ctx.check_all_finite("study3_causal_set_matter_backreaction", &out[..n]) {
                                for nf_i in 0..n_nfs {
                                    let mut line = String::new();
                                    for b_i in 0..n_betas {
                                        let row = &out[(base + 7 * (nf_i * n_betas + b_i))..(base + 7 * (nf_i * n_betas + b_i + 1))];
                                        let _ = write!(
                                            line,
                                            "  β={:+.2}: S/N={:+.2}±{:.2} dMM={:.2}±{:.2} |",
                                            row[1], row[2], row[3], row[4], row[5]
                                        );
                                    }
                                    if n_betas > 0 {
                                        println!("  N_f={:.0}:{line}", out[base + 7 * (nf_i * n_betas)]);
                                    }
                                }
                            }
                        }
                        _ => {
                            eprintln!(
                                "ERROR: salida truncada en study3_causal_set_matter_backreaction (len={}, base={base}, n_nfs={n_nfs}, n_betas={n_betas})",
                                out.len()
                            );
                            ctx.had_err = true;
                        }
                    }
                }
            }
        }
        println!("  Tiempo Estudio 3: {:.2} s", t0.elapsed().as_secs_f64());
    }
}
