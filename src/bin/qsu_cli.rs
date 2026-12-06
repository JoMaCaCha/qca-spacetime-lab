//! Ejecutable nativo por lotes (Fase 15) con soporte multihilo acotado (`std::thread::scope`)
//! para los estudios pesados de muchos cuerpos (MPS), espacio-tiempo covariante y problemas
//! abiertos de frontera (§8), sin las limitaciones de memoria y tiempo de un navegador.
//!
//! Uso:
//!   cargo run --release --bin qsu_cli -- [--help | [tarea] [--resume]]

use qca_spacetime_lab::research_io::{escape_json_str, format_json_exp, format_json_f64, write_research_file};
use qca_spacetime_lab::via_a_qca4::{
    run_via_a_chiral_kaplan_sen_n4, run_via_a_coupled_yee4_3d, run_via_a_realspace_n4_qca,
};
use qca_spacetime_lab::via_b_causal_pt::{
    run_parallel_tempering_2d, run_via_b_fss_suite_ex, run_via_b_large_nf_point, run_via_b_matter_mass_nf_sweep,
    run_via_b_wang_landau_2d, VIA_B_BETAS,
};
use qca_spacetime_lab::via_c_schwinger2f::{
    run_via_c_chi_convergence, run_via_c_continuum_and_scaling, run_via_c_schwinger2f_lorentz,
    run_via_c_tdvp_and_bkt_diagram,
};
use qca_spacetime_lab::{par_map_indexed, QuantumSpacetimeUniverse};
use std::time::Instant;

const VALID_TASKS: &[&str] = &[
    "all",
    "phase15",
    "phase16",
    "phase17",
    "phase18",
    "phase19",
    "phase20",
    "pub-checks",
    "via-a",
    "via-b",
    "via-c",
    "via-a-chiral",
    "via-b-fss",
    "via-c-scaling",
    "via-a-yee4",
    "via-b-wl",
    "via-b-multiseed",
    "via-c-tdvp",
    "via-c-chi-conv",
    "schwinger",
    "collins",
    "causal-set",
    "scan-3d",
    "floquet-map",
    "fermion-lv",
    "dmrg",
    "causal-mc",
    "su2-4d",
    "spin2",
    "noncubic",
    "kaplan-sen",
    "study1",
    "study2",
    "study3",
    "reverse-physics",
];

fn print_usage() {
    println!("Uso: qsu_cli [tarea] [--resume]");
    println!("Opciones:");
    println!("  --help, -h   Muestra esta ayuda.");
    println!("  --resume     Reanuda checkpoints previos en tareas FSS (all, phase19, via-b-fss).");
    println!("               Por defecto las corridas son frescas y deterministas (resume=false).");
    println!("Nota: la tarea 'all' ejecuta phase15..phase20; 'pub-checks' y 'reverse-physics' se invocan explícitamente.");
    println!("Tareas disponibles:");
    println!("  {}", VALID_TASKS.join(" | "));
}

fn save_research_or_fail(rel_path: &str, content: &str, had_io_err: &mut bool) {
    if let Err(e) = write_research_file(rel_path, content) {
        eprintln!("ERROR escribiendo datos_investigacion/{}: {}", rel_path, e);
        *had_io_err = true;
    }
}

fn check_output_len(label: &str, out: &[f64], min_len: usize, had_err: &mut bool) -> bool {
    if out.len() < min_len {
        eprintln!(
            "ERROR: salida incompleta de {label} (len={}, requerido>={min_len})",
            out.len()
        );
        *had_err = true;
        false
    } else {
        true
    }
}

fn check_count_and_len(
    label: &str,
    out: &[f64],
    header_len: usize,
    count_val: f64,
    stride: usize,
    had_err: &mut bool,
) -> Option<usize> {
    if !count_val.is_finite() || count_val < 0.0 || count_val > 1_000_000.0 {
        eprintln!("ERROR: contador inválido en {label} ({count_val})");
        *had_err = true;
        return None;
    }
    let count = count_val as usize;
    let need = count.checked_mul(stride).and_then(|k| k.checked_add(header_len));
    if need.is_none_or(|n| out.len() < n) {
        eprintln!(
            "ERROR: salida truncada en {label} (len={}, count={count}, stride={stride}, header={header_len})",
            out.len()
        );
        *had_err = true;
        None
    } else {
        Some(count)
    }
}

fn get_univ(slot: &mut Option<QuantumSpacetimeUniverse>) -> &mut QuantumSpacetimeUniverse {
    slot.get_or_insert_with(|| QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0))
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut task_arg: Option<String> = None;
    let mut resume = false;
    let mut show_help = false;

    for arg in &raw_args {
        match arg.as_str() {
            "--help" | "-h" | "help" => {
                show_help = true;
            }
            "--resume" => {
                if resume {
                    eprintln!("Error: opción '--resume' repetida.");
                    eprintln!("Uso: qsu_cli [tarea] [--resume]");
                    std::process::exit(2);
                }
                resume = true;
            }
            s if s.starts_with('-') => {
                eprintln!("Error: opción desconocida {:?}.", s);
                eprintln!("Uso: qsu_cli [tarea] [--resume]");
                eprintln!("Usa --help para listar las tareas válidas.");
                std::process::exit(2);
            }
            s => {
                if task_arg.is_some() {
                    eprintln!("Error: argumento extra inesperado {:?} (solo se acepta una tarea).", s);
                    eprintln!("Uso: qsu_cli [tarea] [--resume]");
                    std::process::exit(2);
                }
                task_arg = Some(s.to_string());
            }
        }
    }

    if show_help {
        if raw_args.len() > 1 {
            eprintln!("Error: argumentos extra inesperados junto a --help.");
            eprintln!("Uso: qsu_cli [--help | [tarea] [--resume]]");
            std::process::exit(2);
        }
        print_usage();
        return;
    }

    let task = task_arg.unwrap_or_else(|| "all".to_string());
    if !VALID_TASKS.contains(&task.as_str()) {
        eprintln!("Error: tarea desconocida {:?}.", task);
        eprintln!("Usa --help para listar las tareas válidas ({}).", VALID_TASKS.join(", "));
        std::process::exit(2);
    }
    if resume && !matches!(task.as_str(), "all" | "phase19" | "via-b-fss") {
        eprintln!(
            "Error: la bandera '--resume' solo aplica a tareas con checkpoints (all, phase19, via-b-fss), no a {:?}.",
            task
        );
        std::process::exit(2);
    }

    let mut had_io_err = false;
    let mut univ_slot: Option<QuantumSpacetimeUniverse> = None;
    let run_all = task == "all";
    let run_p15 = run_all || task == "phase15";
    let run_p16 = run_all || task == "phase16";
    let run_p17 = run_all || task == "phase17";
    let run_p18 = run_all || task == "phase18";
    let run_p19 = run_all || task == "phase19";
    let run_p20 = run_all || task == "phase20";

    if run_p15 || task == "schwinger" {
        let t0 = Instant::now();
        println!("=== 1. QFT 1+1D muchos cuerpos (MPS + MPO flujo eléctrico exacto): Modelo de Schwinger ===");
        let u = get_univ(&mut univ_slot);
        let conf = u.mps_schwinger_confinement(12, 0.5, 0.6, 0.5, 16);
        if check_output_len("mps_schwinger_confinement", &conf, 7, &mut had_io_err) {
            println!(
                "  Confinamiento (L=12, m=0,6, J=0,5): E0={:.4}, V(2)={:.4}, V(4)={:.4}, V(6)={:.4}, S_vN(0)={:.4}, S_vN(4)={:.4}, E_centro(4)={:.4}",
                conf[0], conf[1], conf[2], conf[3], conf[4], conf[5], conf[6]
            );
        }
        let sb = u.mps_schwinger_string_breaking(12, 0.8, 0.15, 0.9, 6, 16, 0.08, 45);
        if check_output_len("mps_schwinger_string_breaking", &sb, 4, &mut had_io_err) {
            println!(
                "  Rotura cuántica de cuerda (L=12, d=6, m=0,15, J=0,9): E_c {:.3} → mín {:.3} → fin {:.3}; S_vN máx={:.4} ({:.2} s)",
                sb[0], sb[1], sb[2], sb[3], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "collins" {
        let t0 = Instant::now();
        println!("=== 2. Violación de Lorentz radiativa a un lazo (Collins et al., 2004) + MPS interactuante ===");
        let u = get_univ(&mut univ_slot);
        let lv = u.collins_one_loop_lv(0.25, 1.2, 0.5, 1.0);
        if check_output_len("collins_one_loop_lv", &lv, 5, &mut had_io_err) {
            println!(
                "  Un lazo Yukawa 1+1D: δc²_cont(Λ=120)={:.3e}, δc²_red(r=1)={:.4e}, δc²_red(r=0)={:.4e}, Δc_especies={:.4e}",
                lv[0], lv[2], lv[3], lv[4]
            );
        }
        let v0 = u.mps_interacting_velocity(16, 0.5, 0.0, 16, 0.08, 30);
        let v1 = u.mps_interacting_velocity(16, 0.5, 0.22, 16, 0.08, 30);
        if check_output_len("mps_interacting_velocity(Δ=0)", &v0, 2, &mut had_io_err)
            && check_output_len("mps_interacting_velocity(Δ=0.22)", &v1, 2, &mut had_io_err)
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
        let u = get_univ(&mut univ_slot);
        let cs = u.causal_set_lorentz_test(200, 0.8, 24, 7);
        if check_output_len("causal_set_lorentz_test", &cs, 6, &mut had_io_err) {
            println!(
                "  Conjunto causal (N=200, boost η=0,8): d_MM={:.4} (exacto 2), Δenlaces={:.0}, grado_medio={:.2}, □_BD reposo={:.3} / boost={:.3} (exacto 2,0), distorsión cúbica={:.2}×",
                cs[0], cs[1], cs[2], cs[3], cs[4], cs[5]
            );
        }
        let dg = u.dynamic_graph_walk_test(96, 0.25, 0.85, 0.35, 1.0, 55);
        if check_output_len("dynamic_graph_walk_test", &dg, 6, &mut had_io_err) {
            println!(
                "  Grafo dinámico: x_plano={:.2}, x_curvo={:.2}, retraso_Shapiro={:.2} celdas, c_centro={:.3} vs c_plano={:.3}, err_norma={:.2e} ({:.2} s)",
                dg[0], dg[1], dg[2], dg[4], dg[3], dg[5], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "scan-3d" {
        let t0 = Instant::now();
        println!("=== 4. Búsqueda multihilo de caminatas 3D de tipo luz sin dobladores (§8.6) ===");
        let sr = get_univ(&mut univ_slot).search_3d_lightlike_doublers(24);
        if check_output_len("search_3d_lightlike_doublers", &sr, 7, &mut had_io_err) {
            println!(
                "  Weyl θ=0 hueco={:.4}; Gupta–Short simétrico (0,4) hueco={:.4}; mejor barrido 3D hueco={:.4} en θ=({:.2},{:.2},{:.2}), c={:.3} ({:.2} s)",
                sr[5], sr[6], sr[0], sr[1], sr[2], sr[3], sr[4], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "floquet-map" {
        let t0 = Instant::now();
        println!("=== 5. Aprendizaje del mapa discreto multicomponente de Floquet (§8.10) ===");
        let fm = get_univ(&mut univ_slot).discover_discrete_floquet_map(0.5, -0.05, 0.5, 1);
        if check_output_len("discover_discrete_floquet_map", &fm, 7, &mut had_io_err) {
            println!(
                "  Mapa aprendido: tasa={:.4e} (exacta {:.4e}, razón {:.4}) en q={:.3} (exacto {:.3}); err_moneda={:.2e}; EDP continua={:.1} ({:.2} s)",
                fm[0], fm[1], fm[0] / fm[1].max(1e-30), fm[2], fm[3], fm[4], fm[6], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p15 || task == "fermion-lv" {
        println!("=== 6. Fermiones CPT-impares y umbral de Cohen–Glashow (§8.11) ===");
        let flv = get_univ(&mut univ_slot).fermion_cpt_lorentz_bounds();
        if check_output_len("fermion_cpt_lorentz_bounds", &flv, 5, &mut had_io_err) {
            println!(
                "  A1_rms={:.4}; E_th(Δx=ℓ_P)={:.3e} GeV; Δx/ℓ_P < {:.3e} (IceCube 6 PeV), < {:.3e} (KM3NeT 220 PeV); asimetría palindrómica={:.2e}",
                flv[0], flv[1], flv[2], flv[3], flv[4]
            );
        }
    }

    if run_p16 || task == "dmrg" {
        let t0 = Instant::now();
        println!("=== 7. [Fase 16] DMRG variacional (Bethe + CFT c=1) y flujo RG de Lorentz (Chadha–Nielsen) ===");
        let u = get_univ(&mut univ_slot);
        let r = u.dmrg_xxz_cft_scaling(32, 4);
        if check_output_len("dmrg_xxz_cft_scaling", &r, 4, &mut had_io_err) {
            println!(
                "  DMRG XXZ Δ=1/2 (L=16..48): e_∞={:.6} (Bethe {:.6}, err={:.2e}), c_CFT={:.4} (exacto 1,0)",
                r[0], r[1], r[2], r[3]
            );
        }
        let rg = u.two_species_lorentz_rg_study(10, 1.0, 0.5, 0.8, 24);
        if check_output_len("two_species_lorentz_rg_study", &rg, 9, &mut had_io_err) {
            println!(
                "  Dos especies DMRG + RG: ΔE_lig={:.4}, ⟨S^z_A S^z_B⟩={:.4}→{:.4}; QED M_P→m_e ratio={:.4} (falla); fuerte γ_*=0,90 δc_IR={:.2e} (γ_min={:.3}) ({:.2} s)",
                rg[0], rg[1], rg[2], rg[5], rg[7], rg[8], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p16 || task == "causal-mc" {
        let t0 = Instant::now();
        println!("=== 8. [Fase 16] Monte Carlo dinámico de conjuntos causales 2D (acción Benincasa–Dowker, Surya 2012) ===");
        let u = get_univ(&mut univ_slot);
        let r = u.causal_set_bd_mc(32, 1800, 16);
        if check_output_len("causal_set_bd_mc", &r, 8, &mut had_io_err) {
            println!(
                "  β=0 (variedad 2D): S/N={:.3}, d_MM={:.3}, R={:.3} | β=2,0 (fase ordenada): S/N={:.3}, R={:.3} | β=-0,25 (bipartito): S/N={:.2}, N1/N={:.2} ({:.2} s)",
                r[0], r[1], r[2], r[3], r[5], r[6], r[7], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p16 || task == "su2-4d" {
        let t0 = Instant::now();
        println!("=== 9. [Fase 16] Yang–Mills cuántico SU(2) 3+1D euclídeo (Creutz 1980, baño térmico) ===");
        let u = get_univ(&mut univ_slot);
        let r = u.lattice_su2_4d_mc(6, 30, 50, 16);
        if check_output_len("lattice_su2_4d_mc", &r, 6, &mut had_io_err) {
            println!(
                "  Malla 6⁴: β=1,0 ⟨P⟩={:.4} (fuerte {:.4}); β=3,0 ⟨P⟩={:.4} (débil {:.4}); confinamiento χ(2,2) β=1,5: {:.3}, β=2,0: {:.3} ({:.2} s)",
                r[0], r[1], r[2], r[3], r[4], r[5], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p16 || task == "spin2" {
        println!("=== 10. [Fase 16] Espín 2 frente a modelos escalares y teorema de Weinberg–Witten ===");
        let r = get_univ(&mut univ_slot).spin2_emergent_gravity_check();
        if check_output_len("spin2_emergent_gravity_check", &r, 7, &mut had_io_err) {
            println!(
                "  Polarizaciones TT err={:.1e}, rot45° espín-2 err={:.1e}, deflexión luz (Einstein/Nordström/Refract)=({:.1}, {:.1}, {:.1}), proy_WW(|h|=2)={:.1e}",
                r[0], r[1], r[2], r[3], r[4], r[6]
            );
        }
    }

    if run_p16 || task == "noncubic" {
        let t0 = Instant::now();
        println!("=== 11. [Fase 16] Redes 3D no cúbicas (SC/BCC/FCC/isotrópica) y verosimilitud sobre catálogos reales ===");
        let u = get_univ(&mut univ_slot);
        let m = u.noncubic_lattice_lv_map();
        if check_output_len("noncubic_lattice_lv_map", &m, 11, &mut had_io_err) {
            println!(
                "  Anisotropía A₂: SC={:.4}, BCC={:.4}, FCC={:.4}, SC+FCC isotrópica={:.2e} (O(k⁴)={:.4}); asim CPT BCC fija={:.3e}",
                m[1], m[2], m[3], m[4], m[10], m[5]
            );
        }
        let r = u.real_catalog_lv_likelihood(1500);
        if check_output_len("real_catalog_lv_likelihood", &r, 4, &mut had_io_err) {
            println!(
                "  Perfil χ² catálogos (1500 orient.): 95%CL < {:.3e}·ℓ_P, 5σ < {:.3e}·ℓ_P; KM3NeT conservador(110 PeV) < {:.3e}·ℓ_P ({:.2} s)",
                r[0], r[1], r[3], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p16 || task == "kaplan-sen" {
        let t0 = Instant::now();
        println!("=== 12. [Fase 16] Fermiones quirales en frontera finita (Kaplan–Sen 2024 / Golterman–Shamir 2025) ===");
        let u = get_univ(&mut univ_slot);
        let r = u.chiral_4comp_kaplan_sen_test(14, 0.45);
        if check_output_len("chiral_4comp_kaplan_sen_test", &r, 10, &mut had_io_err) {
            println!(
                "  Losa L=14: ω_borde={:.5} (sin k_x={:.5}), ⟨γ⁵⟩_L={:.4}, ⟨γ⁵⟩_R={:.4} (suma={:.2e}), hueco doblador={:.3}, QCA4(r=1)={:.2} ({:.2} s)",
                r[0], r[1], r[2], r[3], r[4], r[7], r[9], t0.elapsed().as_secs_f64()
            );
        }
    }

    if run_p17 || task == "study1" {
        let t0 = Instant::now();
        println!("=== 13. [Fase 17 — Estudio 1] Restauración de Lorentz vs hueco de masa en dos especies acopladas (Lanczos exacto + S(q,ω) + DMRG) ===");
        let u = get_univ(&mut univ_slot);
        let out = u.study1_two_species_lorentz_phases(24, 16);
        let names = ["Control (g=0)", "1A Dens-Dens (g_z=0.6)", "1B Heisenberg (g=1.4)", "1C Mezcla (g_xy=0.75)"];
        if check_output_len("study1_two_species_lorentz_phases", &out, 2 + 8 * names.len(), &mut had_io_err) {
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
        let u = get_univ(&mut univ_slot);
        let out = u.study2_3d_qca_triple_classification(22);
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
        if check_output_len("study2_3d_qca_triple_classification", &out, 1 + 6 * names.len(), &mut had_io_err) {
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
        let u = get_univ(&mut univ_slot);
        let out = u.study3_causal_set_matter_backreaction(20, 600, 6);
        if check_output_len("study3_causal_set_matter_backreaction", &out, 14, &mut had_io_err) {
            println!(
                "  Propagador Johnston vs ½J₀(mτ): err_rms={:.4}; σ_G(cono)={:.4}, σ_G(bulk)={:.4}",
                out[0], out[1], out[2]
            );
            if let Some(nb_gr) = check_count_and_len("study3(gr_bins)", &out, 14, out[11], 4, &mut had_io_err) {
                let base = 14 + 4 * nb_gr;
                if let (Some(n_betas), Some(n_nfs)) = (
                    check_count_and_len("study3(n_betas)", &out, base, out[12], 0, &mut had_io_err),
                    check_count_and_len("study3(n_nfs)", &out, base, out[13], 0, &mut had_io_err),
                ) {
                    let rows_total = n_nfs.checked_mul(n_betas);
                    let need = rows_total.and_then(|rt| rt.checked_mul(7)).and_then(|k| k.checked_add(base));
                    if need.is_none_or(|n| out.len() < n) {
                        eprintln!(
                            "ERROR: salida truncada en study3_causal_set_matter_backreaction (len={}, base={base}, n_nfs={n_nfs}, n_betas={n_betas})",
                            out.len()
                        );
                        had_io_err = true;
                    } else {
                        for nf_i in 0..n_nfs {
                            let mut line = String::new();
                            for b_i in 0..n_betas {
                                let row = &out[(base + 7 * (nf_i * n_betas + b_i))..(base + 7 * (nf_i * n_betas + b_i + 1))];
                                line.push_str(&format!(
                                    "  β={:+.2}: S/N={:+.2}±{:.2} dMM={:.2}±{:.2} |",
                                    row[1], row[2], row[3], row[4], row[5]
                                ));
                            }
                            if n_betas > 0 {
                                println!("  N_f={:.0}:{line}", out[base + 7 * (nf_i * n_betas)]);
                            }
                        }
                    }
                }
            }
        }
        println!("  Tiempo Estudio 3: {:.2} s", t0.elapsed().as_secs_f64());
    }

    if run_p18 || task == "via-a" {
        let t0 = Instant::now();
        println!("=== 16. [Fase 18 — Vía A] QCA 3+1D isotrópico n = 4 en espacio real (U(1) exacto, S₂ vs S₄) + auditoría fotones ===");
        let out = run_via_a_realspace_n4_qca(0.25);
        if check_output_len("run_via_a_realspace_n4_qca", &out, 39, &mut had_io_err) {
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
            csv.push_str(&format!(
                "Fermion-IsoSCFCC-S4,{:.6e},{:.6e},{:.6e},{:.6},1\n",
                out[9], out[7], out[8], out[10]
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
            let json = format!(
                "{{\n  \"via\": {},\n  \"dt\": {},\n  \"r_wilson\": {},\n  \"grid_realspace\": {},\n  \"norm_drift\": {},\n  \"gauss_residual\": {},\n  \"gauge_density_err\": {},\n  \"gauge_e_err\": {},\n  \"s2_a2_spread\": {},\n  \"s2_a2_mean\": {},\n  \"s4_a2_spread\": {},\n  \"s4_a2_mean\": {},\n  \"s4_corner_gap\": {}\n}}\n",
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
            );
            save_research_or_fail("via_a_qca_n4.csv", &csv, &mut had_io_err);
            save_research_or_fail("via_a_resumen.json", &json, &mut had_io_err);
            println!("  Exportado datos_investigacion/via_a_qca_n4.csv + via_a_resumen.json ({:.2} s)", t0.elapsed().as_secs_f64());
        }
    }

    if run_p18 || task == "via-b" {
        let t0 = Instant::now();
        println!("=== 17. [Fase 18 — Vía B] Parallel Tempering 2D Causal Sets + Sorkin–Johnston + Ising (N = 20, 28, 36, 48) ===");
        let sizes = [20usize, 28, 36, 48];
        let modes = [0i32, 1, 2, -1]; // 0=puro, 1=SJ1, 2=SJ2, -1=Ising
        let mut tasks = Vec::new();
        for &n in &sizes {
            let sw = if n <= 28 { 900 } else if n <= 36 { 650 } else { 420 };
            for &m in &modes {
                tasks.push((n, m, sw));
            }
        }
        let runs = par_map_indexed(&tasks, |idx, &(n, m, sw)| {
            run_parallel_tempering_2d(n, &VIA_B_BETAS, sw, m, 0x18B0_9001 ^ (idx as u64 * 104729))
        });
        let mut csv = String::from("N,matter_mode,swap_acc,beta,s_mean,s_err,dmm_mean,dmm_err,chi_s,cv,binder,tau_int,mat_mean\n");
        let mut summary = String::from("N,matter_mode,swap_acc,beta_c_est,chi_peak,dmm_b0,dmm_b0_err,s_bhi,s_bhi_err,s_bneg,s_bneg_err\n");
        for run in &runs {
            if run.replicas.len() < 12 {
                continue;
            }
            let mode_lbl = match run.matter_mode {
                0 => "Puro(Nf=0)",
                1 => "SJ(Nf=1)",
                2 => "SJ(Nf=2)",
                _ => "Ising(J=0.45)",
            };
            let r0 = &run.replicas[2];   // β = 0.00
            let rhi = &run.replicas[11]; // β = +1.35
            let rneg = &run.replicas[0]; // β = -0.25
            println!(
                "  N={:2} {:<13}: swap={:.2}, β_c={:.2} (χ_pk={:5.1}) | β=0: dMM={:.3}±{:.3} (τ={:.1}) | β=+1.35: S/N={:+.2}±{:.2} | β=-0.25: S/N={:+.2}±{:.2}",
                run.n_elem, mode_lbl, run.swap_acceptance, run.beta_c_est, run.chi_peak,
                r0.dmm_mean, r0.dmm_err, r0.tau_int, rhi.s_mean, rhi.s_err, rneg.s_mean, rneg.s_err
            );
            summary.push_str(&format!(
                "{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n",
                run.n_elem, mode_lbl, run.swap_acceptance, run.beta_c_est, run.chi_peak,
                r0.dmm_mean, r0.dmm_err, rhi.s_mean, rhi.s_err, rneg.s_mean, rneg.s_err
            ));
            for rep in &run.replicas {
                csv.push_str(&format!(
                    "{},{},{:.4},{:.4},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6}\n",
                    run.n_elem, mode_lbl, run.swap_acceptance, rep.beta, rep.s_mean, rep.s_err,
                    rep.dmm_mean, rep.dmm_err, rep.chi_s, rep.cv, rep.binder, rep.tau_int, rep.mat_mean
                ));
            }
        }
        save_research_or_fail("via_b_causal_pt_full.csv", &csv, &mut had_io_err);
        save_research_or_fail("via_b_causal_pt_scaling.csv", &summary, &mut had_io_err);
        println!("  Exportado datos_investigacion/via_b_causal_pt_full.csv + via_b_causal_pt_scaling.csv ({:.2} s)", t0.elapsed().as_secs_f64());
    }

    if run_p18 || task == "via-c" {
        let t0 = Instant::now();
        println!("=== 18. [Fase 18 — Vía C] Schwinger 2 sabores (N_r = 10 ⇒ 63 504 estados exactos + DMRG por bloques U(1) χ = 48) ===");
        let out = run_via_c_schwinger2f_lorentz(10, 48);
        if check_output_len("run_via_c_schwinger2f_lorentz", &out, 14, &mut had_io_err) {
            if let Some(nj) = check_count_and_len("run_via_c_schwinger2f_lorentz(rows)", &out, 14, out[13], 6, &mut had_io_err) {
                println!(
                    "  Media geométrica analítica √(v_A v_B) = {:.4} | U(1)-DMRG XXZ L=24: e={:.5}, S={:.3} | MPO6 exact err={:.2e}",
                    out[0], out[2], out[3], out[6]
                );
                println!(
                    "  Caída carga central U(1)-DMRG (N_r=8→16, cortes pares): J=0: S={:.3}→{:.3} (c_eff={:.3}) | J=1.0: S={:.3}→{:.3} (c_eff={:.3})",
                    out[7], out[8], out[9], out[10], out[11], out[12]
                );
                let mut csv = String::from("J,vA_IR,vB_IR,mismatch,omega_sym,E0\n");
                for i in 0..nj {
                    let r = &out[(14 + 6 * i)..(14 + 6 * (i + 1))];
                    println!(
                        "  J={:.2}: vA_IR={:.4}, vB_IR={:.4}, mismatch={:.4}, ω_sym={:.4}, E0={:.5}",
                        r[0], r[1], r[2], r[3], r[4], r[5]
                    );
                    csv.push_str(&format!("{:.4},{:.6},{:.6},{:.6},{:.6},{:.6}\n", r[0], r[1], r[2], r[3], r[4], r[5]));
                }
                let json = format!(
                    "{{\n  \"via\": {},\n  \"n_rungs_exact\": {},\n  \"v_a\": 1.0,\n  \"v_b\": 0.45,\n  \"v_geom_pred\": {},\n  \"u1_dmrg_xxz_e\": {},\n  \"mpo6_exact_err\": {},\n  \"c_eff_j0\": {},\n  \"c_eff_j10\": {}\n}}\n",
                    escape_json_str("C"),
                    format_json_f64(out[1], 0),
                    format_json_f64(out[0], 6),
                    format_json_f64(out[2], 6),
                    format_json_exp(out[6], 6),
                    format_json_f64(out[9], 4),
                    format_json_f64(out[12], 4),
                );
                save_research_or_fail("via_c_schwinger2f.csv", &csv, &mut had_io_err);
                save_research_or_fail("via_c_resumen.json", &json, &mut had_io_err);
                println!("  Exportado datos_investigacion/via_c_schwinger2f.csv + via_c_resumen.json ({:.2} s)", t0.elapsed().as_secs_f64());
            }
        }
    }

    if run_p19 || task == "via-a-chiral" {
        let t0 = Instant::now();
        println!("=== 19. [Fase 19 — Vía A quiral 4+1D] Kaplan–Sen en losa abierta (SC vs Iso-SC+FCC vs Symanzik-4 n = 4) ===");
        let out = run_via_a_chiral_kaplan_sen_n4(14, 0.55);
        let names = ["SC-Kaplan-Sen", "Iso-SC+FCC-Kaplan-Sen", "Symanzik4-Kaplan-Sen"];
        if check_output_len("run_via_a_chiral_kaplan_sen_n4", &out, 7 * names.len(), &mut had_io_err) {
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
            save_research_or_fail("via_a_chiral_kaplan_sen_n4.csv", &csv, &mut had_io_err);
            println!("  Exportado datos_investigacion/via_a_chiral_kaplan_sen_n4.csv ({:.2} s)", t0.elapsed().as_secs_f64());
        }
    }

    if run_p19 || task == "via-b-fss" {
        let t0 = Instant::now();
        println!(
            "=== 20. [Fase 19 — Vía B FSS] Parallel Tempering adaptativo 20 réplicas + checkpoints (N = 20, 28, 36, 48, 64, resume={}) ===",
            resume
        );
        let sizes = [20usize, 28, 36, 48, 64];
        let sweeps = [1600usize, 1400, 1200, 950, 650];
        let (runs, fits) = run_via_b_fss_suite_ex(&sizes, &sweeps, true, resume);
        let mode_name = |m: i32| match m {
            0 => "Puro(Nf=0)",
            1 => "SJ(Nf=1)",
            2 => "SJ(Nf=2)",
            _ => "Ising(J=0.45)",
        };
        let mut csv_full = String::from("N,matter_mode,swap_acc,min_pair_swap,beta,s_mean,s_err,dmm_mean,dmm_err,chi_s,cv,binder,tau_int,mat_mean\n");
        let mut csv_sum = String::from("N,matter_mode,swap_acc,min_pair_swap,beta_c_main,chi_peak_main,binder_min_main,dmm_b0,dmm_b0_err,tau_b0,s_bhi,s_bneg\n");
        for run in &runs {
            if run.replicas.is_empty() {
                continue;
            }
            let lbl = mode_name(run.matter_mode);
            let r0 = &run.replicas[run.beta_zero_idx.min(run.replicas.len() - 1)];
            let rhi = &run.replicas[run.replicas.len() - 1];
            let rneg = &run.replicas[0];
            println!(
                "  N={:2} {:<13}: swap={:.2} (min={:.2}), β_c={:.3} (χ={:6.1}, B4_min={:+.2}) | β=0: dMM={:.3}±{:.3} (τ={:.1})",
                run.n_elem, lbl, run.swap_acceptance, run.min_pair_swap, run.beta_c_main, run.chi_peak_main,
                run.binder_min_main, r0.dmm_mean, r0.dmm_err, r0.tau_int
            );
            csv_sum.push_str(&format!(
                "{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3},{:.4},{:.4}\n",
                run.n_elem, lbl, run.swap_acceptance, run.min_pair_swap, run.beta_c_main, run.chi_peak_main,
                run.binder_min_main, r0.dmm_mean, r0.dmm_err, r0.tau_int, rhi.s_mean, rneg.s_mean
            ));
            for rep in &run.replicas {
                csv_full.push_str(&format!(
                    "{},{},{:.4},{:.4},{:.5},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6}\n",
                    run.n_elem, lbl, run.swap_acceptance, run.min_pair_swap, rep.beta, rep.s_mean, rep.s_err,
                    rep.dmm_mean, rep.dmm_err, rep.chi_s, rep.cv, rep.binder, rep.tau_int, rep.mat_mean
                ));
            }
        }
        let mut json = format!(
            "{{\n  \"via\": {},\n  \"replicas\": 20,\n  \"resume\": {},\n  \"sizes\": [20, 28, 36, 48, 64],\n  \"fits\": [\n",
            escape_json_str("B-FSS"),
            resume
        );
        println!("  --- Ajustes FSS (N = 20..64) ---");
        for (idx, f) in fits.iter().enumerate() {
            let lbl = mode_name(f.matter_mode);
            println!(
                "  {:<13}: χ_pk ∝ N^{:.3} (R²={:.3}) | d_MM(∞)={:.4} (b={:+.2}/N) | β_c(∞)={:.4} | min_swap={:.2} | B4_min(64)={:+.3}",
                lbl, f.gamma_chi, f.r2_chi, f.dmm_inf, f.dmm_slope, f.beta_c_inf, f.min_swap_all_n, f.binder_min_largest
            );
            json.push_str(&format!(
                "    {{\"mode\": {}, \"gamma_chi\": {}, \"r2_chi\": {}, \"dmm_inf\": {}, \"dmm_slope\": {}, \"beta_c_inf\": {}, \"min_swap\": {}, \"binder_min_64\": {}}}{}\n",
                escape_json_str(lbl),
                format_json_f64(f.gamma_chi, 4),
                format_json_f64(f.r2_chi, 4),
                format_json_f64(f.dmm_inf, 4),
                format_json_f64(f.dmm_slope, 4),
                format_json_f64(f.beta_c_inf, 4),
                format_json_f64(f.min_swap_all_n, 4),
                format_json_f64(f.binder_min_largest, 4),
                if idx + 1 < fits.len() { "," } else { "" }
            ));
        }
        json.push_str("  ]\n}\n");
        save_research_or_fail("via_b_fss_20rep_full.csv", &csv_full, &mut had_io_err);
        save_research_or_fail("via_b_fss_20rep_summary.csv", &csv_sum, &mut had_io_err);
        save_research_or_fail("via_b_fss_fits.json", &json, &mut had_io_err);
        println!("  Exportado datos_investigacion/via_b_fss_20rep_*.csv + via_b_fss_fits.json + checkpoints/ ({:.2} s)", t0.elapsed().as_secs_f64());
    }

    if run_p19 || task == "via-c-scaling" {
        let t0 = Instant::now();
        println!("=== 21. [Fase 19 — Vía C escalado] Continuo v_IR → √(v_A v_B) + Calabrese–Cardy N_r = 8..32 (L = 64, χ = 56) + 3+1D Coulomb ===");
        let out = run_via_c_continuum_and_scaling(true, 56);
        let base_s = 14 + 15;
        if check_output_len("run_via_c_continuum_and_scaling", &out, base_s, &mut had_io_err) {
            if let Some(n_sz) = check_count_and_len("run_via_c_continuum_and_scaling(cft)", &out, base_s, out[13], 5, &mut had_io_err) {
                println!(
                    "  Continuo (M_S·L = const, κ = 8,0): √(v_A v_B)={:.4} | v_inf_lin={:.4}, v_inf_quad={:.4} (R²={:.4})",
                    out[0], out[1], out[2], out[3]
                );
                let mut csv_cont = String::from("N_r,J,vA_IR,vB_IR,mismatch\n");
                for k in 0..3 {
                    let r = &out[(14 + 5 * k)..(14 + 5 * (k + 1))];
                    println!("    N_r={:2}, J={:.4}: vA={:.4}, vB={:.4}, mis={:.5}", r[0] as usize, r[1], r[2], r[3], r[4]);
                    csv_cont.push_str(&format!("{:.0},{:.6},{:.6},{:.6},{:.6}\n", r[0], r[1], r[2], r[3], r[4]));
                }
                println!(
                    "  Calabrese–Cardy U(1)-DMRG (N_r = 8..32, χ = 56): J=0 exacto c_fit={:.3} (R²={:.4}, c_hi={:.3}) | J=2.50 simétrico (Δ_ef=1) c_fit={:.3} (R²={:.4}, c_hi={:.3})",
                    out[4], out[5], out[6], out[7], out[8], out[9]
                );
                let mut csv_cft = String::from("N_r,L_sites,S_J0_exact,S_J25_sym_c1,S_J1_asym,S_J25_asym_neel\n");
                for k in 0..n_sz {
                    let r = &out[(base_s + 5 * k)..(base_s + 5 * (k + 1))];
                    println!(
                        "    N_r={:2} (L={:2}): S_ex(J=0)={:.4} | S(J=2.5,vA=vB,Δ=1)={:.4} | S(J=1.0,vA≠vB)={:.4} | S(J=2.5,vA≠vB,Δ=1.336)={:.4}",
                        r[0] as usize, 2 * r[0] as usize, r[1], r[2], r[3], r[4]
                    );
                    csv_cft.push_str(&format!("{:.0},{:.0},{:.6},{:.6},{:.6},{:.6}\n", r[0], 2.0 * r[0], r[1], r[2], r[3], r[4]));
                }
                println!(
                    "  Contraste 3+1D Coulomb vs 1+1D Schwinger: mis_UV={:.4} → 3+1D QED RG (M_P→m_e)={:.4} (phot_fac={:.4}) vs 1+1D Schwinger={:.5}",
                    out[10], out[11], out[12], out[14 + 10 + 4]
                );
                let json = format!(
                    "{{\n  \"via\": {},\n  \"v_geom\": {},\n  \"v_inf_lin\": {},\n  \"v_inf_quad\": {},\n  \"r2_cont\": {},\n  \"c_fit_j0\": {},\n  \"r2_j0\": {},\n  \"c_hi_j0\": {},\n  \"c_fit_j25_sym\": {},\n  \"r2_j25_sym\": {},\n  \"c_hi_j25_sym\": {},\n  \"mis_uv\": {},\n  \"mis_3d_coulomb_ir\": {},\n  \"rg_factor_3d_phot\": {},\n  \"mis_1d_schwinger_ir\": {}\n}}\n",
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
                    format_json_f64(out[14 + 10 + 4], 6),
                );
                save_research_or_fail("via_c_continuum_traj.csv", &csv_cont, &mut had_io_err);
                save_research_or_fail("via_c_cft_scaling.csv", &csv_cft, &mut had_io_err);
                save_research_or_fail("via_c_scaling_resumen.json", &json, &mut had_io_err);
                println!("  Exportado datos_investigacion/via_c_continuum_traj.csv + via_c_cft_scaling.csv + via_c_scaling_resumen.json ({:.2} s)", t0.elapsed().as_secs_f64());
            }
        }
    }

    if run_p20 || task == "via-a-yee4" {
        let t0 = Instant::now();
        println!("=== 22. [Fase 20 — Vía A Yee-4 S₄] Acoplamiento real 6³ (Iso-SC+FCC S₄ + Yee-4 S₄) + propagación polarizada 16³ ===");
        let out = run_via_a_coupled_yee4_3d(0.25);
        if check_output_len("run_via_a_coupled_yee4_3d", &out, 13, &mut had_io_err) {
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
            let json = format!(
                "{{\n  \"via\": {},\n  \"norm_drift\": {},\n  \"gauss_residual\": {},\n  \"gauge_dens_err\": {},\n  \"gauge_e_err\": {},\n  \"c_ax_yee2\": {},\n  \"c_dg_yee2\": {},\n  \"c_ax_yee4\": {},\n  \"c_dg_yee4\": {},\n  \"c_obl_yee4\": {},\n  \"pol_leak_yee4_45deg\": {},\n  \"pol_rot_mlodinow_brun\": {},\n  \"biref_suppression_ratio\": {},\n  \"max_energy_drift_yee4\": {},\n  \"aniso_improvement_yee2_over_yee4\": {}\n}}\n",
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
            save_research_or_fail("via_a_coupled_yee4.json", &json, &mut had_io_err);
            println!("  Exportado datos_investigacion/via_a_coupled_yee4.json ({:.2} s)", t0.elapsed().as_secs_f64());
        }
    }

    if run_p20 || task == "via-b-wl" {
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
        let wl_runs = par_map_indexed(&wl_tasks, |i, &(n, nf, st)| {
            run_via_b_wang_landau_2d(n, nf, 0.80, st, 0x20B0_7777 ^ (i as u64 * 104729))
        });
        let mut csv_wl = String::from("N,Nf,m_scalar,beta_c_wl,chi_peak_wl,binder_min_wl,latent_heat,barrier_df,dmm_b0,visited_frac\n");
        for w in &wl_runs {
            println!(
                "  WL N={:2}, Nf={}: β_c={:.3}, χ_pk={:6.1}, B4_min={:+.3}, Δs={:.2}, ΔF={:.2}, d_MM(0)={:.3}, vis={:.2}",
                w.n_elem, w.nf, w.beta_c_wl, w.chi_peak_wl, w.binder_min_wl, w.latent_heat, w.barrier_df, w.dmm_b0, w.visited_frac
            );
            csv_wl.push_str(&format!(
                "{},{},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n",
                w.n_elem, w.nf, w.m_scalar, w.beta_c_wl, w.chi_peak_wl, w.binder_min_wl, w.latent_heat, w.barrier_df, w.dmm_b0, w.visited_frac
            ));
        }
        let sweep = run_via_b_matter_mass_nf_sweep(36, 900, 0x20B0_9999);
        let mut csv_sw = String::from("N,Nf,m_scalar,dmm_mean,dmm_err,tau_int\n");
        println!("  --- Barrido de masa m y especies N_f = 0..8 en β = 0 (N = 36) ---");
        for r in &sweep {
            if !check_output_len("run_via_b_matter_mass_nf_sweep(row)", r, 5, &mut had_io_err) {
                continue;
            }
            println!(
                "  Nf={:.0}, m={:.2}: d_MM={:.4}±{:.4} (τ_int={:.2})",
                r[0], r[1], r[2], r[3], r[4]
            );
            csv_sw.push_str(&format!("36,{:.0},{:.2},{:.6},{:.6},{:.4}\n", r[0], r[1], r[2], r[3], r[4]));
        }
        save_research_or_fail("via_b_wl_multicanonical.csv", &csv_wl, &mut had_io_err);
        save_research_or_fail("via_b_matter_mass_nf.csv", &csv_sw, &mut had_io_err);
        println!("  Exportado datos_investigacion/via_b_wl_multicanonical.csv + via_b_matter_mass_nf.csv ({:.2} s)", t0.elapsed().as_secs_f64());
    }

    if run_p20 || task == "via-c-tdvp" {
        let t0 = Instant::now();
        println!("=== 24. [Fase 20 — Vía C TDVP + BKT] 2-site U(1)-TDVP en tiempo real (L = 32 sitios, 2³² estados) + diagrama BKT ===");
        let out = run_via_c_tdvp_and_bkt_diagram(16, 36);
        if check_output_len("run_via_c_tdvp_and_bkt_diagram", &out, 9, &mut had_io_err) {
            if let Some(n_bkt) = check_count_and_len("run_via_c_tdvp_and_bkt_diagram(bkt)", &out, 9, out[8], 6, &mut had_io_err) {
                println!(
                    "  2-site U(1)-TDVP (N_r = {:.0}, L = {:.0}, χ = 36): J=0 vA={:.4}, vB={:.4} (mis={:.3}) | J=0,50 vA={:.4}, vB={:.4} (mis={:.3}) | drift_E={:.2e}",
                    out[0], 2.0 * out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]
                );
                let mut csv_bkt = String::from("vB_over_vA,J,Delta_eff,S16,c_eff_16_24,C_neel_d4\n");
                println!("  --- Diagrama de fases BKT (N_r = 16 → 24, χ = 36) ---");
                for i in 0..n_bkt {
                    let r = &out[(9 + 6 * i)..(9 + 6 * (i + 1))];
                    println!(
                        "  vB/vA={:.2}, J={:.2} (Δ_ef={:.3}): S16={:.4}, c_eff(16→24)={:+.3}, C_Néel(d=4)={:+.4}",
                        r[0], r[1], r[2], r[3], r[4], r[5]
                    );
                    csv_bkt.push_str(&format!("{:.4},{:.4},{:.6},{:.6},{:.6},{:.6}\n", r[0], r[1], r[2], r[3], r[4], r[5]));
                }
                let json = format!(
                    "{{\n  \"via\": {},\n  \"nr_tdvp\": {},\n  \"l_sites\": {},\n  \"chi_tdvp\": 36,\n  \"vA_LC_J0\": {},\n  \"vB_LC_J0\": {},\n  \"mismatch_LC_J0\": {},\n  \"vA_LC_J050\": {},\n  \"vB_LC_J050\": {},\n  \"mismatch_LC_J050\": {},\n  \"max_energy_drift\": {}\n}}\n",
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
                save_research_or_fail("via_c_tdvp_bkt.csv", &csv_bkt, &mut had_io_err);
                save_research_or_fail("via_c_tdvp_resumen.json", &json, &mut had_io_err);
                println!("  Exportado datos_investigacion/via_c_tdvp_bkt.csv + via_c_tdvp_resumen.json ({:.2} s)", t0.elapsed().as_secs_f64());
            }
        }
    }

    if task == "pub-checks" || task == "via-c-chi-conv" {
        let t0 = Instant::now();
        println!("=== 25. [Auditoría publicación — Vía C] Convergencia en dimensión de enlace χ ∈ {{24, 32, 44, 56}} (J = 2,50, N_r = 16 → 24) ===");
        let rows = run_via_c_chi_convergence();
        let mut csv = String::from("vB_over_vA,J,chi,E24,S16,c_eff_16_24,C_neel_d4\n");
        for r in &rows {
            if !check_output_len("run_via_c_chi_convergence(row)", r, 7, &mut had_io_err) {
                continue;
            }
            println!(
                "  vB/vA={:.2}, J={:.2}, χ={:2.0}: E24={:+.6}, S16={:.5}, c_eff(16→24)={:+.4}, C_Néel(d=4)={:+.5}",
                r[0], r[1], r[2], r[3], r[4], r[5], r[6]
            );
            csv.push_str(&format!("{:.4},{:.4},{:.0},{:.6},{:.6},{:.6},{:.6}\n", r[0], r[1], r[2], r[3], r[4], r[5], r[6]));
        }
        save_research_or_fail("via_c_chi_convergence.csv", &csv, &mut had_io_err);
        println!("  Exportado datos_investigacion/via_c_chi_convergence.csv ({:.2} s)", t0.elapsed().as_secs_f64());
    }

    if task == "pub-checks" || task == "via-b-multiseed" {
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
                wl_jobs.push((gi, n, nf, st, seed));
            }
        }
        let wl_all = par_map_indexed(&wl_jobs, |_, &(gi, n, nf, st, sd)| {
            (gi, run_via_b_wang_landau_2d(n, nf, 0.80, st, sd))
        });
        let mut csv_ms = String::from("N,Nf,n_seeds,beta_c_mean,beta_c_sem,chi_mean,chi_sem,ds_mean,ds_sem,df_mean,df_sem,dmm0_mean,dmm0_sem,vis_mean\n");
        let mean_sem = |xs: &[f64]| -> (f64, f64) {
            if xs.is_empty() {
                return (0.0, 0.0);
            }
            let k = xs.len() as f64;
            let m = xs.iter().sum::<f64>() / k;
            let var = if xs.len() > 1 {
                xs.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (k - 1.0)
            } else {
                0.0
            };
            (m, (var / k).sqrt())
        };
        for (gi, &(n, nf, _)) in wl_specs.iter().enumerate() {
            let sub: Vec<_> = wl_all.iter().filter(|(i, _)| *i == gi).map(|(_, w)| w).collect();
            let (bc_m, bc_e) = mean_sem(&sub.iter().map(|w| w.beta_c_wl).collect::<Vec<_>>());
            let (ch_m, ch_e) = mean_sem(&sub.iter().map(|w| w.chi_peak_wl).collect::<Vec<_>>());
            let (ds_m, ds_e) = mean_sem(&sub.iter().map(|w| w.latent_heat).collect::<Vec<_>>());
            let (df_m, df_e) = mean_sem(&sub.iter().map(|w| w.barrier_df).collect::<Vec<_>>());
            let (d0_m, d0_e) = mean_sem(&sub.iter().map(|w| w.dmm_b0).collect::<Vec<_>>());
            let (vs_m, _) = mean_sem(&sub.iter().map(|w| w.visited_frac).collect::<Vec<_>>());
            println!(
                "  WL 5-seed N={:2}, Nf={}: β_c={:.4}±{:.4}, χ={:6.1}±{:4.1}, Δs={:.2}±{:.2}, ΔF={:.2}±{:.2}, d_MM(0)={:.3}±{:.3}, vis={:.0}%",
                n, nf, bc_m, bc_e, ch_m, ch_e, ds_m, ds_e, df_m, df_e, d0_m, d0_e, 100.0 * vs_m
            );
            csv_ms.push_str(&format!(
                "{},{},{},{:.5},{:.5},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n",
                n, nf, n_seeds, bc_m, bc_e, ch_m, ch_e, ds_m, ds_e, df_m, df_e, d0_m, d0_e, vs_m
            ));
        }

        // Escalado de tamaño finito de la transición a gran N_f ∈ {0, 2, 4, 6, 8} en N ∈ {24, 36, 48} (β = 0, m = 0,80)
        let mut nf_jobs = Vec::new();
        for &n in &[24usize, 36, 48] {
            let sw = if n <= 24 { 1000usize } else if n <= 36 { 800 } else { 550 };
            for &nf in &[0usize, 2, 4, 6, 8] {
                nf_jobs.push((n, nf, sw));
            }
        }
        let nf_rows = par_map_indexed(&nf_jobs, |i, &(n, nf, sw)| {
            run_via_b_large_nf_point(n, nf, 0.80, sw, 0x20B6_1111 ^ (i as u64 * 7919))
        });
        let mut csv_nf = String::from("N,Nf,m_scalar,dmm_mean,dmm_err,tau_int\n");
        println!("  --- Escalado finito de la transición a gran N_f (β = 0, m = 0,80) ---");
        for r in &nf_rows {
            if !check_output_len("run_via_b_large_nf_point(row)", r, 5, &mut had_io_err) {
                continue;
            }
            println!("  N={:2.0}, Nf={:.0}: d_MM={:.4}±{:.4} (τ_int={:.2})", r[0], r[1], r[2], r[3], r[4]);
            csv_nf.push_str(&format!("{:.0},{:.0},0.80,{:.6},{:.6},{:.4}\n", r[0], r[1], r[2], r[3], r[4]));
        }
        save_research_or_fail("via_b_wl_multiseed.csv", &csv_ms, &mut had_io_err);
        save_research_or_fail("via_b_large_nf_fss.csv", &csv_nf, &mut had_io_err);
        println!("  Exportado datos_investigacion/via_b_wl_multiseed.csv + via_b_large_nf_fss.csv ({:.2} s)", t0.elapsed().as_secs_f64());
    }

    if task == "reverse-physics" {
        let t0 = Instant::now();
        println!("=== [Fase 14 — Reverse Physics] Carcassi, Aidala et al. (2026) ===");
        let u = get_univ(&mut univ_slot);
        let he = u.reverse_physics_high_entropy_limit(1.6, 0.5, 2.0);
        if he.len() < 8 {
            eprintln!("ERROR: salida incompleta de reverse_physics_high_entropy_limit (len={})", he.len());
            had_io_err = true;
        } else {
            println!(
                "  1) Límite clásico de alta entropía (arXiv:2411.00972, gato α=1,6, γ_th=0,5, n_th=2,0):"
            );
            println!(
                "     Vacío |S_Wig−S_vN| = {:.4} (exacto 1−ln2 = 0,3069); gato t=0→4: S_vN = {:.2e}→{:.4}, N_W = {:.4}→{:.2e}, |S_Wig−S_vN| = {:.4}, ΔqΔp = {:.3}, tr_err = {:.2e}",
                he[0], he[3], he[4], he[1], he[2], he[5], he[6], he[7]
            );
        }
        let cmp = u.gaussian_same_purity_comparison(0.75, 0.10, 0.35, 0.2, 2.0);
        if cmp.len() < 8 {
            eprintln!("ERROR: salida incompleta de gaussian_same_purity_comparison (len={})", cmp.len());
            had_io_err = true;
        } else {
            println!(
                "     Matiz 2 modos (Micheli et al., PRD 2026): igual pureza γ_A={:.6} = γ_B={:.6}, pero E_NA={:.4} (entrelazado) vs E_NB={:.4} (separable)",
                cmp[0], cmp[4], cmp[3], cmp[7]
            );
        }
        let ht = u.reverse_physics_hilbert_topology();
        let (na, nb) = if ht.len() >= 3 && ht[0].is_finite() && ht[1].is_finite() && ht[0] >= 1.0 && ht[1] >= 1.0 {
            (ht[0] as usize, ht[1] as usize)
        } else {
            (0, 0)
        };
        let need_ht = na.checked_add(nb).and_then(|s| s.checked_mul(7)).and_then(|k| k.checked_add(3));
        if na == 0 || nb == 0 || need_ht.is_none_or(|need| ht.len() < need) {
            eprintln!("ERROR: salida incompleta de reverse_physics_hilbert_topology (len={}, na={}, nb={})", ht.len(), na, nb);
            had_io_err = true;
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
        let lm = u.reverse_physics_lindblad_measurement(2.5, 12.0);
        if lm.len() < 9 {
            eprintln!("ERROR: salida incompleta de reverse_physics_lindblad_measurement (len={})", lm.len());
            had_io_err = true;
        } else {
            println!(
                "  3) Medida no selectiva (Lüders degenerada) como Lindblad: dist_Lüders = {:.2e}, err_coh_deg = {:.2e}, err_Born = {:.2e}, S_vN = {:.2e}→{:.6} (H_Born={:.6}), mono_viol = {:.2e}, S_unit = {:.2e} ({:.2} s)",
                lm[0], lm[1], lm[2], lm[3], lm[4], lm[5], lm[6], lm[8], t0.elapsed().as_secs_f64()
            );
        }
    }

    if qca_spacetime_lab::via_b_causal_pt::pt_checkpoint_io_error_count() > 0 {
        had_io_err = true;
    }
    if had_io_err {
        std::process::exit(1);
    }
}
