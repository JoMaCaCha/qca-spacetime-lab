//! Ejecutable nativo por lotes (`qsu_cli`) con soporte multihilo acotado (`std::thread::scope`)
//! para los estudios pesados de muchos cuerpos (MPS/DMRG/TDVP), espacio-tiempo covariante y las
//! Vías A, B y C de investigación, modularizado por subcomando.
//!
//! Uso:
//!   cargo run --release --bin qsu_cli -- [--help | [tarea] [--resume]]

mod common;
mod extra;
mod phases;
mod via_a;
mod via_b;
mod via_c;

use common::{parse_cli_args, print_usage, CliAction, CliCtx};

fn main() {
    let mut raw_args: Vec<String> = Vec::new();
    for os_arg in std::env::args_os().skip(1) {
        match os_arg.into_string() {
            Ok(s) => raw_args.push(s),
            Err(bad) => {
                eprintln!("Error: argumento CLI con UTF-8 inválido: {bad:?}");
                std::process::exit(2);
            }
        }
    }
    let (task, resume) = match parse_cli_args(&raw_args) {
        Ok(CliAction::Help) => {
            print_usage();
            return;
        }
        Ok(CliAction::Run { task, resume }) => (task, resume),
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    let mut ctx = CliCtx::new();
    let run_all = task == "all";
    let run_p15 = run_all || task == "phase15";
    let run_p16 = run_all || task == "phase16";
    let run_p17 = run_all || task == "phase17";
    let run_p18 = run_all || task == "phase18";
    let run_p19 = run_all || task == "phase19";
    let run_p20 = run_all || task == "phase20";

    phases::run_phase15_to_17(&mut ctx, &task, run_p15, run_p16, run_p17);
    ctx.reset_univ();

    if run_p18 || task == "via-a" {
        via_a::run_via_a(&mut ctx);
    }
    if run_p18 || task == "via-b" {
        via_b::run_via_b(&mut ctx);
    }
    if run_p18 || task == "via-c" {
        via_c::run_via_c(&mut ctx);
    }
    ctx.reset_univ();
    if run_p19 || task == "via-a-chiral" {
        via_a::run_via_a_chiral(&mut ctx);
    }
    if run_p19 || task == "via-b-fss" {
        via_b::run_via_b_fss(&mut ctx, resume);
    }
    if run_p19 || task == "via-c-scaling" {
        via_c::run_via_c_scaling(&mut ctx);
    }
    ctx.reset_univ();
    if run_p20 || task == "via-a-yee4" {
        via_a::run_via_a_yee4(&mut ctx);
    }
    if run_p20 || task == "via-b-wl" {
        via_b::run_via_b_wl(&mut ctx);
    }
    if run_p20 || task == "via-c-tdvp" {
        via_c::run_via_c_tdvp(&mut ctx);
    }
    ctx.reset_univ();
    if task == "pub-checks" || task == "via-c-chi-conv" {
        via_c::run_via_c_chi_conv(&mut ctx);
    }
    if task == "pub-checks" || task == "via-b-multiseed" {
        via_b::run_via_b_multiseed(&mut ctx);
    }
    if task == "reverse-physics" {
        extra::run_reverse_physics(&mut ctx);
    }
    ctx.reset_univ();

    if qca_spacetime_lab::via_b_causal_pt::pt_checkpoint_io_error_count() > 0 {
        ctx.had_err = true;
    }
    if ctx.had_err {
        std::process::exit(1);
    }
}
