//! Utilidades compartidas, validación de argumentos y contexto del CLI `qsu_cli`.

use qca_spacetime_lab::research_io::write_research_file;
use qca_spacetime_lab::QuantumSpacetimeUniverse;

pub const VALID_TASKS: &[&str] = &[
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

#[derive(Debug, PartialEq, Eq)]
pub enum CliAction {
    Help,
    Run { task: String, resume: bool },
}

pub fn print_usage() {
    println!("Uso: qsu_cli [tarea] [--resume]");
    println!("Opciones:");
    println!("  --help, -h   Muestra esta ayuda.");
    println!("  --resume     Reanuda checkpoints previos en tareas FSS (all, phase19, via-b-fss).");
    println!("               Por defecto las corridas son frescas y deterministas (resume=false).");
    println!("Nota: la tarea 'all' ejecuta phase15..phase20; 'pub-checks' y 'reverse-physics' se invocan explícitamente.");
    println!("Tareas disponibles:");
    println!("  {}", VALID_TASKS.join(" | "));
}

pub fn parse_cli_args(raw_args: &[String]) -> Result<CliAction, String> {
    let mut task_arg: Option<String> = None;
    let mut resume = false;
    let mut show_help = false;

    for arg in raw_args {
        match arg.as_str() {
            "--help" | "-h" | "help" => {
                show_help = true;
            }
            "--resume" => {
                if resume {
                    return Err("Error: opción '--resume' repetida.\nUso: qsu_cli [tarea] [--resume]".to_string());
                }
                resume = true;
            }
            s if s.starts_with('-') => {
                return Err(format!(
                    "Error: opción desconocida {s:?}.\nUso: qsu_cli [tarea] [--resume]\nUsa --help para listar las tareas válidas."
                ));
            }
            s => {
                if task_arg.is_some() {
                    return Err(format!(
                        "Error: argumento extra inesperado {s:?} (solo se acepta una tarea).\nUso: qsu_cli [tarea] [--resume]"
                    ));
                }
                task_arg = Some(s.to_string());
            }
        }
    }

    if show_help {
        if raw_args.len() > 1 {
            return Err(
                "Error: argumentos extra inesperados junto a --help.\nUso: qsu_cli [--help | [tarea] [--resume]]"
                    .to_string(),
            );
        }
        return Ok(CliAction::Help);
    }

    let task = task_arg.unwrap_or_else(|| "all".to_string());
    if !VALID_TASKS.contains(&task.as_str()) {
        return Err(format!(
            "Error: tarea desconocida {task:?}.\nUsa --help para listar las tareas válidas ({}).",
            VALID_TASKS.join(", ")
        ));
    }
    if resume && !matches!(task.as_str(), "all" | "phase19" | "via-b-fss") {
        return Err(format!(
            "Error: la bandera '--resume' solo aplica a tareas con checkpoints (all, phase19, via-b-fss), no a {task:?}."
        ));
    }

    Ok(CliAction::Run { task, resume })
}

pub struct CliCtx {
    univ_slot: Option<QuantumSpacetimeUniverse>,
    pub had_err: bool,
}

impl CliCtx {
    pub fn new() -> Self {
        CliCtx {
            univ_slot: None,
            had_err: false,
        }
    }

    pub fn univ(&mut self) -> &mut QuantumSpacetimeUniverse {
        self.univ_slot
            .get_or_insert_with(|| QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0))
    }

    /// Libera los búferes temporales del universo auxiliar compartido entre fases de `qsu_cli all`.
    pub fn reset_univ(&mut self) {
        if let Some(u) = self.univ_slot.as_mut() {
            u.reset_lab_buffers();
        }
    }

    pub fn save_research(&mut self, rel_path: &str, content: &str) {
        if let Err(e) = write_research_file(rel_path, content) {
            eprintln!("ERROR escribiendo datos_investigacion/{rel_path}: {e}");
            self.had_err = true;
        }
    }

    pub fn check_len(&mut self, label: &str, out: &[f64], min_len: usize) -> bool {
        if out.len() < min_len {
            eprintln!(
                "ERROR: salida incompleta de {label} (len={}, requerido>={min_len})",
                out.len()
            );
            self.had_err = true;
            false
        } else {
            true
        }
    }

    pub fn check_count_and_len(
        &mut self,
        label: &str,
        out: &[f64],
        header_len: usize,
        count_val: f64,
        stride: usize,
    ) -> Option<usize> {
        if !count_val.is_finite() || count_val < 0.0 || count_val > 1_000_000.0 {
            eprintln!("ERROR: contador inválido en {label} ({count_val})");
            self.had_err = true;
            return None;
        }
        let count = count_val.round() as usize;
        let need = count.checked_mul(stride).and_then(|k| k.checked_add(header_len));
        if need.is_none_or(|n| out.len() < n) {
            eprintln!(
                "ERROR: salida truncada en {label} (len={}, count={count}, stride={stride}, header={header_len})",
                out.len()
            );
            self.had_err = true;
            None
        } else {
            Some(count)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parse_cli_args_accepts_defaults_help_and_valid_resume() {
        assert_eq!(
            parse_cli_args(&[]),
            Ok(CliAction::Run { task: "all".to_string(), resume: false })
        );
        assert_eq!(parse_cli_args(&svec(&["--help"])), Ok(CliAction::Help));
        assert_eq!(parse_cli_args(&svec(&["-h"])), Ok(CliAction::Help));
        assert_eq!(
            parse_cli_args(&svec(&["via-b-fss", "--resume"])),
            Ok(CliAction::Run { task: "via-b-fss".to_string(), resume: true })
        );
        assert_eq!(
            parse_cli_args(&svec(&["--resume", "phase19"])),
            Ok(CliAction::Run { task: "phase19".to_string(), resume: true })
        );
    }

    #[test]
    fn parse_cli_args_rejects_invalid_flags_tasks_and_combinations() {
        assert!(parse_cli_args(&svec(&["--unknown"])).is_err());
        assert!(parse_cli_args(&svec(&["--resume", "--resume"])).is_err());
        assert!(parse_cli_args(&svec(&["via-a", "--resume"])).is_err());
        assert!(parse_cli_args(&svec(&["via-a", "via-b"])).is_err());
        assert!(parse_cli_args(&svec(&["--help", "via-a"])).is_err());
        assert!(parse_cli_args(&svec(&["nonexistent-task"])).is_err());
    }

    #[test]
    fn cli_ctx_validates_lengths_and_counts_safely() {
        let mut ctx = CliCtx::new();
        assert!(ctx.check_len("ok", &[1.0, 2.0, 3.0], 3));
        assert!(!ctx.had_err);
        assert!(!ctx.check_len("short", &[1.0], 3));
        assert!(ctx.had_err);

        let mut ctx2 = CliCtx::new();
        assert_eq!(ctx2.check_count_and_len("rows", &[0.0; 14], 4, 2.0, 5), Some(2));
        assert!(!ctx2.had_err);
        assert_eq!(ctx2.check_count_and_len("nan", &[0.0; 14], 4, f64::NAN, 5), None);
        assert!(ctx2.had_err);
        let mut ctx3 = CliCtx::new();
        assert_eq!(ctx3.check_count_and_len("trunc", &[0.0; 10], 4, 2.0, 5), None);
        assert!(ctx3.had_err);
    }
}
