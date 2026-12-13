//! Captura metadatos de compilación (`QCA_GIT_SHA` y `QCA_RUSTC_VERSION`) para trazabilidad
//! reproducible de los artefactos exportados por `qsu_cli` y los checkpoints JSON.
//! Si el árbol no contiene metadatos Git (p. ej. tarball de Zenodo), usa `"unknown"` sin fallar.

use std::path::Path;
use std::process::Command;

fn run_trimmed(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if Path::new(".git/HEAD").exists() {
        println!("cargo:rerun-if-changed=.git/HEAD");
    }

    let git_sha = run_trimmed("git", &["rev-parse", "--short=12", "HEAD"])
        .unwrap_or_else(|| "unknown".to_string());
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let rustc_version = run_trimmed(&rustc, &["--version"])
        .unwrap_or_else(|| "unknown".to_string());

    println!("cargo:rustc-env=QCA_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=QCA_RUSTC_VERSION={rustc_version}");
}
