//! Captura metadatos de compilación (`QCA_GIT_SHA` y `QCA_RUSTC_VERSION`) para trazabilidad
//! reproducible de los artefactos exportados por `qsu_cli` y los checkpoints JSON.
//! Si el árbol no contiene metadatos Git (p. ej. tarball de Zenodo), usa `"unknown"` sin fallar.

use std::path::{Path, PathBuf};
use std::process::Command;

fn run_trimmed(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let sanitized: String = s
        .trim()
        .chars()
        .map(|c| if c == '\r' || c == '\n' { ' ' } else { c })
        .collect();
    let trimmed = sanitized.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Resuelve el directorio `.git` tanto en repositorios estándar, subdirectorios como en *worktrees*.
fn resolve_git_dir() -> Option<PathBuf> {
    if let Some(dir) = run_trimmed("git", &["rev-parse", "--git-dir"]) {
        let p = PathBuf::from(dir);
        if p.exists() {
            return Some(p);
        }
    }
    let dot_git = Path::new(".git");
    if dot_git.is_dir() {
        return Some(dot_git.to_path_buf());
    }
    if dot_git.is_file() {
        let text = std::fs::read_to_string(dot_git).ok()?;
        let rel = text.lines().next()?.trim().strip_prefix("gitdir:")?.trim();
        if !rel.is_empty() {
            return Some(PathBuf::from(rel));
        }
    }
    None
}

/// Emite `cargo:rerun-if-changed` sobre `HEAD`, la referencia activa (`refs/heads/...`) y
/// `packed-refs` (incluyendo `commondir` en *worktrees* y `refs/heads` cuando el ref está empaquetado),
/// evitando que `QCA_GIT_SHA` quede congelado tras nuevos commits en la misma rama.
fn watch_git_head() {
    let Some(git_dir) = resolve_git_dir() else {
        return;
    };
    let head_path = git_dir.join("HEAD");
    if !head_path.exists() {
        return;
    }
    println!("cargo:rerun-if-changed={}", head_path.display());

    // En git worktrees, `refs/` y `packed-refs` viven en `commondir`.
    let common_dir = std::fs::read_to_string(git_dir.join("commondir"))
        .ok()
        .map(|s| {
            let p = PathBuf::from(s.trim());
            if p.is_absolute() { p } else { git_dir.join(p) }
        });

    let mut watched_loose_ref = false;
    if let Ok(head_text) = std::fs::read_to_string(&head_path) {
        if let Some(ref_rel) = head_text.trim().strip_prefix("ref:").map(str::trim) {
            let ref_in_git = git_dir.join(ref_rel);
            if ref_in_git.exists() {
                println!("cargo:rerun-if-changed={}", ref_in_git.display());
                watched_loose_ref = true;
            } else if let Some(ref cd) = common_dir {
                let ref_in_common = cd.join(ref_rel);
                if ref_in_common.exists() {
                    println!("cargo:rerun-if-changed={}", ref_in_common.display());
                    watched_loose_ref = true;
                }
            }
            if !watched_loose_ref {
                // Tras `git gc` o un clon fresco el ref vive solo en `packed-refs`: vigilar
                // `refs/heads` para reejecutar `build.rs` cuando el próximo commit cree el ref suelto.
                let heads_dir = git_dir.join("refs").join("heads");
                if heads_dir.is_dir() {
                    println!("cargo:rerun-if-changed={}", heads_dir.display());
                }
                if let Some(ref cd) = common_dir {
                    let common_heads = cd.join("refs").join("heads");
                    if common_heads.is_dir() && common_heads != heads_dir {
                        println!("cargo:rerun-if-changed={}", common_heads.display());
                    }
                }
            }
        }
    }

    let packed = git_dir.join("packed-refs");
    if packed.exists() {
        println!("cargo:rerun-if-changed={}", packed.display());
    }
    if let Some(ref cd) = common_dir {
        let common_packed = cd.join("packed-refs");
        if common_packed.exists() && common_packed != packed {
            println!("cargo:rerun-if-changed={}", common_packed.display());
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    watch_git_head();

    let git_sha = match run_trimmed("git", &["rev-parse", "--short=12", "HEAD"]) {
        Some(sha) => {
            let is_dirty = Command::new("git")
                .args(["status", "--porcelain", "--untracked-files=no"])
                .output()
                .ok()
                .is_some_and(|o| o.status.success() && !o.stdout.is_empty());
            if is_dirty { format!("{sha}-dirty") } else { sha }
        }
        None => "unknown".to_string(),
    };
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let rustc_version = run_trimmed(&rustc, &["--version"])
        .unwrap_or_else(|| "unknown".to_string());

    println!("cargo:rustc-env=QCA_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=QCA_RUSTC_VERSION={rustc_version}");
}
