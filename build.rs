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

/// Verifica que `CARGO_MANIFEST_DIR` coincida con la raíz del repositorio Git (`--show-toplevel`)
/// para que un tarball empaquetado (p. ej. Zenodo) dentro de otro repo nunca herede un SHA ajeno.
fn is_own_git_repo() -> bool {
    let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") else {
        return false;
    };
    let Some(top) = run_trimmed("git", &["rev-parse", "--show-toplevel"]) else {
        return false;
    };
    match (std::fs::canonicalize(&manifest), std::fs::canonicalize(&top)) {
        (Ok(m), Ok(t)) => m == t,
        _ => Path::new(&manifest) == Path::new(&top),
    }
}

/// Resuelve el directorio `.git` tanto en repositorios estándar como en *worktrees*,
/// únicamente si el repositorio pertenece al propio paquete (`CARGO_MANIFEST_DIR`).
fn resolve_git_dir() -> Option<PathBuf> {
    if !is_own_git_repo() {
        return None;
    }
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

/// Registra recursivamente `cargo:rerun-if-changed` sobre `src/*.rs` para que editar o revertir
/// cualquier fuente actualice el sufijo `-dirty` de `QCA_GIT_SHA` (Cargo ya recompila el crate
/// en esos casos, por lo que no introduce recompilaciones innecesarias en árboles sin cambios).
fn watch_source_tree(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            watch_source_tree(&p);
        } else if p.extension().is_some_and(|ext| ext == "rs") {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
}

/// Emite `cargo:rerun-if-changed` sobre `HEAD`, `index`, la referencia activa (`refs/heads/...`) y
/// `packed-refs` (incluyendo `commondir` en *worktrees* y `refs/heads` cuando el ref está empaquetado),
/// evitando que `QCA_GIT_SHA` quede congelado tras nuevos commits o cambios en el índice.
fn watch_git_head(git_dir: &Path) {
    let head_path = git_dir.join("HEAD");
    if !head_path.exists() {
        return;
    }
    println!("cargo:rerun-if-changed={}", head_path.display());
    let index_path = git_dir.join("index");
    if index_path.exists() {
        println!("cargo:rerun-if-changed={}", index_path.display());
    }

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
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=Cargo.lock");
    watch_source_tree(Path::new("src"));

    let git_dir = resolve_git_dir();
    if let Some(ref gd) = git_dir {
        watch_git_head(gd);
    }

    let git_sha = if git_dir.is_some() {
        match run_trimmed("git", &["rev-parse", "--short=12", "HEAD"]) {
            Some(sha) => {
                let is_dirty = Command::new("git")
                    .args(["status", "--porcelain", "--untracked-files=no"])
                    .output()
                    .ok()
                    .is_some_and(|o| o.status.success() && !o.stdout.is_empty());
                if is_dirty { format!("{sha}-dirty") } else { sha }
            }
            None => "unknown".to_string(),
        }
    } else {
        "unknown".to_string()
    };
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let rustc_version = run_trimmed(&rustc, &["--version"])
        .unwrap_or_else(|| "unknown".to_string());

    println!("cargo:rustc-env=QCA_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=QCA_RUSTC_VERSION={rustc_version}");
}
