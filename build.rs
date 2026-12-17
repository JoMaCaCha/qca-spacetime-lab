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

/// Verifica si `CARGO_MANIFEST_DIR` contiene directamente un `.git` propio (directorio o archivo
/// `gitdir:` de *worktree*) sin ascender a directorios padres, evitando heredar repos ajenos cuando
/// el binario `git` no está disponible en el entorno.
fn resolve_local_dot_git(manifest: &Path) -> Option<PathBuf> {
    let dot_git = manifest.join(".git");
    if dot_git.is_dir() {
        return Some(dot_git);
    }
    if dot_git.is_file() {
        let text = std::fs::read_to_string(&dot_git).ok()?;
        let rel = text.lines().next()?.trim().strip_prefix("gitdir:")?.trim();
        if !rel.is_empty() {
            let p = PathBuf::from(rel);
            let resolved = if p.is_absolute() { p } else { manifest.join(p) };
            if resolved.exists() {
                return Some(resolved);
            }
        }
    }
    None
}

/// Verifica que `CARGO_MANIFEST_DIR` coincida con la raíz del repositorio Git (`--show-toplevel`)
/// para que un tarball empaquetado (p. ej. Zenodo) dentro de otro repo nunca herede un SHA ajeno.
/// Si el binario `git` no está disponible, solo acepta un `.git` presente en `CARGO_MANIFEST_DIR`.
fn is_own_git_repo() -> bool {
    let Ok(manifest) = std::env::var("CARGO_MANIFEST_DIR") else {
        return false;
    };
    let Some(top) = run_trimmed("git", &["rev-parse", "--show-toplevel"]) else {
        return resolve_local_dot_git(Path::new(&manifest)).is_some();
    };
    match (std::fs::canonicalize(&manifest), std::fs::canonicalize(&top)) {
        (Ok(m), Ok(t)) => m == t,
        _ => {
            let m_norm = manifest.replace('\\', "/");
            let t_norm = top.replace('\\', "/");
            let m_trim = m_norm.trim_end_matches('/');
            let t_trim = t_norm.trim_end_matches('/');
            if cfg!(windows) {
                m_trim.eq_ignore_ascii_case(t_trim)
            } else {
                m_trim == t_trim
            }
        }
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
    let manifest = std::env::var("CARGO_MANIFEST_DIR").ok()?;
    resolve_local_dot_git(Path::new(&manifest))
}

/// Emite `cargo:rerun-if-changed` solo si la ruta es UTF-8 válida y no contiene saltos de línea
/// (`\r`/`\n`), evitando rutas corruptas (U+FFFD) o inyección de directivas Cargo (M-3, P3).
fn emit_rerun_if_changed(p: &Path) {
    let Some(s) = p.to_str() else {
        return;
    };
    if !s.is_empty() && !s.contains('\n') && !s.contains('\r') {
        println!("cargo:rerun-if-changed={s}");
    }
}

/// Registra recursivamente `cargo:rerun-if-changed` sobre `src/*.rs` usando `entry.file_type()`
/// (no sigue enlaces simbólicos de directorio, evitando ciclos/desbordamiento de pila) para que
/// editar o revertir cualquier fuente actualice el sufijo `-dirty` de `QCA_GIT_SHA`.
fn watch_source_tree(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut items: Vec<(PathBuf, std::fs::FileType)> = entries
        .filter_map(|e| {
            let entry = e.ok()?;
            let ft = entry.file_type().ok()?;
            Some((entry.path(), ft))
        })
        .collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    for (p, ft) in items {
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            watch_source_tree(&p);
        } else if ft.is_file() && p.extension().is_some_and(|ext| ext == "rs") {
            emit_rerun_if_changed(&p);
        }
    }
}

/// Encuentra el directorio ancestro existente más cercano a `target` dentro de `root`
/// (cubre ramas con `/` como `refs/heads/feature/x` cuando el ref aún está empaquetado).
fn nearest_existing_dir(root: &Path, target: &Path) -> Option<PathBuf> {
    let mut cur = target.parent();
    while let Some(dir) = cur {
        if dir.is_dir() {
            return Some(dir.to_path_buf());
        }
        if dir == root {
            break;
        }
        cur = dir.parent();
    }
    None
}

/// Emite `cargo:rerun-if-changed` sobre `HEAD`, `index`, la referencia activa (`refs/heads/...`) y
/// `packed-refs` (incluyendo `commondir` en *worktrees* y el ancestro existente más cercano cuando
/// el ref está empaquetado), evitando que `QCA_GIT_SHA` quede congelado tras nuevos commits.
fn watch_git_head(git_dir: &Path) {
    let head_path = git_dir.join("HEAD");
    if !head_path.exists() {
        return;
    }
    emit_rerun_if_changed(&head_path);
    let index_path = git_dir.join("index");
    if index_path.exists() {
        emit_rerun_if_changed(&index_path);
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
                emit_rerun_if_changed(&ref_in_git);
                watched_loose_ref = true;
            } else if let Some(ref cd) = common_dir {
                let ref_in_common = cd.join(ref_rel);
                if ref_in_common.exists() {
                    emit_rerun_if_changed(&ref_in_common);
                    watched_loose_ref = true;
                }
            }
            if !watched_loose_ref {
                // Tras `git gc` o un clon fresco el ref vive solo en `packed-refs`: vigilar el
                // directorio ancestro existente más cercano a `ref_rel` (p. ej. `refs/heads/feature`).
                let local_anc = nearest_existing_dir(git_dir, &ref_in_git);
                if let Some(ref d) = local_anc {
                    emit_rerun_if_changed(d);
                }
                if let Some(ref cd) = common_dir {
                    let ref_in_common = cd.join(ref_rel);
                    if let Some(d) = nearest_existing_dir(cd, &ref_in_common) {
                        if local_anc.as_ref() != Some(&d) {
                            emit_rerun_if_changed(&d);
                        }
                    }
                }
            }
        }
    }

    let packed = git_dir.join("packed-refs");
    if packed.exists() {
        emit_rerun_if_changed(&packed);
    }
    let reftable_list = git_dir.join("reftable").join("tables.list");
    if reftable_list.exists() {
        emit_rerun_if_changed(&reftable_list);
    }
    if let Some(ref cd) = common_dir {
        let common_packed = cd.join("packed-refs");
        if common_packed.exists() && common_packed != packed {
            emit_rerun_if_changed(&common_packed);
        }
        let common_reftable = cd.join("reftable").join("tables.list");
        if common_reftable.exists() && common_reftable != reftable_list {
            emit_rerun_if_changed(&common_reftable);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    if Path::new("Cargo.lock").exists() {
        println!("cargo:rerun-if-changed=Cargo.lock");
    }
    watch_source_tree(Path::new("src"));

    let git_dir = resolve_git_dir();
    if let Some(ref gd) = git_dir {
        watch_git_head(gd);
    }

    let git_sha = if git_dir.is_some() {
        match run_trimmed("git", &["rev-parse", "--short=12", "HEAD"]) {
            Some(sha) => {
                let is_dirty = Command::new("git")
                    .args(["status", "--porcelain", "--untracked-files=no", "--", "src", "Cargo.toml", "Cargo.lock", "build.rs"])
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
