#!/usr/bin/env node
// ---------------------------------------------------------------------------
// Verificador local `pre-push` (invocado automáticamente por `.githooks/pre-push`
// al ejecutar `git push` tras activarlo con `node scripts/instalar_hooks.mjs`).
//
// Detecta empujes hacia la rama de despliegue (`refs/heads/main`), inspecciona
// exactamente los archivos modificados respecto al remoto (con las mismas reglas
// que `detect-changes` en `.github/workflows/ci.yml`) y ejecuta únicamente las
// verificaciones afectadas antes de permitir el `git push`:
//   - `QCA_PREPUSH_MODO=completo` (predeterminado): clippy `-D warnings` en 4
//     objetivos + doc-tests + `--no-default-features` + suite Rust completa
//     nativa con `[profile.ci-test]` (todos los núcleos locales) + Python/SciPy
//     + JS/WASM según archivos tocados.
//   - `QCA_PREPUSH_MODO=rapido`: igual, pero ejecuta solo fases Rust 18–26.
//   - `QCA_PREPUSH_MODO=docker`: delega en `scripts/simular_despliegue.mjs`
//     (auditorías + CI completo en Ubuntu 24.04 + GitHub Pages + Chromium E2E).
//
// Variables opcionales:
//   - `QCA_PREPUSH_TODAS_RAMAS=1`: valida también empujes a ramas que no son `main`.
//   - `QCA_PREPUSH_OMITIR=1`: omite la verificación de forma explícita.
//
// Cero dependencias npm: usa únicamente módulos nativos de Node.js.
// ---------------------------------------------------------------------------

import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const SHA_CERO = '0000000000000000000000000000000000000000';
export const MODOS_VALIDOS = Object.freeze(['completo', 'rapido', 'docker']);

/**
 * Analiza las líneas recibidas por stdin desde Git en un hook `pre-push`:
 * `<local_ref> <local_sha> <remote_ref> <remote_sha>`
 */
export function parsearLineasPrePush(texto) {
  const entradas = [];
  for (const linea of String(texto ?? '').split(/\r?\n/)) {
    const limpia = linea.trim();
    if (!limpia) continue;
    const partes = limpia.split(/\s+/);
    if (partes.length < 4) {
      throw new Error(`Entrada pre-push mal formada (se esperaban 4 campos): ${JSON.stringify(linea)}`);
    }
    const [localRef, localSha, remoteRef, remoteSha] = partes;
    entradas.push({
      localRef,
      localSha,
      remoteRef,
      remoteSha,
      esBorrado: localSha === SHA_CERO,
      esMain: remoteRef === 'refs/heads/main' || localRef === 'refs/heads/main',
    });
  }
  return entradas;
}

/**
 * Clasifica los archivos modificados con las mismas reglas que `detect-changes`
 * en `.github/workflows/ci.yml`, más detección de cambios en infraestructura CI/Docker.
 */
export function clasificarCambiosLocales(archivos) {
  const lista = (archivos ?? []).map((a) => String(a).replace(/\\/g, '/').trim()).filter(Boolean);
  const rustRe = /^(src\/|build\.rs$|Cargo\.(toml|lock)$|rust-toolchain\.toml$|\.cargo\/config\.toml$|\.config\/nextest\.toml$|datos_investigacion\/checkpoints\/|datos_investigacion\/via_a_coupled_yee4\.json$|\.github\/workflows\/ci\.yml$)/;
  const pythonRe = /^(scripts\/.*\.py$|videos_divulgacion\/.*\.py$|requirements-(ci|video)\.txt$|pyproject\.toml$|Cargo\.toml$|README\.md$|CONTRIBUTING\.md$|CITATION\.cff$|datos_investigacion\/|figuras_publicacion\/|\.github\/workflows\/ci\.yml$)/;
  const pagesRe = /^(build\.rs$|Cargo\.(toml|lock)$|rust-toolchain\.toml$|\.cargo\/config\.toml$|index\.html$|SECURITY\.md$|favicon\.svg$|styles\/|js\/|scripts\/.*\.mjs$|\.github\/workflows\/ci\.yml$)/;
  const ciInfraRe = /^(\.github\/|docker\/|compose\.simulacion\.yaml$)/;
  const srcNoTestNoCli = (f) => f.startsWith('src/') && !f.startsWith('src/tests/') && !f.startsWith('src/bin/qsu_cli/');

  const rust = lista.some((f) => rustRe.test(f));
  const python = lista.some((f) => pythonRe.test(f) || srcNoTestNoCli(f));
  let pages = lista.some((f) => pagesRe.test(f) || srcNoTestNoCli(f));
  if (rust || python) {
    // Igual que `ci.yml` en `push`: si cambia Rust o Python, el sitio Pages también se verifica.
    pages = true;
  }
  const wasmCompilar = lista.some(
    (f) => /^(build\.rs$|Cargo\.(toml|lock)$|rust-toolchain\.toml$|\.cargo\/config\.toml$)/.test(f) || srcNoTestNoCli(f),
  );
  const ciInfra = lista.some((f) => ciInfraRe.test(f));

  return { rust, python, pages, wasmCompilar, ciInfra, totalArchivos: lista.length };
}

function ejecutarComando(cmd, args, opciones = {}) {
  const r = spawnSync(cmd, args, {
    cwd: ROOT,
    stdio: opciones.silencioso ? ['ignore', 'pipe', 'pipe'] : 'inherit',
    env: { ...process.env, ...(opciones.env ?? {}) },
  });
  if (r.error) {
    throw new Error(`No se pudo ejecutar '${cmd}': ${r.error.message}`);
  }
  if (r.status !== 0) {
    const detalle = opciones.silencioso
      ? `\n${`${r.stdout?.toString() ?? ''}${r.stderr?.toString() ?? ''}`.trim().split('\n').slice(-30).join('\n')}`
      : '';
    throw new Error(`Falló '${cmd} ${args.join(' ')}' (código ${r.status}).${detalle}`);
  }
  return r;
}

function comandoDisponible(cmd, args = ['--version']) {
  const r = spawnSync(cmd, args, { cwd: ROOT, stdio: 'ignore' });
  return !r.error && r.status === 0;
}

function detectarPythonLocal(root = ROOT) {
  const candidatos = [
    path.join(root, '.venv', 'Scripts', 'python.exe'),
    path.join(root, '.venv', 'bin', 'python'),
    'python3',
    'python',
  ];
  for (const cand of candidatos) {
    if (cand.includes(path.sep) && !existsSync(cand)) continue;
    const r = spawnSync(cand, ['-c', 'import numpy, scipy, matplotlib; print("ok")'], {
      cwd: root,
      stdio: 'ignore',
    });
    if (!r.error && r.status === 0) return cand;
  }
  return null;
}

function obtenerArchivosModificados(entradas) {
  const conjunto = new Set();
  for (const e of entradas) {
    if (e.esBorrado) continue;
    const tieneBase = e.remoteSha !== SHA_CERO
      && spawnSync('git', ['cat-file', '-e', `${e.remoteSha}^{commit}`], { cwd: ROOT, stdio: 'ignore' }).status === 0;
    const args = tieneBase
      ? ['-c', 'core.quotePath=false', 'diff', '--name-only', e.remoteSha, e.localSha]
      : ['-c', 'core.quotePath=false', 'ls-files'];
    const r = spawnSync('git', args, { cwd: ROOT, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 });
    if (r.status !== 0) {
      throw new Error(`No se pudieron calcular los archivos modificados con git: ${r.stderr ?? ''}`);
    }
    for (const linea of r.stdout.split(/\r?\n/)) {
      const f = linea.trim();
      if (f) conjunto.add(f);
    }
  }
  return [...conjunto].sort();
}

function listarArchivosJsParaSintaxis(root = ROOT) {
  const lista = [];
  const agregarDir = (relDir, sufijo) => {
    const abs = path.join(root, relDir);
    if (!existsSync(abs)) return;
    for (const nombre of readdirSync(abs)) {
      if (nombre.endsWith(sufijo)) lista.push(path.join(relDir, nombre));
    }
  };
  agregarDir('js', '.js');
  agregarDir(path.join('js', 'phases'), '.js');
  agregarDir(path.join('js', 'experiments'), '.js');
  agregarDir(path.join('scripts', 'apoyo'), '.mjs');
  agregarDir(path.join('scripts', 'tests'), '.test.mjs');
  for (const fijo of [
    'pkg/qca_spacetime_lab.js',
    'scripts/build_wasm.mjs',
    'scripts/test_helpers.mjs',
    'scripts/test_frontend.mjs',
    'scripts/ci_local.mjs',
    'scripts/simular_despliegue.mjs',
    'scripts/pre_push.mjs',
    'scripts/instalar_hooks.mjs',
  ]) {
    if (existsSync(path.join(root, fijo))) lista.push(fijo);
  }
  return lista;
}

/** Construye el plan determinista de comandos locales a ejecutar para el push. */
export function construirPlanPrePush(cambios, opciones = {}) {
  const modo = opciones.modo ?? 'completo';
  if (!MODOS_VALIDOS.includes(modo)) {
    throw new Error(`QCA_PREPUSH_MODO inválido: ${modo} (válidos: ${MODOS_VALIDOS.join(', ')}).`);
  }

  if (modo === 'docker') {
    return [{
      etiqueta: 'Simulación completa en Docker (auditorías + CI Ubuntu 24.04 + GitHub Pages + Chromium E2E)',
      cmd: process.execPath,
      args: ['scripts/simular_despliegue.mjs'],
    }];
  }

  const pasos = [];
  const tieneCargoAudit = opciones.tieneCargoAudit ?? comandoDisponible('cargo-audit');
  const tieneNextest = opciones.tieneNextest ?? comandoDisponible('cargo-nextest', ['nextest', '--version']);
  const tieneWasmPack = opciones.tieneWasmPack ?? comandoDisponible('wasm-pack');
  const pythonBin = opciones.pythonBin !== undefined ? opciones.pythonBin : detectarPythonLocal(ROOT);
  const wasmListo = opciones.wasmListo ?? existsSync(path.join(ROOT, 'pkg', 'qca_spacetime_lab_bg.wasm'));

  if (cambios.rust) {
    if (tieneCargoAudit) {
      pasos.push({
        etiqueta: 'Auditoría de dependencias Rust (cargo audit --deny warnings)',
        cmd: 'cargo',
        args: ['audit', '--deny', 'warnings'],
      });
    }
    pasos.push(
      {
        etiqueta: 'Clippy nativo (--all-targets, -D warnings)',
        cmd: 'cargo',
        args: ['clippy', '--locked', '--all-targets', '--', '-D', 'warnings', '-W', 'clippy::undocumented_unsafe_blocks'],
      },
      {
        etiqueta: 'Clippy nativo sin default-features (-D warnings)',
        cmd: 'cargo',
        args: ['clippy', '--locked', '--no-default-features', '--all-targets', '--', '-D', 'warnings', '-W', 'clippy::undocumented_unsafe_blocks'],
      },
      {
        etiqueta: 'Clippy wasm32 SIMD (-D warnings)',
        cmd: 'cargo',
        args: ['clippy', '--target', 'wasm32-unknown-unknown', '--locked', '--lib', '--', '-D', 'warnings', '-W', 'clippy::undocumented_unsafe_blocks'],
      },
      {
        etiqueta: 'Clippy wasm32 sin default-features (-D warnings)',
        cmd: 'cargo',
        args: ['clippy', '--target', 'wasm32-unknown-unknown', '--locked', '--no-default-features', '--lib', '--', '-D', 'warnings', '-W', 'clippy::undocumented_unsafe_blocks'],
      },
      {
        etiqueta: 'Pruebas unitarias CLI (qsu_cli, [profile.ci-test])',
        cmd: 'cargo',
        args: ['test', '--profile', 'ci-test', '--locked', '--bin', 'qsu_cli'],
      },
      {
        etiqueta: 'Doc-tests Rust (con y sin default-features)',
        cmd: 'cargo',
        args: ['test', '--profile', 'ci-test', '--locked', '--doc'],
      },
      {
        etiqueta: 'Doc-tests Rust (--no-default-features)',
        cmd: 'cargo',
        args: ['test', '--profile', 'ci-test', '--locked', '--no-default-features', '--doc'],
      },
      {
        etiqueta: 'Prueba de humo núcleo (--no-default-features, phase1::t01..t04)',
        cmd: 'cargo',
        args: [
          'test', '--profile', 'ci-test', '--locked', '--no-default-features', '--lib', '--',
          'tests::phase1::t01', 'tests::phase1::t02', 'tests::phase1::t03', 'tests::phase1::t04',
        ],
      },
    );

    if (modo === 'rapido') {
      pasos.push(tieneNextest
        ? {
            etiqueta: 'Suite Rust rápida fases 18–26 (cargo-nextest, [profile.ci-test])',
            cmd: 'cargo-nextest',
            args: [
              'nextest', 'run', '--cargo-profile', 'ci-test', '--locked', '--lib',
              '-E', 'test(/^tests::phase(1[89]|2[0-6])(_[a-z0-9_]+)?::/)',
            ],
          }
        : {
            etiqueta: 'Suite Rust rápida fases 18–26 (cargo test, [profile.ci-test])',
            cmd: 'cargo',
            args: [
              'test', '--profile', 'ci-test', '--locked', '--lib', '--',
              'tests::phase18', 'tests::phase19', 'tests::phase20', 'tests::phase21',
              'tests::phase22', 'tests::phase23', 'tests::phase24', 'tests::phase25', 'tests::phase26',
            ],
          });
    } else {
      pasos.push(tieneNextest
        ? {
            etiqueta: 'Suite Rust completa 308 pruebas (cargo-nextest, [profile.ci-test])',
            cmd: 'cargo-nextest',
            args: ['nextest', 'run', '--cargo-profile', 'ci-test', '--locked', '--lib'],
          }
        : {
            etiqueta: 'Suite Rust completa 308 pruebas (cargo test, [profile.ci-test])',
            cmd: 'cargo',
            args: ['test', '--profile', 'ci-test', '--locked', '--lib'],
          });
    }
  }

  if (cambios.python) {
    if (!pythonBin) {
      throw new Error(
        'Se detectaron cambios en Python/datos, pero no se encontró un entorno Python con numpy/scipy/matplotlib '
        + '(instale requirements-ci.txt en .venv o use QCA_PREPUSH_MODO=docker).',
      );
    }
    pasos.push(
      {
        etiqueta: 'Pruebas unitarias Python y sincronía de metadatos (-O)',
        cmd: pythonBin,
        args: ['-O', 'scripts/test_scripts.py'],
      },
      {
        etiqueta: 'Verificación independiente Vía A (Mlodinow-Brun / Yee-4)',
        cmd: pythonBin,
        args: ['-O', 'scripts/verify_via_a_mlodinow_brun.py'],
      },
      {
        etiqueta: 'Verificación independiente Vía B (conjuntos causales 2D)',
        cmd: pythonBin,
        args: ['-O', 'scripts/verify_via_b_causal_pt.py'],
      },
      {
        etiqueta: 'Verificación independiente Vía C (Schwinger 2 sabores)',
        cmd: pythonBin,
        args: ['-O', 'scripts/verify_via_c_schwinger_exact.py'],
      },
      {
        etiqueta: 'Regenerar figuras de publicación y verificar paridad LaTeX/SVG',
        cmd: pythonBin,
        args: ['-O', 'scripts/generate_publication_assets.py'],
      },
      {
        etiqueta: 'Comprobar sin derivas en tablas_latex.tex y fig_via_*.svg',
        cmd: 'git',
        args: ['diff', '--exit-code', 'figuras_publicacion/tablas_latex.tex', 'figuras_publicacion/fig_via_a.svg', 'figuras_publicacion/fig_via_b.svg', 'figuras_publicacion/fig_via_c.svg'],
      },
    );
  }

  if (cambios.pages) {
    if (cambios.wasmCompilar && tieneWasmPack) {
      pasos.push({
        etiqueta: 'Compilar paquete WASM SIMD128 ([profile.wasm-release] + wasm-opt)',
        cmd: process.execPath,
        args: ['scripts/build_wasm.mjs', '--mode', 'no-install', '--require-wasm-opt'],
      });
    }
    pasos.push({
      etiqueta: 'Comprobación de sintaxis JS/MJS (node --check)',
      cmd: process.execPath,
      args: [
        '-e',
        'const { spawnSync } = require("node:child_process"); for (const f of process.argv.slice(1)) { const r = spawnSync(process.execPath, ["--check", f], { stdio: "inherit" }); if (r.status !== 0) process.exit(r.status || 1); }',
        ...listarArchivosJsParaSintaxis(ROOT),
      ],
    });
    pasos.push({
      etiqueta: 'Pruebas unitarias frontend y regresión WASM (scripts/test_frontend.mjs)',
      cmd: process.execPath,
      args: ['--test', 'scripts/test_frontend.mjs'],
      env: wasmListo || (cambios.wasmCompilar && tieneWasmPack) ? { REQUIRE_WASM: '1' } : {},
    });
  }

  return pasos;
}

function parseArgs(argv) {
  const opts = {
    modo: process.env.QCA_PREPUSH_MODO ?? 'completo',
    todasRamas: process.env.QCA_PREPUSH_TODAS_RAMAS === '1',
    omitir: process.env.QCA_PREPUSH_OMITIR === '1',
    desdeHook: false,
    dryRun: false,
    base: null,
    head: null,
  };
  for (const arg of argv) {
    if (arg === '--dry-run') opts.dryRun = true;
    else if (arg === '--hook') opts.desdeHook = true;
    else if (arg === '--todas-ramas') opts.todasRamas = true;
    else if (arg.startsWith('--modo=')) opts.modo = arg.slice('--modo='.length);
    else if (arg.startsWith('--base=')) opts.base = arg.slice('--base='.length);
    else if (arg.startsWith('--head=')) opts.head = arg.slice('--head='.length);
    else if (arg === '--help' || arg === '-h') {
      console.log(
        'Uso: node scripts/pre_push.mjs [--hook] [--modo=completo|rapido|docker] [--dry-run] [--todas-ramas] [--base=SHA] [--head=SHA]\n'
        + 'Invocado automáticamente por `.githooks/pre-push` al hacer `git push`.',
      );
      process.exit(0);
    }
  }
  return opts;
}

function leerStdinHook() {
  if (process.stdin.isTTY) return '';
  try {
    return readFileSync(0, 'utf8');
  } catch {
    return '';
  }
}

function ejecutarPrePush(argv) {
  const opts = parseArgs(argv);
  if (opts.omitir) {
    console.log('[pre-push] Omitido explícitamente por QCA_PREPUSH_OMITIR=1.');
    return;
  }

  let entradas = [];
  if (opts.base || opts.head) {
    entradas = [{
      localRef: 'refs/heads/main',
      localSha: opts.head ?? 'HEAD',
      remoteRef: 'refs/heads/main',
      remoteSha: opts.base ?? SHA_CERO,
      esBorrado: false,
      esMain: true,
    }];
  } else if (opts.desdeHook) {
    entradas = parsearLineasPrePush(leerStdinHook());
  }

  if (entradas.length === 0 && !opts.desdeHook) {
    // Invocación manual directa sin --hook: evaluar HEAD contra HEAD~1 como simulación hacia main.
    const prev = spawnSync('git', ['rev-parse', 'HEAD~1'], { cwd: ROOT, encoding: 'utf8' });
    const head = spawnSync('git', ['rev-parse', 'HEAD'], { cwd: ROOT, encoding: 'utf8' });
    entradas = [{
      localRef: 'refs/heads/main',
      localSha: head.status === 0 ? head.stdout.trim() : 'HEAD',
      remoteRef: 'refs/heads/main',
      remoteSha: prev.status === 0 ? prev.stdout.trim() : SHA_CERO,
      esBorrado: false,
      esMain: true,
    }];
  }

  const relevantes = entradas.filter((e) => !e.esBorrado && (opts.todasRamas || e.esMain));
  if (relevantes.length === 0) {
    console.log('[pre-push] Ninguna rama de despliegue (`main`) afectada; push permitido sin bloqueo.');
    return;
  }

  const archivos = obtenerArchivosModificados(relevantes);
  const cambios = clasificarCambiosLocales(archivos);
  console.log(
    `[pre-push] Detectado push hacia main (${archivos.length} archivos modificados) -> `
    + `modo=${opts.modo} | rust=${cambios.rust} python=${cambios.python} pages=${cambios.pages} ciInfra=${cambios.ciInfra}`,
  );

  const pasos = construirPlanPrePush(cambios, { modo: opts.modo });
  if (pasos.length === 0) {
    console.log('[pre-push] Solo se modificaron archivos sin impacto en CI; push permitido.');
    return;
  }

  if (opts.dryRun) {
    console.log(`[pre-push] --dry-run (${pasos.length} pasos planificados):`);
    for (const [idx, p] of pasos.entries()) {
      console.log(`  ${idx + 1}. ${p.etiqueta}`);
      console.log(`     $ ${p.cmd} ${p.args.join(' ')}`);
    }
    return;
  }

  const inicio = Date.now();
  for (const [idx, p] of pasos.entries()) {
    const t0 = Date.now();
    console.log(`\n[pre-push ${idx + 1}/${pasos.length}] ${p.etiqueta}`);
    ejecutarComando(p.cmd, p.args, { env: p.env });
    const seg = Math.round((Date.now() - t0) / 1000);
    console.log(`[pre-push ${idx + 1}/${pasos.length}] OK (${seg} s)`);
  }

  const totalSeg = Math.round((Date.now() - inicio) / 1000);
  console.log(`\n[pre-push] Todas las verificaciones locales aprobaron sin errores ni advertencias (${totalSeg} s). Procediendo con git push.`);
}

function isDirectEntry() {
  if (!process.argv[1]) return false;
  return import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
}

if (isDirectEntry()) {
  try {
    ejecutarPrePush(process.argv.slice(2));
  } catch (err) {
    console.error(`\n[pre-push] BLOQUEADO: ${err instanceof Error ? err.message : String(err)}`);
    console.error('[pre-push] Corrija los errores/advertencias antes de subir a main (o use `git push --no-verify` si es imprescindible).');
    process.exitCode = 1;
  }
}
