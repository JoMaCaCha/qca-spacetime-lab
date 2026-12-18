#!/usr/bin/env node
// ---------------------------------------------------------------------------
// Integración continua local (`.github/workflows/ci.yml`) en Docker Linux:
//   - Lee directamente `.github/workflows/ci.yml` (sin duplicar comandos).
//   - Audita los workflows y Dockerfiles con `actionlint`, `zizmor`,
//     `hadolint` y `docker compose config`.
//   - Ejecuta los trabajos (`detect-changes`, `rust-build-and-lint`,
//     `rust-tests` particionado por matriz con `cargo-nextest`, `msrv-check`,
//     `python-independent-verification`, `wasm-build-and-pages`) en el
//     ejecutor `ubuntu:24.04` sin privilegios (`runner`) con los límites de
//     CPU/RAM de GitHub Actions y sobre el árbol de trabajo actual.
//   - Reproduce `actions/upload-artifact`, `actions/download-artifact` y
//     `actions/upload-pages-artifact` con GNU `tar --dereference
//     --hard-dereference` verificando el límite de 1 GiB y cero enlaces
//     simbólicos residuales.
//
// Uso:
//   node scripts/ci_local.mjs                        # auditorías + todos los trabajos CI
//   node scripts/ci_local.mjs --rapido               # suite Rust rápida (fases 18–26 en 1 shard)
//   node scripts/ci_local.mjs --secuencial           # ejecuta shards de matriz uno por uno
//   node scripts/ci_local.mjs rust-tests msrv-check  # solo trabajos concretos
//   node scripts/ci_local.mjs --solo-cambios         # filtra cambios HEAD~1..HEAD como push incremental
//   node scripts/ci_local.mjs --perfil=privado       # 2 vCPU / 8 GB (por omisión: publico, 4 vCPU)
//   node scripts/ci_local.mjs --sin-auditoria        # omite actionlint/zizmor/hadolint
// ---------------------------------------------------------------------------

import { appendFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  IMAGENES_FIJAS,
  ROOT,
  VOLUMEN_ARTEFACTO,
  VOLUMEN_CARGO_HOME,
  VOLUMEN_CI_ARTEFACTOS,
  VOLUMEN_ESTADO,
  VOLUMEN_FUENTE,
  VOLUMEN_PIP_CACHE,
  VOLUMEN_TRABAJO,
  asegurarVolumen,
  cargarFlujoYaml,
  construirEjecutor,
  copiarVolumen,
  docker,
  enEjecutor,
  enEjecutorAsync,
  evaluarCondicionIf,
  expandirExpresiones,
  exportarArbol,
  extraerVersionesRepositorio,
  prepararEstadoTrabajo,
  recursosEjecutor,
  recursosPorShard,
  resolverMatriz,
  shaActual,
  shaAnterior,
  verificarDockerActivo,
  volumenCacheTarget,
} from './apoyo/ejecutor.mjs';

export const REGISTRO_CI = path.join(tmpdir(), 'qca-ci-local.log');
const TRABAJOS_CI = [
  'detect-changes',
  'rust-build-and-lint',
  'rust-tests',
  'msrv-check',
  'python-independent-verification',
  'wasm-build-and-pages',
];
const LIMITE_PAGES_BYTES = 1024 * 1024 * 1024; // 1 GiB límite oficial de GitHub Pages

function ejecutarPaso(nombre, fn, registro = REGISTRO_CI) {
  const inicio = Date.now();
  process.stdout.write(`  ${nombre} … `);
  const r = fn();
  appendFileSync(registro, `\n== ${nombre}\n${r.salida ?? ''}\n`);
  const seg = Math.round((Date.now() - inicio) / 1000);
  if (r.codigo !== 0) {
    console.log(`falló (${seg} s)\n`);
    const cola = String(r.salida ?? '').trim().split('\n').slice(-60).join('\n');
    console.error(cola);
    console.error(`\nRegistro completo: ${registro}`);
    throw new Error(`Paso fallido: ${nombre}`);
  }
  console.log(`bien (${seg} s)`);
  return r;
}

/** Ejecuta las auditorías estáticas de workflows, Dependabot, Dockerfile y Compose. */
export function ejecutarAuditoriasEstaticas(registro = REGISTRO_CI) {
  console.log('\n== auditoría estática (actionlint, zizmor, hadolint, compose)');

  ejecutarPaso(
    'actionlint (.github/workflows/ci.yml + shellcheck)',
    () => docker([
      'run',
      '--rm',
      '-v',
      `${VOLUMEN_FUENTE}:/repo:ro`,
      '-w',
      '/repo',
      IMAGENES_FIJAS.actionlint,
    ]),
    registro,
  );

  ejecutarPaso(
    'zizmor (seguridad de .github/ en modo offline)',
    () => docker([
      'run',
      '--rm',
      '-v',
      `${VOLUMEN_FUENTE}:/repo:ro`,
      '-w',
      '/repo',
      IMAGENES_FIJAS.zizmor,
      '--offline',
      '.github/',
    ]),
    registro,
  );

  ejecutarPaso(
    'hadolint (docker/ejecutor/Dockerfile y docker/e2e/Dockerfile)',
    () => docker([
      'run',
      '--rm',
      '-v',
      `${VOLUMEN_FUENTE}:/repo:ro`,
      IMAGENES_FIJAS.hadolint,
      'hadolint',
      '/repo/docker/ejecutor/Dockerfile',
      '/repo/docker/e2e/Dockerfile',
    ]),
    registro,
  );

  ejecutarPaso(
    'docker compose config (compose.simulacion.yaml sin advertencias)',
    () => {
      const r = docker(['compose', '-f', 'compose.simulacion.yaml', 'config', '--quiet']);
      if (r.codigo === 0 && r.salida.trim().length > 0) {
        return { codigo: 1, salida: `docker compose emitió advertencias:\n${r.salida}` };
      }
      return r;
    },
    registro,
  );
}

function resolverEnvPaso(flujo, trabajo, paso, contexto) {
  const bruto = { ...(flujo.env ?? {}), ...(trabajo.env ?? {}), ...(paso.env ?? {}) };
  const resuelto = {};
  for (const [k, v] of Object.entries(bruto)) {
    resuelto[k] = expandirExpresiones(v, contexto);
  }
  return resuelto;
}

function ejecutarAccionUses(paso, opciones) {
  const {
    imagenEjecutor,
    trabajoId,
    volumenTrabajo = VOLUMEN_TRABAJO,
    volumenEstado = VOLUMEN_ESTADO,
    volumenes,
    recursos,
    contexto,
    versiones,
    asincrono = false,
  } = opciones;
  const correr = asincrono ? enEjecutorAsync : enEjecutor;
  const uses = String(paso.uses);
  const w = paso.with ?? {};
  const optsBase = { estado: volumenEstado, volumenes, recursos };

  if (uses.startsWith('actions/checkout@')) {
    return correr(imagenEjecutor, volumenTrabajo, 'test -d .git && git rev-parse --is-inside-work-tree >/dev/null', optsBase);
  }

  if (uses.startsWith('dtolnay/rust-toolchain@')) {
    const tc = w.toolchain ? expandirExpresiones(w.toolchain, contexto) : versiones.rustToolchain;
    const targets = w.targets ? expandirExpresiones(w.targets, contexto) : 'wasm32-unknown-unknown';
    const script = [
      `RUSTUP_TOOLCHAIN="${tc}" rustc --version`,
      `rustup target list --installed --toolchain "${tc}" | TARGET="${targets}" awk '$0 == ENVIRON["TARGET"] { ok=1 } END { exit(ok ? 0 : 1) }'`,
    ].join('\n');
    return correr(imagenEjecutor, volumenTrabajo, script, optsBase);
  }

  if (uses.startsWith('Swatinem/rust-cache@')) {
    return correr(
      imagenEjecutor,
      volumenTrabajo,
      'test -w "$CARGO_HOME" && test -w /trabajo/target && echo "rust-cache activo ($CARGO_HOME)"',
      { ...optsBase, variables: { CARGO_HOME: '/cache/cargo' } },
    );
  }

  if (uses.startsWith('taiki-e/install-action@')) {
    const rawTool = expandirExpresiones(w.tool ?? '', contexto);
    const herramientas = rawTool.split(',').map((t) => t.trim()).filter(Boolean);
    if (herramientas.length === 0) {
      throw new Error(`taiki-e/install-action sin herramienta declarada en ${trabajoId}`);
    }
    const verificaciones = herramientas.map((spec) => {
      const [nombre, ver] = spec.split('@');
      if (!ver) throw new Error(`Herramienta sin versión fijada en install-action: ${spec}`);
      if (nombre === 'cargo-audit') {
        return `cargo-audit --version | VER="${ver}" awk 'index($0, ENVIRON["VER"]) > 0 { ok=1 } END { exit(ok ? 0 : 1) }'`;
      }
      if (nombre === 'cargo-nextest') {
        return `cargo-nextest nextest --version | VER="${ver}" awk 'index($0, ENVIRON["VER"]) > 0 { ok=1 } END { exit(ok ? 0 : 1) }'`;
      }
      if (nombre === 'wasm-pack') {
        return `wasm-pack --version | VER="${ver}" awk 'index($0, ENVIRON["VER"]) > 0 { ok=1 } END { exit(ok ? 0 : 1) }'`;
      }
      if (nombre === 'wasm-bindgen-cli') {
        return `wasm-bindgen --version | VER="${ver}" awk 'index($0, ENVIRON["VER"]) > 0 { ok=1 } END { exit(ok ? 0 : 1) }'`;
      }
      throw new Error(`Herramienta no soportada en taiki-e/install-action: ${spec}`);
    });
    return correr(imagenEjecutor, volumenTrabajo, verificaciones.join('\n'), optsBase);
  }

  if (uses.startsWith('actions/upload-artifact@')) {
    const nombreArt = expandirExpresiones(w.name ?? '', contexto).trim();
    const rutaArt = expandirExpresiones(w.path ?? '', contexto).trim();
    if (!nombreArt || !rutaArt) {
      throw new Error(`actions/upload-artifact requiere name y path en ${trabajoId}`);
    }
    if (!/^[A-Za-z0-9._-]+$/.test(nombreArt)) {
      throw new Error(`Nombre de artefacto inválido en upload-artifact: ${nombreArt}`);
    }
    asegurarVolumen(VOLUMEN_CI_ARTEFACTOS);
    const script = [
      `test -e "${rutaArt}"`,
      `rm -rf "/ci-artefactos/${nombreArt}"`,
      `mkdir -p "/ci-artefactos/${nombreArt}"`,
      `cp -a "${rutaArt}" "/ci-artefactos/${nombreArt}/"`,
      `ls -lh "/ci-artefactos/${nombreArt}"`,
    ].join('\n');
    return correr(imagenEjecutor, volumenTrabajo, script, {
      ...optsBase,
      volumenes: [...volumenes, `${VOLUMEN_CI_ARTEFACTOS}:/ci-artefactos`],
    });
  }

  if (uses.startsWith('actions/download-artifact@')) {
    const nombreArt = expandirExpresiones(w.name ?? '', contexto).trim();
    const destino = expandirExpresiones(w.path ?? '.', contexto).trim() || '.';
    if (!nombreArt) {
      throw new Error(`actions/download-artifact requiere name en ${trabajoId}`);
    }
    if (!/^[A-Za-z0-9._-]+$/.test(nombreArt)) {
      throw new Error(`Nombre de artefacto inválido en download-artifact: ${nombreArt}`);
    }
    const script = [
      `test -d "/ci-artefactos/${nombreArt}"`,
      `mkdir -p "${destino}"`,
      `cp -a "/ci-artefactos/${nombreArt}/." "${destino}/"`,
      `ls -lh "${destino}"`,
    ].join('\n');
    return correr(imagenEjecutor, volumenTrabajo, script, {
      ...optsBase,
      volumenes: [...volumenes, `${VOLUMEN_CI_ARTEFACTOS}:/ci-artefactos:ro`],
    });
  }

  if (uses.startsWith('actions/setup-python@')) {
    const pyVer = expandirExpresiones(w['python-version'] ?? versiones.pythonVersion, contexto);
    const script = [
      `python3 --version | PYVER="Python ${pyVer}." awk 'index($0, ENVIRON["PYVER"]) > 0 { ok=1 } END { exit(ok ? 0 : 1) }'`,
      'python3 -m venv /estado/venv',
      'echo "/estado/venv/bin" >> "$GITHUB_PATH"',
      '/estado/venv/bin/python --version',
    ].join('\n');
    return correr(imagenEjecutor, volumenTrabajo, script, optsBase);
  }

  if (uses.startsWith('pypa/gh-action-pip-audit@')) {
    const inputs = String(w.inputs ?? '')
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (inputs.length === 0) {
      throw new Error('pypa/gh-action-pip-audit sin archivos en `with.inputs`.');
    }
    const flags = [];
    if (w['no-deps'] === true || String(w['no-deps']) === 'true') flags.push('--no-deps');
    if (w['require-hashes'] === true || String(w['require-hashes']) === 'true') flags.push('--require-hashes');
    const reqArgs = inputs.map((f) => `-r "${f}"`).join(' ');
    return correr(
      imagenEjecutor,
      volumenTrabajo,
      `/opt/pip-audit-venv/bin/pip-audit ${flags.join(' ')} ${reqArgs}`,
      optsBase,
    );
  }

  if (uses.startsWith('actions/setup-node@')) {
    const nodeVer = expandirExpresiones(w['node-version'] ?? versiones.nodeMajor, contexto);
    return correr(
      imagenEjecutor,
      volumenTrabajo,
      `VER="$(node --version)" && echo "$VER" && case "$VER" in v${nodeVer}.*) ;; *) exit 1 ;; esac`,
      optsBase,
    );
  }

  if (uses.startsWith('actions/upload-pages-artifact@')) {
    const dirSitio = expandirExpresiones(w.path ?? '_site', contexto);
    docker(['volume', 'rm', '-f', VOLUMEN_ARTEFACTO]);
    asegurarVolumen(VOLUMEN_ARTEFACTO);
    const script = [
      `test -d "${dirSitio}"`,
      `test -f "${dirSitio}/index.html"`,
      `tar --dereference --hard-dereference --directory "${dirSitio}" -czf /artefacto/github-pages.tar.gz .`,
      'if tar -tzvf /artefacto/github-pages.tar.gz | awk \'/^l/ { found=1 } END { exit(found ? 0 : 1) }\'; then',
      '  echo "ERROR: El artefacto Pages contiene enlaces simbólicos sin resolver." >&2',
      '  exit 1',
      'fi',
      `python3 -O - "${dirSitio}" /artefacto/github-pages.tar.gz /artefacto/manifest.json ${LIMITE_PAGES_BYTES} <<'PY'`,
      'import hashlib, json, os, pathlib, sys',
      'site_dir, tar_path, out_path, limit = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])',
      'files = sorted(str(p.relative_to(site_dir)).replace("\\\\", "/") for p in site_dir.rglob("*") if p.is_file())',
      'raw_bytes = sum((site_dir / f).stat().st_size for f in files)',
      'tar_bytes = tar_path.stat().st_size',
      'if raw_bytes >= limit or tar_bytes >= limit:',
      '    raise SystemExit(f"Artefacto Pages supera el límite de 1 GiB: raw={raw_bytes}, tar={tar_bytes}")',
      'sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()',
      'manifest = {"file_count": len(files), "raw_bytes": raw_bytes, "tar_bytes": tar_bytes, "sha256": sha, "files": files}',
      'out_path.write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")',
      'print(f"Artefacto Pages empaquetado: {len(files)} archivos, {raw_bytes/1024:.1f} KiB sin comprimir, {tar_bytes/1024:.1f} KiB .tar.gz, sha256={sha[:12]}")',
      'PY',
    ].join('\n');
    return correr(imagenEjecutor, volumenTrabajo, script, {
      ...optsBase,
      volumenes: [...volumenes, `${VOLUMEN_ARTEFACTO}:/artefacto`],
    });
  }

  throw new Error(`Paso «${paso.name ?? uses}» usa ${uses}, que este ejecutor local no reproduce: agréguelo a scripts/ci_local.mjs.`);
}

function volumenesCacheTrabajo(trabajoId) {
  const comunes = [
    `${VOLUMEN_CARGO_HOME}:/cache/cargo`,
    `${VOLUMEN_PIP_CACHE}:/cache/pip`,
  ];
  asegurarVolumen(VOLUMEN_CARGO_HOME);
  asegurarVolumen(VOLUMEN_PIP_CACHE);

  if (trabajoId === 'rust-build-and-lint') {
    const v = volumenCacheTarget('target-rust', ['Cargo.lock', 'rust-toolchain.toml']);
    asegurarVolumen(v);
    return [...comunes, `${v}:/trabajo/target`];
  }
  if (trabajoId === 'msrv-check') {
    const v = volumenCacheTarget('target-msrv', ['Cargo.lock', 'Cargo.toml']);
    asegurarVolumen(v);
    return [...comunes, `${v}:/trabajo/target`];
  }
  if (trabajoId === 'wasm-build-and-pages') {
    const v = volumenCacheTarget('target-wasm', ['Cargo.lock', 'rust-toolchain.toml', '.cargo/config.toml']);
    asegurarVolumen(v);
    return [...comunes, `${v}:/trabajo/target`];
  }
  return comunes;
}

/** Ejecuta una instancia concreta (o shard de matriz) de un trabajo CI. */
async function ejecutarInstanciaTrabajo(params) {
  const {
    flujo,
    trabajoId,
    trabajo,
    contextoInstancia,
    volumenTrabajo,
    volumenEstado,
    volumenes,
    recursos,
    imagenEjecutor,
    versiones,
    githubCtx,
    registro,
    asincrono,
    etiquetaPrefijo = '',
  } = params;

  const usaToolchainRust = (trabajo.steps ?? []).some((s) => String(s.uses ?? '').startsWith('dtolnay/rust-toolchain@'));
  // En trabajos sin `dtolnay/rust-toolchain` (p. ej. shards de `rust-tests`), omitir `/opt/cargo/bin`
  // de PATH demuestra que corren con cero dependencia de rustc/cargo, igual que el runner Ubuntu limpio.
  const pathSinCargo = usaToolchainRust ? {} : { PATH: '/home/runner/.local/bin:/usr/local/node/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin' };
  const logLocal = [];

  for (const paso of trabajo.steps) {
    const nombreBruto = paso.name ?? paso.uses ?? String(paso.run ?? '').split('\n')[0];
    const nombre = expandirExpresiones(nombreBruto, contextoInstancia);
    if (paso.if !== undefined && !evaluarCondicionIf(paso.if, contextoInstancia)) {
      if (!asincrono) console.log(`  ${etiquetaPrefijo}${nombre} … omitido`);
      continue;
    }

    const inicio = Date.now();
    if (!asincrono) process.stdout.write(`  ${etiquetaPrefijo}${nombre} … `);

    let res;
    if (paso.uses) {
      res = await ejecutarAccionUses(paso, {
        imagenEjecutor,
        trabajoId,
        volumenTrabajo,
        volumenEstado,
        volumenes,
        recursos,
        contexto: contextoInstancia,
        versiones,
        asincrono,
      });
    } else if (paso.run) {
      const variables = resolverEnvPaso(flujo, trabajo, paso, contextoInstancia);
      const comando = expandirExpresiones(paso.run, contextoInstancia);
      const correr = asincrono ? enEjecutorAsync : enEjecutor;
      res = await correr(imagenEjecutor, volumenTrabajo, comando, {
        estado: volumenEstado,
        stepId: paso.id ?? null,
        variables: {
          ...pathSinCargo,
          ...variables,
          CARGO_HOME: '/cache/cargo',
          PIP_CACHE_DIR: '/cache/pip',
          GITHUB_REF: githubCtx.ref,
          GITHUB_SHA: githubCtx.sha,
          GITHUB_EVENT_NAME: githubCtx.event_name,
          GITHUB_WORKFLOW: githubCtx.workflow,
        },
        volumenes,
        recursos,
      });
    } else {
      throw new Error(`Paso inválido en ${trabajoId}: ${nombre} (ni 'uses' ni 'run').`);
    }

    const seg = Math.round((Date.now() - inicio) / 1000);
    const bloqueLog = `\n== ${etiquetaPrefijo}${nombre}\n${res.salida ?? ''}\n`;
    if (asincrono) {
      logLocal.push(bloqueLog);
    } else {
      appendFileSync(registro, bloqueLog);
    }

    if (res.codigo !== 0) {
      if (asincrono) {
        appendFileSync(registro, logLocal.join(''));
        console.error(`  ${etiquetaPrefijo}${nombre} … falló (${seg} s)`);
      } else {
        console.log(`falló (${seg} s)\n`);
      }
      const cola = String(res.salida ?? '').trim().split('\n').slice(-60).join('\n');
      console.error(cola);
      console.error(`\nRegistro completo: ${registro}`);
      throw new Error(`Paso fallido: ${etiquetaPrefijo}${nombre}`);
    }

    if (!asincrono) console.log(`bien (${seg} s)`);
    if (paso.id) {
      contextoInstancia.steps[paso.id] = { outputs: res.outputs ?? {} };
    }
  }

  if (asincrono && logLocal.length > 0) {
    appendFileSync(registro, logLocal.join(''));
  }
}

/**
 * Ejecuta los trabajos de integración continua de `.github/workflows/ci.yml`
 * y devuelve el diccionario `needs` con resultados y salidas reales.
 */
export async function ejecutarCiLocal(opciones = {}) {
  const {
    trabajosPedidos = null,
    rapido = false,
    secuencial = false,
    soloCambios = false,
    sinAuditoria = false,
    perfil = 'publico',
    registro = REGISTRO_CI,
    yaExportado = false,
    imagenEjecutorExterna = null,
    shaExportado = null,
  } = opciones;

  const host = verificarDockerActivo();
  const recursos = recursosEjecutor(perfil, host);
  const versiones = extraerVersionesRepositorio(ROOT);
  const imagenEjecutor = imagenEjecutorExterna ?? construirEjecutor(versiones, true);
  const flujo = cargarFlujoYaml('.github/workflows/ci.yml', imagenEjecutor);

  docker(['volume', 'rm', '-f', VOLUMEN_CI_ARTEFACTOS]);

  let headSha = shaExportado ?? shaActual();
  if (!yaExportado) {
    writeFileSync(registro, '');
    console.log(
      `Integración continua local (Ubuntu 24.04): Rust ${versiones.rustToolchain} (MSRV ${versiones.rustMsrv}), `
      + `nextest ${versiones.cargoNextest}, Python ${versiones.pythonVersion}, Node ${versiones.nodeMajor}, `
      + `perfil ${recursos.perfil} (${recursos.cpus} vCPU, ${recursos.memoriaGb} GB).`,
    );
    const exp = exportarArbol(VOLUMEN_FUENTE, imagenEjecutor);
    headSha = exp.sha;
    console.log(`Árbol de trabajo exportado a volumen Linux: ${exp.archivos} archivos + .git (snapshot ${headSha.slice(0, 12)}).`);
  }

  if (!sinAuditoria) {
    ejecutarAuditoriasEstaticas(registro);
  }

  const beforeSha = soloCambios ? shaAnterior() : '0000000000000000000000000000000000000000';
  const evento = 'push';
  const githubCtx = {
    workflow: flujo.name ?? 'ci',
    ref: 'refs/heads/main',
    event_name: evento,
    sha: headSha,
    event: {
      before: beforeSha,
      pull_request: {
        base: { sha: '' },
        head: { sha: '' },
      },
    },
  };
  const inputsCtx = { full_test_suite: !rapido };
  const needs = {};

  let trabajosAEjecutar;
  if (trabajosPedidos && trabajosPedidos.length > 0) {
    const pedidos = new Set(['detect-changes', ...trabajosPedidos]);
    if (pedidos.has('rust-tests')) pedidos.add('rust-build-and-lint');
    for (const t of pedidos) {
      if (!TRABAJOS_CI.includes(t)) {
        throw new Error(`Trabajo CI desconocido: ${t} (válidos: ${TRABAJOS_CI.join(', ')})`);
      }
    }
    trabajosAEjecutar = TRABAJOS_CI.filter((t) => pedidos.has(t));
  } else {
    trabajosAEjecutar = TRABAJOS_CI;
  }

  for (const trabajoId of trabajosAEjecutar) {
    const trabajo = flujo.jobs[trabajoId];
    if (!trabajo) {
      throw new Error(`El trabajo '${trabajoId}' no existe en .github/workflows/ci.yml.`);
    }

    const contextoBase = {
      github: githubCtx,
      inputs: inputsCtx,
      needs,
      steps: {},
      matrix: {},
    };

    if (trabajo.if !== undefined && !evaluarCondicionIf(trabajo.if, contextoBase)) {
      console.log(`\n== ${trabajoId} (omitido por condición if)`);
      needs[trabajoId] = { result: 'skipped', outputs: {} };
      continue;
    }

    const combinaciones = resolverMatriz(trabajo.strategy, contextoBase);
    const esMatriz = Boolean(trabajo.strategy?.matrix) && combinaciones.length > 1;
    const maxParalelo = secuencial ? 1 : Math.max(1, Math.floor(host.ncpu / recursos.cpus));
    const concurrencia = esMatriz ? Math.min(combinaciones.length, maxParalelo) : 1;

    if (concurrencia > 1) {
      console.log(
        `\n== ${trabajoId} — ${combinaciones.length} shards en paralelo `
        + `(${concurrencia} contenedores × ${recursos.cpus} vCPU cada uno)`,
      );
      const tMatriz = Date.now();
      const cola = combinaciones.map((mat, idx) => ({ mat, idx }));
      const errores = [];

      const trabajador = async () => {
        while (cola.length > 0) {
          const item = cola.shift();
          if (!item) break;
          const { mat, idx } = item;
          const suf = `s${idx + 1}`;
          const volTrab = `${VOLUMEN_TRABAJO}-${suf}`;
          const volEst = `${VOLUMEN_ESTADO}-${suf}`;
          const recShard = recursosPorShard(recursos, idx, concurrencia, host);
          const ctxShard = {
            github: githubCtx,
            inputs: inputsCtx,
            needs,
            steps: {},
            matrix: mat,
          };
          const etiqueta = `[shard ${mat.shard ?? (idx + 1)}/${combinaciones.length} @ cpus ${recShard.cpuset}] `;
          const tShard = Date.now();
          console.log(`  ${etiqueta}iniciado`);
          try {
            copiarVolumen(VOLUMEN_FUENTE, volTrab);
            prepararEstadoTrabajo(volEst);
            await ejecutarInstanciaTrabajo({
              flujo,
              trabajoId,
              trabajo,
              contextoInstancia: ctxShard,
              volumenTrabajo: volTrab,
              volumenEstado: volEst,
              volumenes: volumenesCacheTrabajo(trabajoId),
              recursos: recShard,
              imagenEjecutor,
              versiones,
              githubCtx,
              registro,
              asincrono: true,
              etiquetaPrefijo: etiqueta,
            });
            const segShard = Math.round((Date.now() - tShard) / 1000);
            console.log(`  ${etiqueta}bien (${segShard} s)`);
          } catch (err) {
            errores.push(err);
          } finally {
            docker(['volume', 'rm', '-f', volTrab, volEst]);
          }
        }
      };

      await Promise.all(Array.from({ length: concurrencia }, () => trabajador()));
      if (errores.length > 0) {
        throw errores[0];
      }
      const segTotal = Math.round((Date.now() - tMatriz) / 1000);
      console.log(`  ${trabajoId}: los ${combinaciones.length} shards aprobaron en paralelo (${segTotal} s de reloj).`);
      needs[trabajoId] = { result: 'success', outputs: {} };
      continue;
    }

    for (const mat of combinaciones) {
      const contextoInstancia = {
        github: githubCtx,
        inputs: inputsCtx,
        needs,
        steps: {},
        matrix: mat,
      };
      const titulo = trabajo.name ? expandirExpresiones(trabajo.name, contextoInstancia) : '';
      console.log(`\n== ${trabajoId}${titulo ? ` — ${titulo}` : ''}`);
      copiarVolumen(VOLUMEN_FUENTE, VOLUMEN_TRABAJO);
      prepararEstadoTrabajo(VOLUMEN_ESTADO);
      const volumenes = volumenesCacheTrabajo(trabajoId);

      await ejecutarInstanciaTrabajo({
        flujo,
        trabajoId,
        trabajo,
        contextoInstancia,
        volumenTrabajo: VOLUMEN_TRABAJO,
        volumenEstado: VOLUMEN_ESTADO,
        volumenes,
        recursos,
        imagenEjecutor,
        versiones,
        githubCtx,
        registro,
        asincrono: false,
      });

      const salidasTrabajo = {};
      for (const [k, expr] of Object.entries(trabajo.outputs ?? {})) {
        salidasTrabajo[k] = expandirExpresiones(expr, contextoInstancia);
      }

      // En modo `--rapido`, mantiene despliegue completo de Pages pero usa la suite Rust rápida (fases 18–26 en 1 shard).
      if (trabajoId === 'detect-changes' && rapido) {
        salidasTrabajo.full_rust = 'false';
        salidasTrabajo.rust_shards = '[1]';
        console.log('    (--rapido activo: rust-tests ejecutará la suite rápida de fases 18–26 en 1 shard)');
      }

      needs[trabajoId] = { result: 'success', outputs: salidasTrabajo };
    }
  }

  return { flujo, needs, githubCtx, inputsCtx, imagenEjecutor, versiones, recursos };
}

function parseArgs(argv) {
  const trabajos = [];
  let rapido = false;
  let secuencial = false;
  let soloCambios = false;
  let sinAuditoria = false;
  let perfil = 'publico';

  for (const arg of argv) {
    if (arg === '--rapido') rapido = true;
    else if (arg === '--secuencial') secuencial = true;
    else if (arg === '--solo-cambios') soloCambios = true;
    else if (arg === '--sin-auditoria') sinAuditoria = true;
    else if (arg.startsWith('--perfil=')) perfil = arg.slice('--perfil='.length);
    else if (arg === '--help' || arg === '-h') {
      console.log(
        'Uso: node scripts/ci_local.mjs [trabajos...] [--rapido] [--secuencial] [--solo-cambios] [--sin-auditoria] [--perfil=publico|privado]\n'
        + `Trabajos disponibles: ${TRABAJOS_CI.join(', ')}`,
      );
      process.exit(0);
    } else if (arg.startsWith('--')) {
      throw new Error(`Opción desconocida: ${arg}`);
    } else {
      trabajos.push(arg);
    }
  }
  return { trabajos, rapido, secuencial, soloCambios, sinAuditoria, perfil };
}

function isDirectEntry() {
  if (!process.argv[1]) return false;
  return import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
}

if (isDirectEntry()) {
  const inicio = Date.now();
  try {
    const opts = parseArgs(process.argv.slice(2));
    await ejecutarCiLocal({
      trabajosPedidos: opts.trabajos,
      rapido: opts.rapido,
      secuencial: opts.secuencial,
      soloCambios: opts.soloCambios,
      sinAuditoria: opts.sinAuditoria,
      perfil: opts.perfil,
    });
    const mins = ((Date.now() - inicio) / 60_000).toFixed(1);
    console.log(`\nIntegración continua local: bien (${mins} min). Registro: ${REGISTRO_CI}`);
  } catch (err) {
    console.error(`\nERROR: ${err instanceof Error ? err.message : String(err)}`);
    process.exitCode = 1;
  } finally {
    // Limpia los volúmenes efímeros de ejecución, preservando las cachés de Cargo y pip.
    docker(['volume', 'rm', '-f', VOLUMEN_FUENTE, VOLUMEN_TRABAJO, VOLUMEN_ESTADO, VOLUMEN_CI_ARTEFACTOS]);
  }
}
