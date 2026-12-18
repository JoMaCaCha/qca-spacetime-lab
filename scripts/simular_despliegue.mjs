#!/usr/bin/env node
// ---------------------------------------------------------------------------
// Simulación completa local del despliegue a GitHub (GitHub Actions + GitHub
// Pages) usando Docker, inspirada y mejorada respecto a `sigue_tu_plan` y
// `social_network_listener_js`.
//
// Fases que ejecuta:
//   0. Auditoría estática de CI y Docker (`actionlint` + `shellcheck`,
//      `zizmor`, `hadolint` y `docker compose config`).
//   1. Integración continua fiel a `.github/workflows/ci.yml` en contenedor
//      Linux `ubuntu:24.04` (`scripts/ci_local.mjs`):
//      `detect-changes`, `rust-tests`, `msrv-check`,
//      `python-independent-verification`, `wasm-build-and-pages` y
//      empaquetado `actions/upload-pages-artifact` (tar con `--dereference`,
//      límite 1 GiB y cero enlaces simbólicos).
//   2. Simulación de `deploy-pages`: evalúa la condición `if:` exacta del
//      trabajo `deploy-pages`, verifica `permissions` y `environment`, y
//      desempaqueta ÚNICAMENTE `github-pages.tar.gz` en el volumen aislado
//      `qca-sim-sitio` verificando la lista de archivos y ausencia de fugas.
//   3. Arranque del emulador endurecido de GitHub Pages (`compose.simulacion.yaml`,
//      `nginxinc/nginx-unprivileged`, `read_only`, `cap_drop: ALL`,
//      `no-new-privileges`) sirviendo el sitio bajo el subdirectorio real
//      `/qca-spacetime-lab/`, esperando su `healthcheck`.
//   4. Pruebas de humo HTTP y contrato de GitHub Pages (redirección 301 de
//      barra final, tipos MIME `application/wasm`/`javascript`/`svg+xml`,
//      CSP `<meta>`, cabecera mágica WASM `\0asm`, y aislamiento 404 en `/`
//      y archivos fuente no publicados).
//   5. Pruebas E2E en navegador Chromium real dentro de Docker (Playwright)
//      sobre `http://paginas:8080/qca-spacetime-lab/`: arranque WASM SIMD128,
//      renderizado en lienzo, cambio bilingüe ES/EN, ejecución en Web Worker,
//      cero errores/advertencias de consola y cero violaciones CSP.
//   6. Auditoría de registros de Nginx: verifica cero errores y cero
//      advertencias (`[warn]`/`[error]`/`[crit]`/`[alert]`/`[emerg]`).
//
// Uso:
//   node scripts/simular_despliegue.mjs                 # simulación completa (308 tests Rust + todo)
//   node scripts/simular_despliegue.mjs --rapido        # CI con suite Rust rápida (fases 18–26) + despliegue completo
//   node scripts/simular_despliegue.mjs --sin-ci        # omite Rust/MSRV/Python; ejecuta build WASM + Pages + humo + E2E
//   node scripts/simular_despliegue.mjs --sin-e2e       # omite Chromium E2E (solo pruebas de humo HTTP)
//   node scripts/simular_despliegue.mjs --mantener      # deja arriba http://localhost:8080/qca-spacetime-lab/
//   node scripts/simular_despliegue.mjs --perfil=privado
//   node scripts/simular_despliegue.mjs --puerto=8080
//   node scripts/simular_despliegue.mjs bajar           # detiene y elimina contenedores y volúmenes efímeros
//   node scripts/simular_despliegue.mjs limpiar-cache   # además borra volúmenes de caché de Cargo y pip
// ---------------------------------------------------------------------------

import { writeFileSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  IMAGENES_FIJAS,
  ROOT,
  VOLUMEN_ARTEFACTO,
  VOLUMEN_CI_ARTEFACTOS,
  VOLUMEN_ESTADO,
  VOLUMEN_FUENTE,
  VOLUMEN_SITIO,
  VOLUMEN_TRABAJO,
  asegurarVolumen,
  construirE2E,
  construirEjecutor,
  docker,
  evaluarCondicionIf,
  exigir,
  exportarArbol,
  extraerVersionesRepositorio,
  recursosEjecutor,
  verificarDockerActivo,
} from './apoyo/ejecutor.mjs';
import { REGISTRO_CI, ejecutarCiLocal } from './ci_local.mjs';

const COMPOSE = ['compose', '-f', 'compose.simulacion.yaml'];
const RED = 'qca-simulacion_default';
const SUBRUTA = '/qca-spacetime-lab';
const ARCHIVOS_OBLIGATORIOS_SITIO = [
  'index.html',
  'favicon.svg',
  'styles/main.css',
  'js/app.js',
  'js/worker.js',
  'pkg/qca_spacetime_lab.js',
  'pkg/qca_spacetime_lab_bg.wasm',
];
const ARCHIVOS_PROHIBIDOS_SITIO = [
  'Cargo.toml',
  'Cargo.lock',
  '.git/HEAD',
  'src/lib.rs',
  'pkg/package.json',
  'pkg/README.md',
  'SECURITY.md',
  'scripts/build_wasm.mjs',
];

const pasos = [];

function paso(texto) {
  pasos.push({ texto, inicio: Date.now() });
  console.log(`\n=== ${texto}`);
}

function resumenDeTiempos() {
  if (!pasos.length) return;
  const fin = Date.now();
  console.log('\n=== Tiempos de la simulación');
  for (let i = 0; i < pasos.length; i++) {
    const seg = Math.round(((pasos[i + 1]?.inicio ?? fin) - pasos[i].inicio) / 1000);
    console.log(`${String(seg).padStart(5)} s  ${pasos[i].texto}`);
  }
  const total = Math.round((fin - pasos[0].inicio) / 1000);
  console.log(`${String(total).padStart(5)} s  total`);
}

function bajar(incluirSitio = true) {
  docker([...COMPOSE, 'down', '--remove-orphans']);
  const vols = [VOLUMEN_FUENTE, VOLUMEN_TRABAJO, VOLUMEN_ESTADO, VOLUMEN_ARTEFACTO, VOLUMEN_CI_ARTEFACTOS];
  if (incluirSitio) vols.push(VOLUMEN_SITIO);
  docker(['volume', 'rm', '-f', ...vols]);
}

function limpiarCache() {
  bajar(true);
  const lista = exigir(docker(['volume', 'ls', '-q', '--filter', 'name=qca-sim-']), 'No se pudieron listar volúmenes');
  const nombres = lista.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  if (nombres.length > 0) {
    docker(['volume', 'rm', '-f', ...nombres]);
    console.log(`Volúmenes de simulación eliminados: ${nombres.join(', ')}`);
  } else {
    console.log('No había volúmenes de simulación que limpiar.');
  }
}

function validarYDesempaquetarArtefactoPages(flujo, needs, githubCtx, inputsCtx) {
  const deployJob = flujo.jobs['deploy-pages'];
  if (!deployJob) {
    throw new Error('No se encontró el trabajo `deploy-pages` en .github/workflows/ci.yml.');
  }
  const perms = deployJob.permissions ?? {};
  if (perms.pages !== 'write' || perms['id-token'] !== 'write') {
    throw new Error(`Permisos de deploy-pages incorrectos: ${JSON.stringify(perms)} (se requiere pages: write y id-token: write).`);
  }
  const envName = typeof deployJob.environment === 'string' ? deployJob.environment : deployJob.environment?.name;
  if (envName !== 'github-pages') {
    throw new Error(`Entorno de deploy-pages inesperado: ${envName} (se esperaba github-pages).`);
  }
  const usaDeployPages = (deployJob.steps ?? []).some((s) => String(s.uses ?? '').startsWith('actions/deploy-pages@'));
  if (!usaDeployPages) {
    throw new Error('El trabajo `deploy-pages` no invoca `actions/deploy-pages@*`.');
  }

  // Evaluar la condición `if:` exacta de `deploy-pages` en ci.yml.
  const contextoDeploy = {
    github: githubCtx,
    inputs: inputsCtx,
    needs: {
      'detect-changes': needs['detect-changes'] ?? { result: 'skipped', outputs: {} },
      'rust-build-and-lint': needs['rust-build-and-lint'] ?? { result: 'skipped', outputs: {} },
      'rust-tests': needs['rust-tests'] ?? { result: 'skipped', outputs: {} },
      'msrv-check': needs['msrv-check'] ?? { result: 'skipped', outputs: {} },
      'python-independent-verification': needs['python-independent-verification'] ?? { result: 'skipped', outputs: {} },
      'wasm-build-and-pages': needs['wasm-build-and-pages'] ?? { result: 'skipped', outputs: {} },
    },
  };
  if (deployJob.if !== undefined && !evaluarCondicionIf(deployJob.if, contextoDeploy)) {
    throw new Error('La condición `if:` de `deploy-pages` evaluó a false; el artefacto no se desplegaría en GitHub.');
  }

  // Leer el manifiesto generado por `actions/upload-pages-artifact` simulado.
  const manifiestoTxt = exigir(
    docker(['run', '--rm', '-v', `${VOLUMEN_ARTEFACTO}:/artefacto:ro`, IMAGENES_FIJAS.alpine, 'cat', '/artefacto/manifest.json']),
    'No se encontró /artefacto/manifest.json (¿falló o se omitió upload-pages-artifact?)',
  );
  const manifiesto = JSON.parse(manifiestoTxt);
  const conjunto = new Set(manifiesto.files);
  for (const req of ARCHIVOS_OBLIGATORIOS_SITIO) {
    if (!conjunto.has(req)) {
      throw new Error(`Falta archivo obligatorio en el artefacto de GitHub Pages: ${req}`);
    }
  }
  for (const prohibido of ARCHIVOS_PROHIBIDOS_SITIO) {
    if (conjunto.has(prohibido)) {
      throw new Error(`Se filtró un archivo prohibido al artefacto de GitHub Pages: ${prohibido}`);
    }
  }

  // Desempaquetar ÚNICAMENTE el tarball del artefacto en un volumen limpio `qca-sim-sitio`.
  docker(['volume', 'rm', '-f', VOLUMEN_SITIO]);
  asegurarVolumen(VOLUMEN_SITIO, '101:101');
  exigir(
    docker([
      'run',
      '--rm',
      '-v',
      `${VOLUMEN_ARTEFACTO}:/artefacto:ro`,
      '-v',
      `${VOLUMEN_SITIO}:/sitio`,
      IMAGENES_FIJAS.alpine,
      'sh',
      '-eu',
      '-c',
      'tar -xzf /artefacto/github-pages.tar.gz -C /sitio && chown -R 101:101 /sitio && chmod -R a+rX /sitio',
    ]),
    'No se pudo desempaquetar el artefacto de GitHub Pages en qca-sim-sitio',
  );

  console.log(
    `Artefacto desplegado en volumen '${VOLUMEN_SITIO}': ${manifiesto.file_count} archivos, `
    + `${(manifiesto.raw_bytes / 1024).toFixed(1)} KiB sin comprimir, `
    + `${(manifiesto.tar_bytes / 1024).toFixed(1)} KiB comprimidos (sha256=${manifiesto.sha256.slice(0, 12)}).`,
  );
  return manifiesto;
}

async function verificarHumoHttp(baseUrl) {
  const probar = async (ruta, opciones = {}) => {
    const resp = await fetch(`${baseUrl}${ruta}`, {
      redirect: opciones.redirect ?? 'manual',
      signal: AbortSignal.timeout(10_000),
    });
    return resp;
  };

  // 1. Redirección 301 sin barra final, idéntica a GitHub Pages
  const rRedir = await probar(SUBRUTA);
  if (rRedir.status !== 301) {
    throw new Error(`Se esperaba 301 en ${SUBRUTA}, se recibió ${rRedir.status}`);
  }
  const loc = rRedir.headers.get('location') ?? '';
  if (!loc.endsWith(`${SUBRUTA}/`)) {
    throw new Error(`Location inesperada en 301 de ${SUBRUTA}: ${loc}`);
  }

  // 2. HTML principal + CSP meta + rutas relativas
  const rHtml = await probar(`${SUBRUTA}/`);
  if (rHtml.status !== 200) throw new Error(`GET ${SUBRUTA}/ devolvió ${rHtml.status}`);
  const ctHtml = (rHtml.headers.get('content-type') ?? '').toLowerCase();
  if (!ctHtml.includes('text/html')) throw new Error(`Content-Type inesperado para HTML: ${ctHtml}`);
  if ((rHtml.headers.get('x-content-type-options') ?? '').toLowerCase() !== 'nosniff') {
    throw new Error('Falta cabecera X-Content-Type-Options: nosniff');
  }
  const html = await rHtml.text();
  if (!html.includes('http-equiv="Content-Security-Policy"')) {
    throw new Error('index.html desplegado carece de <meta http-equiv="Content-Security-Policy">');
  }
  if (!html.includes('./js/app.js') || !html.includes('./pkg/qca_spacetime_lab_bg.wasm')) {
    throw new Error('index.html desplegado no usa rutas relativas ./ compatibles con subruta de GitHub Pages');
  }

  // 3. Binario WASM: MIME exacto `application/wasm` y cabecera mágica `\0asm`
  const rWasm = await probar(`${SUBRUTA}/pkg/qca_spacetime_lab_bg.wasm`);
  if (rWasm.status !== 200) throw new Error(`GET wasm devolvió ${rWasm.status}`);
  const ctWasm = (rWasm.headers.get('content-type') ?? '').toLowerCase();
  if (!ctWasm.includes('application/wasm')) {
    throw new Error(`MIME incorrecto para .wasm (se requiere application/wasm): ${ctWasm}`);
  }
  const wasmBuf = Buffer.from(await rWasm.arrayBuffer());
  if (wasmBuf.length < 1024 || wasmBuf[0] !== 0x00 || wasmBuf[1] !== 0x61 || wasmBuf[2] !== 0x73 || wasmBuf[3] !== 0x6d) {
    throw new Error('El binario WASM servido no tiene cabecera mágica válida \\0asm');
  }

  // 4. Resto de activos obligatorios y tipos MIME
  const mimeEsperado = {
    'favicon.svg': 'image/svg+xml',
    'styles/main.css': 'text/css',
    'js/app.js': 'javascript',
    'js/worker.js': 'javascript',
    'pkg/qca_spacetime_lab.js': 'javascript',
  };
  for (const [rel, mime] of Object.entries(mimeEsperado)) {
    const r = await probar(`${SUBRUTA}/${rel}`);
    if (r.status !== 200) throw new Error(`Activo obligatorio falló (${r.status}): ${SUBRUTA}/${rel}`);
    const ct = (r.headers.get('content-type') ?? '').toLowerCase();
    if (!ct.includes(mime)) {
      throw new Error(`MIME inesperado para ${rel}: se esperaba '${mime}', llegó '${ct}'`);
    }
  }

  // 5. Aislamiento estricto: `/` y archivos del repositorio NO publicados deben devolver 404
  const rutas404 = ['/', '/js/app.js', '/pkg/qca_spacetime_lab_bg.wasm', ...ARCHIVOS_PROHIBIDOS_SITIO.map((f) => `${SUBRUTA}/${f}`)];
  for (const ruta of rutas404) {
    const r = await probar(ruta);
    if (r.status !== 404) {
      throw new Error(`Se esperaba 404 (aislamiento de subruta/artefacto) en ${ruta}, se recibió ${r.status}`);
    }
  }

  console.log(`Pruebas de humo HTTP OK en ${baseUrl}${SUBRUTA}/ (WASM ${(wasmBuf.length / 1024).toFixed(1)} KiB, MIME exacto, aislamiento 404 verificado).`);
}

function verificarLogsNginxSinAdvertencias() {
  const logs = exigir(docker([...COMPOSE, 'logs', '--no-color', 'paginas']), 'No se pudieron leer los logs de Nginx');
  const problemas = logs
    .split(/\r?\n/)
    .filter((l) => /\[(warn|error|crit|alert|emerg)\]/i.test(l));
  if (problemas.length > 0) {
    throw new Error(`Nginx emitió advertencias o errores durante el despliegue simulado:\n${problemas.join('\n')}`);
  }
  console.log('Registros de Nginx limpios: 0 advertencias, 0 errores.');
}

function ejecutarE2EChromium() {
  const imagenE2E = construirE2E(false);
  const r = docker(
    [
      'run',
      '--rm',
      '--network',
      RED,
      '--shm-size=512m',
      '--cap-drop=ALL',
      '--security-opt=no-new-privileges:true',
      '-v',
      `${path.join(ROOT, 'scripts', 'apoyo', 'e2e_paginas.py')}:/e2e/e2e_paginas.py:ro`,
      '-e',
      'PAGES_BASE_ORIGIN=http://paginas:8080',
      '-e',
      `PAGES_BASE_PATH=${SUBRUTA}`,
      imagenE2E,
      'python3',
      '-O',
      '/e2e/e2e_paginas.py',
    ],
    undefined,
    true,
  );
  exigir(r, 'Falló la verificación E2E en Chromium (Playwright) contra el emulador de GitHub Pages');
}

function parseArgs(argv) {
  const opts = {
    orden: 'simular',
    rapido: false,
    sinCi: false,
    sinE2e: false,
    sinAuditoria: false,
    mantener: false,
    perfil: 'publico',
    puerto: 8080,
  };
  for (const arg of argv) {
    if (arg === 'bajar' || arg === 'limpiar-cache') {
      opts.orden = arg;
    } else if (arg === '--rapido') {
      opts.rapido = true;
    } else if (arg === '--sin-ci') {
      opts.sinCi = true;
    } else if (arg === '--sin-e2e') {
      opts.sinE2e = true;
    } else if (arg === '--sin-auditoria') {
      opts.sinAuditoria = true;
    } else if (arg === '--mantener') {
      opts.mantener = true;
    } else if (arg.startsWith('--perfil=')) {
      opts.perfil = arg.slice('--perfil='.length);
    } else if (arg.startsWith('--puerto=')) {
      const p = Number.parseInt(arg.slice('--puerto='.length), 10);
      if (!Number.isInteger(p) || p < 1024 || p > 65535) {
        throw new Error(`Puerto inválido: ${arg} (use 1024..65535).`);
      }
      opts.puerto = p;
    } else if (arg === '--help' || arg === '-h') {
      console.log(
        'Uso: node scripts/simular_despliegue.mjs [bajar|limpiar-cache] [opciones]\n'
        + '  --rapido          Suite Rust rápida (fases 18–26) + resto de CI y despliegue completo\n'
        + '  --sin-ci          Solo build WASM SIMD, empaquetado Pages, despliegue, humo y E2E\n'
        + '  --sin-e2e         Omite la prueba de navegador Chromium (Playwright)\n'
        + '  --sin-auditoria   Omite actionlint, zizmor, hadolint y compose config\n'
        + '  --mantener        Deja el sitio arriba en http://localhost:<puerto>/qca-spacetime-lab/\n'
        + '  --perfil=publico|privado   Recursos del runner (4 vCPU vs 2 vCPU)\n'
        + '  --puerto=8080     Puerto local para el emulador de GitHub Pages',
      );
      process.exit(0);
    } else {
      throw new Error(`Argumento desconocido: ${arg}`);
    }
  }
  return opts;
}

async function simular(opts) {
  const host = verificarDockerActivo();
  const recursos = recursosEjecutor(opts.perfil, host);
  const versiones = extraerVersionesRepositorio(ROOT);

  paso(`0. Preparar ejecutor Linux Ubuntu 24.04 (${recursos.perfil}: ${recursos.cpus} vCPU, ${recursos.memoriaGb} GB) y exportar árbol`);
  writeFileSync(REGISTRO_CI, '');
  const imagenEjecutor = construirEjecutor(versiones, true);
  const exp = exportarArbol(VOLUMEN_FUENTE, imagenEjecutor);
  console.log(`Imagen ejecutor: ${imagenEjecutor} | Árbol exportado: ${exp.archivos} archivos + .git (snapshot ${exp.sha.slice(0, 12)}).`);

  paso(opts.sinCi
    ? '1. Build WASM SIMD y empaquetado de artefacto GitHub Pages (sin jobs Rust/MSRV/Python)'
    : `1. Integración continua completa (.github/workflows/ci.yml${opts.rapido ? ', suite Rust rápida' : ', suite Rust completa'})`);
  const resultadoCi = await ejecutarCiLocal({
    trabajosPedidos: opts.sinCi ? ['wasm-build-and-pages'] : null,
    rapido: opts.rapido,
    sinAuditoria: opts.sinAuditoria,
    perfil: opts.perfil,
    registro: REGISTRO_CI,
    yaExportado: true,
    imagenEjecutorExterna: imagenEjecutor,
    shaExportado: exp.sha,
  });

  paso('2. Simular `deploy-pages`: validar contrato del flujo y desempaquetar solo el artefacto Pages');
  validarYDesempaquetarArtefactoPages(
    resultadoCi.flujo,
    resultadoCi.needs,
    resultadoCi.githubCtx,
    resultadoCi.inputsCtx,
  );

  paso(`3. Levantar emulador endurecido de GitHub Pages (compose.simulacion.yaml en puerto ${opts.puerto})`);
  const prevPort = process.env.QCA_SIM_PORT;
  process.env.QCA_SIM_PORT = String(opts.puerto);
  try {
    docker([...COMPOSE, 'down', '--remove-orphans']);
    exigir(docker([...COMPOSE, 'up', '-d', '--wait']), 'No se pudo levantar compose.simulacion.yaml');
  } finally {
    if (prevPort === undefined) delete process.env.QCA_SIM_PORT;
    else process.env.QCA_SIM_PORT = prevPort;
  }
  verificarLogsNginxSinAdvertencias();

  const baseUrl = `http://127.0.0.1:${opts.puerto}`;
  paso(`4. Pruebas de humo HTTP, MIME WASM y aislamiento de subruta (${baseUrl}${SUBRUTA}/)`);
  await verificarHumoHttp(baseUrl);

  if (!opts.sinE2e) {
    paso('5. Pruebas E2E en Chromium real (Playwright en Docker: WASM SIMD128, Worker, i18n, CSP)');
    ejecutarE2EChromium();
  }

  paso('6. Verificar registros de Nginx tras todo el tráfico (0 errores y 0 advertencias)');
  verificarLogsNginxSinAdvertencias();

  console.log(`\nSimulación completa del despliegue a GitHub finalizada SIN errores ni advertencias.`);
}

function isDirectEntry() {
  if (!process.argv[1]) return false;
  return import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
}

if (isDirectEntry()) {
  let opts;
  try {
    opts = parseArgs(process.argv.slice(2));
    if (opts.orden === 'bajar') {
      bajar(true);
      console.log('Simulación detenida y volúmenes efímeros eliminados.');
    } else if (opts.orden === 'limpiar-cache') {
      limpiarCache();
    } else {
      await simular(opts);
    }
  } catch (err) {
    console.error(`\nERROR: ${err instanceof Error ? err.message : String(err)}`);
    process.exitCode = 1;
  } finally {
    resumenDeTiempos();
    if (opts && opts.orden === 'simular') {
      if (opts.mantener && !process.exitCode) {
        // Limpiar solo los volúmenes temporales de compilación; mantener el sitio vivo.
        docker(['volume', 'rm', '-f', VOLUMEN_FUENTE, VOLUMEN_TRABAJO, VOLUMEN_ESTADO, VOLUMEN_ARTEFACTO, VOLUMEN_CI_ARTEFACTOS]);
        console.log(
          `\nEmulador de GitHub Pages en marcha: http://localhost:${opts.puerto}${SUBRUTA}/\n`
          + 'Para detenerlo y limpiar: node scripts/simular_despliegue.mjs bajar',
        );
      } else {
        paso('Limpieza');
        bajar(true);
      }
    }
  }
}
