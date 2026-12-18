// ---------------------------------------------------------------------------
// Infraestructura compartida por `scripts/ci_local.mjs` y
// `scripts/simular_despliegue.mjs`:
//   - Lee las versiones exactas desde `rust-toolchain.toml`, `Cargo.toml`,
//     `Cargo.lock` y `.github/workflows/ci.yml` (fuente única de verdad).
//   - Construye el ejecutor Linux `ubuntu:24.04` sin privilegios (`runner`,
//     UID/GID 1000:1000) con los límites reales de CPU/memoria de GitHub.
//   - Exporta el árbol de trabajo (incluyendo cambios sin confirmar + `.git`)
//     a un volumen Docker aislado sin ensuciar el repositorio del anfitrión.
//   - Gestiona cachés persistentes por huella SHA-256 de lockfiles (Cargo,
//     MSRV, pip) y el estado por trabajo (`GITHUB_OUTPUT`, `GITHUB_ENV`,
//     `GITHUB_PATH`).
//
// Cero dependencias npm: usa únicamente módulos nativos de Node.js.
// ---------------------------------------------------------------------------

import { createHash } from 'node:crypto';
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

/** Imágenes fijadas por etiqueta y digest inmutable multiplataforma. */
export const IMAGENES_FIJAS = Object.freeze({
  alpine: 'alpine:3.24@sha256:be2656061b536c1883c4034790e21d0a09c5aaaf51968b89368a3c0371ea2c9a',
  actionlint: 'rhysd/actionlint:1.7.12@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667',
  zizmor: 'ghcr.io/zizmorcore/zizmor:1.33.1@sha256:ecd3ffe6158de1322e05a044ed43749bee12b1dccb7e1a7859bc6ac4b2a1c516',
  hadolint: 'ghcr.io/hadolint/hadolint:v2.16.1-alpine@sha256:852e4609764fec1b365d00938c39b88e985ed0cee41232a0a7650806f785965c',
  nginx: 'nginxinc/nginx-unprivileged:1.30-alpine@sha256:f5116ed4606f3eb015dd4a8e28cb9b351476dc0ad4bc6e9f93b19cec130cdf03',
  playwright: 'mcr.microsoft.com/playwright/python:v1.62.0-jammy@sha256:017530b316b85f71b3f0989310393a9095253820e77e9ed94aa3b7d7eb5ecd16',
});

export const USUARIO_EJECUTOR = '1000:1000';
export const VOLUMEN_FUENTE = 'qca-sim-fuente';
export const VOLUMEN_TRABAJO = 'qca-sim-trabajo';
export const VOLUMEN_ESTADO = 'qca-sim-estado';
export const VOLUMEN_ARTEFACTO = 'qca-sim-artefacto';
export const VOLUMEN_CI_ARTEFACTOS = 'qca-sim-ci-artefactos';
export const VOLUMEN_SITIO = 'qca-sim-sitio';
export const VOLUMEN_CARGO_HOME = 'qca-sim-cargo-home';
export const VOLUMEN_PIP_CACHE = 'qca-sim-pip-cache';

const SEMVER_RE = /^[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:[.-][0-9A-Za-z]+)*$/;

/** Ejecuta `docker` y devuelve código de salida y salida combinada. */
export function docker(args, entrada = undefined, mostrar = false, cwd = ROOT) {
  const r = spawnSync('docker', args, {
    cwd,
    input: entrada,
    maxBuffer: 1024 * 1024 * 1024,
    stdio: [entrada === undefined ? 'ignore' : 'pipe', mostrar ? 'inherit' : 'pipe', mostrar ? 'inherit' : 'pipe'],
  });
  if (r.error) {
    return { codigo: 1, salida: `No se pudo lanzar docker: ${r.error.message}` };
  }
  return {
    codigo: r.status ?? 1,
    salida: `${r.stdout?.toString() ?? ''}${r.stderr?.toString() ?? ''}`,
  };
}

/** Ejecuta `docker` de forma asíncrona (para ejecutar shards de matriz en paralelo). */
export function dockerAsync(args, entrada = undefined, mostrar = false, cwd = ROOT) {
  return new Promise((resolve) => {
    const hijo = spawn('docker', args, {
      cwd,
      stdio: [entrada === undefined ? 'ignore' : 'pipe', mostrar ? 'inherit' : 'pipe', mostrar ? 'inherit' : 'pipe'],
    });
    const trozos = [];
    if (!mostrar) {
      hijo.stdout?.on('data', (d) => trozos.push(d));
      hijo.stderr?.on('data', (d) => trozos.push(d));
    }
    hijo.on('error', (err) => {
      resolve({ codigo: 1, salida: `No se pudo lanzar docker: ${err.message}` });
    });
    hijo.on('close', (code) => {
      resolve({
        codigo: code ?? 1,
        salida: mostrar ? '' : Buffer.concat(trozos).toString('utf8'),
      });
    });
    if (entrada !== undefined) {
      hijo.stdin.end(entrada);
    }
  });
}

export function exigir(resultado, que) {
  if (resultado.codigo !== 0) {
    const cola = resultado.salida.trim().split('\n').slice(-40).join('\n');
    throw new Error(`${que}:\n${cola}`);
  }
  return resultado.salida;
}

export function verificarDockerActivo() {
  const r = docker(['info', '--format', '{{.ServerVersion}}|{{.OSType}}|{{.NCPU}}|{{.MemTotal}}']);
  if (r.codigo !== 0) {
    throw new Error('Docker no está en ejecución o no es accesible. Inicie Docker Desktop / dockerd e intente de nuevo.');
  }
  const [version, osType, ncpuRaw, memRaw] = r.salida.trim().split('|');
  if (osType !== 'linux') {
    throw new Error(`Se requieren contenedores Linux en Docker (actual: ${osType}).`);
  }
  return {
    version,
    ncpu: Number.parseInt(ncpuRaw, 10) || 4,
    memBytes: Number.parseInt(memRaw, 10) || 8 * 1024 ** 3,
  };
}

/**
 * Calcula los límites de CPU y memoria del ejecutor local conforme a las
 * especificaciones oficiales 2026 de `ubuntu-24.04` en GitHub Actions:
 *   - Repositorio público (`publico`): 4 vCPU, hasta 16 GB RAM (acotado al host Docker).
 *   - Repositorio privado (`privado`): 2 vCPU, hasta 8 GB RAM.
 * Usa `--cpuset-cpus` en lugar de `--cpus` para que `rustc`/`cargo`/Node.js
 * vean exactamente el paralelismo real del runner.
 */
export function recursosEjecutor(perfil = 'publico', hostInfo = null) {
  if (perfil !== 'publico' && perfil !== 'privado') {
    throw new Error(`Perfil de ejecutor desconocido: ${perfil} (esperado: publico o privado).`);
  }
  const info = hostInfo ?? verificarDockerActivo();
  const objetivoCpus = perfil === 'privado' ? 2 : 4;
  const cpus = Math.max(1, Math.min(objetivoCpus, info.ncpu));
  const cpuset = cpus === 1 ? '0' : `0-${cpus - 1}`;

  const objetivoGb = perfil === 'privado' ? 8 : 16;
  const hostGb = Math.floor(info.memBytes / (1024 ** 3));
  // Dejar al menos 1 GiB de margen para el demonio Docker cuando el host tiene menos de 16 GiB.
  const maxSeguroGb = Math.max(4, hostGb >= 17 ? objetivoGb : Math.min(objetivoGb, hostGb - 1));
  return {
    perfil,
    cpus,
    cpuset,
    memoriaGb: maxSeguroGb,
    args: ['--cpuset-cpus', cpuset, '--memory', `${maxSeguroGb}g`],
  };
}

/**
 * Calcula un subconjunto disjunto de núcleos (`--cpuset-cpus`) y cota de memoria
 * para ejecutar múltiples shards de matriz en paralelo respetando los vCPUs por runner.
 */
export function recursosPorShard(recursosBase, indiceShard, concurrencia, hostInfo) {
  const n = Math.max(1, Number(concurrencia) || 1);
  if (n <= 1) return recursosBase;
  const inicio = (indiceShard % n) * recursosBase.cpus;
  const maxCpu = Math.max(1, (hostInfo?.ncpu ?? recursosBase.cpus * n)) - 1;
  const fin = Math.min(inicio + recursosBase.cpus - 1, maxCpu);
  const cpuset = inicio >= fin ? String(Math.min(inicio, maxCpu)) : `${inicio}-${fin}`;
  const memoriaGb = Math.max(2, Math.floor(recursosBase.memoriaGb / n));
  return {
    ...recursosBase,
    cpuset,
    memoriaGb,
    args: ['--cpuset-cpus', cpuset, '--memory', `${memoriaGb}g`],
  };
}

/** Extrae y valida todas las versiones declaradas en el repositorio y en ci.yml. */
export function extraerVersionesRepositorio(root = ROOT) {
  const toolchainTxt = readFileSync(path.join(root, 'rust-toolchain.toml'), 'utf8');
  const cargoTomlTxt = readFileSync(path.join(root, 'Cargo.toml'), 'utf8');
  const cargoLockTxt = readFileSync(path.join(root, 'Cargo.lock'), 'utf8');
  const ciTxt = readFileSync(path.join(root, '.github', 'workflows', 'ci.yml'), 'utf8');

  const rustToolchain = toolchainTxt.match(/^\s*channel\s*=\s*"([^"]+)"/m)?.[1] ?? '';
  const rustMsrv = cargoTomlTxt.match(/^\s*rust-version\s*=\s*"([^"]+)"/m)?.[1] ?? '';
  const wasmBindgen = cargoLockTxt.match(/name = "wasm-bindgen"\r?\nversion = "([^"]+)"/)?.[1] ?? '';
  const nodeMajor = ciTxt.match(/node-version:\s*"([^"]+)"/)?.[1] ?? '';
  const pythonVersion = ciTxt.match(/python-version:\s*"([^"]+)"/)?.[1] ?? '';
  const cargoAudit = ciTxt.match(/cargo-audit@([0-9A-Za-z._-]+)/)?.[1] ?? '';
  const cargoNextest = ciTxt.match(/cargo-nextest@([0-9A-Za-z._-]+)/)?.[1] ?? '';
  const wasmPack = ciTxt.match(/wasm-pack@([0-9A-Za-z._-]+)/)?.[1] ?? '';

  const versiones = {
    rustToolchain,
    rustMsrv,
    wasmBindgen,
    nodeMajor,
    pythonVersion,
    cargoAudit,
    cargoNextest,
    wasmPack,
  };

  for (const [clave, valor] of Object.entries(versiones)) {
    if (!valor) {
      throw new Error(`No se pudo extraer la versión de '${clave}' desde los archivos del repositorio.`);
    }
    if (clave === 'nodeMajor') {
      if (!/^[0-9]+$/.test(valor)) throw new Error(`Versión de Node.js inválida en ci.yml: ${valor}`);
    } else if (!SEMVER_RE.test(valor)) {
      throw new Error(`Versión inválida para '${clave}': ${valor}`);
    }
  }
  return versiones;
}

export function nombreImagenEjecutor(versiones) {
  const huella = createHash('sha256')
    .update(readFileSync(path.join(ROOT, 'docker', 'ejecutor', 'Dockerfile')))
    .update(JSON.stringify(versiones))
    .digest('hex')
    .slice(0, 12);
  return `qca-ejecutor:u24-${huella}`;
}

export function construirEjecutor(versiones, mostrar = false) {
  const etiqueta = nombreImagenEjecutor(versiones);
  const existe = docker(['image', 'inspect', etiqueta]);
  if (existe.codigo === 0) {
    return etiqueta;
  }
  const args = [
    'build',
    '--tag',
    etiqueta,
    '--build-arg',
    `NODE_MAJOR=${versiones.nodeMajor}`,
    '--build-arg',
    `RUST_TOOLCHAIN=${versiones.rustToolchain}`,
    '--build-arg',
    `RUST_MSRV=${versiones.rustMsrv}`,
    '--build-arg',
    `CARGO_AUDIT_VERSION=${versiones.cargoAudit}`,
    '--build-arg',
    `CARGO_NEXTEST_VERSION=${versiones.cargoNextest}`,
    '--build-arg',
    `WASM_PACK_VERSION=${versiones.wasmPack}`,
    '--build-arg',
    `WASM_BINDGEN_VERSION=${versiones.wasmBindgen}`,
    path.join(ROOT, 'docker', 'ejecutor'),
  ];
  exigir(docker(args, undefined, mostrar), 'No se pudo construir la imagen del ejecutor Linux (docker/ejecutor)');
  return etiqueta;
}

export function nombreImagenE2E() {
  const huella = createHash('sha256')
    .update(readFileSync(path.join(ROOT, 'docker', 'e2e', 'Dockerfile')))
    .digest('hex')
    .slice(0, 12);
  return `qca-e2e:pw-${huella}`;
}

export function construirE2E(mostrar = false) {
  const etiqueta = nombreImagenE2E();
  const existe = docker(['image', 'inspect', etiqueta]);
  if (existe.codigo === 0) {
    return etiqueta;
  }
  const args = [
    'build',
    '--tag',
    etiqueta,
    path.join(ROOT, 'docker', 'e2e'),
  ];
  exigir(docker(args, undefined, mostrar), 'No se pudo construir la imagen E2E (docker/e2e)');
  return etiqueta;
}

/** Convierte un archivo YAML del repositorio a JSON usando PyYAML dentro del ejecutor (cero deps en host). */
export function cargarFlujoYaml(rutaRelativa, imagenEjecutor) {
  const contenido = readFileSync(path.join(ROOT, rutaRelativa));
  const r = docker(
    [
      'run',
      '--rm',
      '-i',
      imagenEjecutor,
      'python3',
      '-c',
      'import json, sys, yaml; json.dump(yaml.safe_load(sys.stdin), sys.stdout)',
    ],
    contenido,
  );
  const jsonTexto = exigir(r, `No se pudo analizar ${rutaRelativa} con PyYAML`);
  return JSON.parse(jsonTexto);
}

/** Crea (si falta) un volumen Docker y asegura propiedad 1000:1000 para el usuario `runner`. */
export function asegurarVolumen(nombre, propietario = USUARIO_EJECUTOR) {
  exigir(docker(['volume', 'create', nombre]), `No se pudo crear el volumen ${nombre}`);
  exigir(
    docker(['run', '--rm', '-v', `${nombre}:/v`, IMAGENES_FIJAS.alpine, 'chown', propietario, '/v']),
    `No se pudo ajustar permisos del volumen ${nombre}`,
  );
}

export function volumenCacheTarget(prefijo, archivosClave) {
  const h = createHash('sha256');
  for (const rel of archivosClave) {
    h.update(rel);
    h.update('\0');
    h.update(readFileSync(path.join(ROOT, rel)));
    h.update('\0');
  }
  return `qca-sim-${prefijo}-${h.digest('hex').slice(0, 12)}`;
}

/**
 * Exporta el árbol de trabajo (archivos rastreados + nuevos no ignorados + `.git`)
 * a un volumen Docker limpio. Desempaqueta con GNU `tar` del ejecutor para evitar
 * advertencias de encabezados extendidos pax en Windows (`bsdtar` -> BusyBox).
 */
export function exportarArbol(volumen, imagenEjecutor) {
  const lista = spawnSync('git', ['ls-files', '-z', '-co', '--exclude-standard'], {
    cwd: ROOT,
    maxBuffer: 64 * 1024 * 1024,
  });
  if (lista.status !== 0) {
    throw new Error(`git ls-files falló: ${lista.stderr?.toString() ?? ''}`);
  }
  const archivos = lista.stdout
    .toString('utf8')
    .split('\0')
    .filter((a) => a && existsSync(path.join(ROOT, a)));

  const tarArgs = process.platform === 'win32'
    ? ['--no-xattrs', '--null', '-T', '-', '-cf', '-']
    : ['--null', '-T', '-', '-cf', '-'];
  const paquete = spawnSync('tar', tarArgs, {
    cwd: ROOT,
    input: [...archivos, '.git'].join('\0'),
    maxBuffer: 1024 * 1024 * 1024,
  });
  if (paquete.status !== 0) {
    throw new Error(`No se pudo empaquetar el árbol de trabajo: ${paquete.stderr?.toString() ?? ''}`);
  }

  docker(['volume', 'rm', '-f', volumen]);
  asegurarVolumen(volumen);
  const shaSalida = exigir(
    docker(
      [
        'run',
        '--rm',
        '-i',
        '--user',
        '0:0',
        '-v',
        `${volumen}:/destino`,
        imagenEjecutor,
        'bash',
        '-euo',
        'pipefail',
        '-c',
        [
          'tar --no-same-owner --warning=no-unknown-keyword -xf - -C /destino',
          'chown -R 1000:1000 /destino',
          'chmod -R u+rwX /destino',
          'su -s /bin/bash runner -c \'cd /destino && git -c safe.directory=/destino config --local core.autocrlf false && if [ -n "$(git -c safe.directory=/destino status --porcelain)" ]; then git -c safe.directory=/destino add -A && git -c safe.directory=/destino -c user.name="Simulacion Local" -c user.email="simulacion@local" -c commit.gpgsign=false commit -q -m "snapshot: arbol de trabajo local para simulacion"; fi && git -c safe.directory=/destino rev-parse HEAD\'',
        ].join(' && '),
      ],
      paquete.stdout,
    ),
    `No se pudo copiar el árbol de trabajo al volumen ${volumen}`,
  );
  return { archivos: archivos.length, sha: shaSalida.trim().split('\n').pop() };
}

export function copiarVolumen(origen, destino) {
  docker(['volume', 'rm', '-f', destino]);
  asegurarVolumen(destino);
  exigir(
    docker([
      'run',
      '--rm',
      '-v',
      `${origen}:/origen:ro`,
      '-v',
      `${destino}:/destino`,
      IMAGENES_FIJAS.alpine,
      'sh',
      '-eu',
      '-c',
      'cp -a /origen/. /destino/ && chown -R 1000:1000 /destino',
    ]),
    `No se pudo clonar el volumen ${origen} en ${destino}`,
  );
}

/** Inicializa un volumen de estado efímero para un trabajo (GITHUB_ENV, GITHUB_PATH, HOME, tmp). */
export function prepararEstadoTrabajo(volumen = VOLUMEN_ESTADO) {
  docker(['volume', 'rm', '-f', volumen]);
  asegurarVolumen(volumen);
  exigir(
    docker([
      'run',
      '--rm',
      '-v',
      `${volumen}:/estado`,
      IMAGENES_FIJAS.alpine,
      'sh',
      '-eu',
      '-c',
      'mkdir -p /estado/home /estado/tmp /estado/outputs && : > /estado/github_env && : > /estado/github_path && : > /estado/github_step_summary && chown -R 1000:1000 /estado',
    ]),
    `No se pudo preparar el volumen de estado ${volumen}`,
  );
}

/**
 * Analiza el formato de archivo `GITHUB_OUTPUT` / `GITHUB_ENV` de GitHub Actions
 * (tanto `clave=valor` como bloques multilínea `clave<<DELIM\n...\nDELIM`).
 */
export function parsearArchivoClaveValor(texto) {
  const resultado = {};
  const lineas = String(texto).replace(/\r\n/g, '\n').split('\n');
  for (let i = 0; i < lineas.length; i++) {
    const linea = lineas[i];
    if (!linea.trim()) continue;
    const heredoc = linea.match(/^([A-Za-z0-9_.-]+)<<(.+)$/);
    if (heredoc) {
      const [, clave, delim] = heredoc;
      const cuerpo = [];
      let cerrado = false;
      for (i += 1; i < lineas.length; i++) {
        if (lineas[i] === delim) {
          cerrado = true;
          break;
        }
        cuerpo.push(lineas[i]);
      }
      if (!cerrado) {
        throw new Error(`Delimitador heredoc '${delim}' sin cerrar para '${clave}'.`);
      }
      resultado[clave] = cuerpo.join('\n');
      continue;
    }
    const idx = linea.indexOf('=');
    if (idx <= 0) {
      throw new Error(`Línea inválida en archivo clave=valor de GitHub Actions: ${JSON.stringify(linea)}`);
    }
    resultado[linea.slice(0, idx)] = linea.slice(idx + 1);
  }
  return resultado;
}

/** Resuelve una ruta punteada en el contexto de expresiones de GitHub Actions. */
function resolverRutaContexto(ruta, ctx) {
  const partes = ruta.split('.');
  let actual = ctx;
  for (const parte of partes) {
    if (actual === null || actual === undefined || typeof actual !== 'object') {
      return undefined;
    }
    actual = actual[parte];
  }
  return actual;
}

/** Expande expresiones `${{ ... }}` en cadenas (`env`, `with`, etc.); falla ante expresiones desconocidas. */
export function expandirExpresiones(valor, contexto) {
  const texto = String(valor);
  return texto.replace(/\$\{\{\s*([^}]+?)\s*\}\}/g, (_m, expr) => {
    const limpia = expr.trim();
    if (!/^[A-Za-z0-9_.-]+$/.test(limpia)) {
      throw new Error(`Expresión de GitHub Actions no soportada en cadena: \${{ ${limpia} }}`);
    }
    const resuelto = resolverRutaContexto(limpia, contexto);
    if (resuelto === undefined || resuelto === null) {
      // En GitHub Actions, campos opcionales del payload (p. ej. pull_request.base.sha en push) evalúan a "".
      if (limpia.startsWith('github.event.') || limpia.startsWith('inputs.')) {
        return '';
      }
      throw new Error(`Expresión de GitHub Actions sin valor en el contexto local: \${{ ${limpia} }}`);
    }
    return String(resuelto);
  });
}

/**
 * Expande `strategy.matrix` de GitHub Actions (incluyendo `${{ fromJson(...) }}`)
 * devolviendo el producto cartesiano de combinaciones de matriz.
 */
export function resolverMatriz(estrategia, contexto) {
  const matriz = estrategia?.matrix;
  if (!matriz || typeof matriz !== 'object') return [{}];
  const claves = Object.keys(matriz).filter((k) => k !== 'include' && k !== 'exclude');
  let combinaciones = [{}];
  for (const clave of claves) {
    let valores = matriz[clave];
    if (typeof valores === 'string') {
      const m = valores.trim().match(/^\$\{\{\s*fromJson\(\s*([A-Za-z0-9_.-]+)\s*\)\s*\}\}$/);
      if (!m) {
        throw new Error(`Expresión de matriz no soportada para '${clave}': ${valores}`);
      }
      const bruto = resolverRutaContexto(m[1], contexto);
      if (bruto === undefined || bruto === null || String(bruto).trim() === '') {
        throw new Error(`La expresión de matriz '${m[1]}' evaluó a vacío para '${clave}'.`);
      }
      valores = JSON.parse(String(bruto));
    }
    if (!Array.isArray(valores) || valores.length === 0) {
      throw new Error(`Valores inválidos en strategy.matrix.${clave}: se esperaba una lista no vacía.`);
    }
    const siguientes = [];
    for (const base of combinaciones) {
      for (const v of valores) {
        siguientes.push({ ...base, [clave]: v });
      }
    }
    combinaciones = siguientes;
  }
  return combinaciones;
}

/**
 * Evaluador determinista (sin `eval`) para expresiones `if:` de GitHub Actions
 * presentes en `ci.yml` (`==`, `!=`, `&&`, `||`, `!`, paréntesis, `always()`, `cancelled()`).
 */
export function evaluarCondicionIf(expresion, contexto) {
  if (expresion === undefined || expresion === null || expresion === true) return true;
  if (expresion === false) return false;
  let fuente = String(expresion).trim();
  if (fuente.startsWith('${{') && fuente.endsWith('}}')) {
    fuente = fuente.slice(3, -2).trim();
  }

  const tokens = [];
  let i = 0;
  while (i < fuente.length) {
    const ch = fuente[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    const par = fuente.slice(i, i + 2);
    if (par === '&&' || par === '||' || par === '==' || par === '!=') {
      tokens.push({ tipo: par, valor: par });
      i += 2;
      continue;
    }
    if (ch === '(' || ch === ')' || ch === '!') {
      tokens.push({ tipo: ch, valor: ch });
      i++;
      continue;
    }
    if (ch === "'") {
      let s = '';
      i++;
      let cerrado = false;
      while (i < fuente.length) {
        if (fuente[i] === "'") {
          if (fuente[i + 1] === "'") {
            s += "'";
            i += 2;
            continue;
          }
          cerrado = true;
          i++;
          break;
        }
        s += fuente[i++];
      }
      if (!cerrado) throw new Error(`Literal de cadena sin cerrar en if: ${expresion}`);
      tokens.push({ tipo: 'STR', valor: s });
      continue;
    }
    const ident = fuente.slice(i).match(/^[A-Za-z_][A-Za-z0-9_.-]*(?:\(\))?/);
    if (ident) {
      tokens.push({ tipo: 'IDENT', valor: ident[0] });
      i += ident[0].length;
      continue;
    }
    throw new Error(`Token no soportado en condición if (${expresion}) cerca de: ${fuente.slice(i, i + 20)}`);
  }

  let pos = 0;
  const ver = () => tokens[pos];
  const consumir = (tipo) => {
    const t = tokens[pos];
    if (!t || (tipo && t.tipo !== tipo)) {
      throw new Error(`Se esperaba ${tipo ?? 'token'} en condición if: ${expresion}`);
    }
    pos++;
    return t;
  };

  function parseOr() {
    let izq = parseAnd();
    while (ver()?.tipo === '||') {
      consumir('||');
      const der = parseAnd();
      izq = Boolean(izq) || Boolean(der);
    }
    return izq;
  }

  function parseAnd() {
    let izq = parseNot();
    while (ver()?.tipo === '&&') {
      consumir('&&');
      const der = parseNot();
      izq = Boolean(izq) && Boolean(der);
    }
    return izq;
  }

  function parseNot() {
    if (ver()?.tipo === '!') {
      consumir('!');
      return !Boolean(parseNot());
    }
    return parseCmp();
  }

  function parseCmp() {
    const izq = parsePrim();
    if (ver()?.tipo === '==' || ver()?.tipo === '!=') {
      const op = consumir().tipo;
      const der = parsePrim();
      const eq = String(izq ?? '') === String(der ?? '');
      return op === '==' ? eq : !eq;
    }
    return izq;
  }

  function parsePrim() {
    const t = ver();
    if (!t) throw new Error(`Final inesperado en condición if: ${expresion}`);
    if (t.tipo === '(') {
      consumir('(');
      const val = parseOr();
      consumir(')');
      return val;
    }
    if (t.tipo === 'STR') {
      consumir('STR');
      return t.valor;
    }
    if (t.tipo === 'IDENT') {
      consumir('IDENT');
      if (t.valor === 'true') return true;
      if (t.valor === 'false') return false;
      if (t.valor === 'always()') return true;
      if (t.valor === 'cancelled()') return false;
      if (t.valor === 'success()') return contexto.__jobFailed !== true;
      if (t.valor === 'failure()') return contexto.__jobFailed === true;
      const res = resolverRutaContexto(t.valor, contexto);
      return res === undefined ? '' : res;
    }
    throw new Error(`Expresión primaria inesperada en if: ${t.valor}`);
  }

  const resultado = Boolean(parseOr());
  if (pos !== tokens.length) {
    throw new Error(`Tokens sobrantes en condición if (${expresion}): ${tokens.slice(pos).map((x) => x.valor).join(' ')}`);
  }
  return resultado;
}

function prepararArgsEjecutor(imagenEjecutor, trabajo, comando, opciones = {}) {
  const {
    estado = VOLUMEN_ESTADO,
    stepId = null,
    variables = {},
    volumenes = [],
    recursos = null,
  } = opciones;

  const salidaArchivo = stepId ? `/estado/outputs/${stepId}.out` : '/estado/outputs/_anon.out';
  // Envoltorio fiel al runner de GitHub Actions: carga GITHUB_ENV y GITHUB_PATH antes del paso.
  const envoltorio = [
    'set -eo pipefail',
    ': > "$GITHUB_OUTPUT"',
    'if [ -s /estado/github_path ]; then',
    '  while IFS= read -r _p; do',
    '    [ -n "$_p" ] && PATH="${_p}:${PATH}"',
    '  done < /estado/github_path',
    '  export PATH',
    'fi',
    'if [ -s /estado/github_env ]; then',
    '  while IFS= read -r _line; do',
    '    [ -n "$_line" ] && export "$_line"',
    '  done < /estado/github_env',
    'fi',
    comando,
  ].join('\n');

  const envBase = {
    CI: 'true',
    GITHUB_ACTIONS: 'true',
    HOME: '/estado/home',
    RUNNER_OS: 'Linux',
    RUNNER_ARCH: 'X64',
    RUNNER_TEMP: '/estado/tmp',
    GITHUB_OUTPUT: salidaArchivo,
    GITHUB_ENV: '/estado/github_env',
    GITHUB_PATH: '/estado/github_path',
    GITHUB_STEP_SUMMARY: '/estado/github_step_summary',
    ...variables,
  };

  const args = [
    'run',
    '--rm',
    ...(recursos ? recursos.args : []),
    '-v',
    `${trabajo}:/trabajo`,
    '-v',
    `${estado}:/estado`,
    ...volumenes.flatMap((v) => ['-v', v]),
    '-w',
    '/trabajo',
    ...Object.entries(envBase).flatMap(([k, v]) => ['-e', `${k}=${v}`]),
    imagenEjecutor,
    'bash',
    '--noprofile',
    '--norc',
    '-eo',
    'pipefail',
    '-c',
    envoltorio,
  ];

  return { args, estado, salidaArchivo, stepId };
}

/**
 * Ejecuta un bloque de comandos bash dentro del contenedor ejecutor `ubuntu-24.04`,
 * aplicando `GITHUB_ENV` y `GITHUB_PATH` acumulados en el trabajo actual y
 * capturando lo escrito en `GITHUB_OUTPUT` para este paso.
 */
export function enEjecutor(imagenEjecutor, trabajo, comando, opciones = {}) {
  const { args, estado, salidaArchivo, stepId } = prepararArgsEjecutor(imagenEjecutor, trabajo, comando, opciones);
  const r = docker(args, undefined, opciones.mostrar ?? false);
  let outputs = {};
  if (r.codigo === 0 && stepId) {
    const leer = docker([
      'run',
      '--rm',
      '-v',
      `${estado}:/estado:ro`,
      IMAGENES_FIJAS.alpine,
      'cat',
      salidaArchivo,
    ]);
    if (leer.codigo === 0 && leer.salida.trim()) {
      outputs = parsearArchivoClaveValor(leer.salida);
    }
  }
  return { ...r, outputs };
}

/** Variante asíncrona de `enEjecutor` para ejecutar shards de matriz en paralelo. */
export async function enEjecutorAsync(imagenEjecutor, trabajo, comando, opciones = {}) {
  const { args, estado, salidaArchivo, stepId } = prepararArgsEjecutor(imagenEjecutor, trabajo, comando, opciones);
  const r = await dockerAsync(args, undefined, opciones.mostrar ?? false);
  let outputs = {};
  if (r.codigo === 0 && stepId) {
    const leer = await dockerAsync([
      'run',
      '--rm',
      '-v',
      `${estado}:/estado:ro`,
      IMAGENES_FIJAS.alpine,
      'cat',
      salidaArchivo,
    ]);
    if (leer.codigo === 0 && leer.salida.trim()) {
      outputs = parsearArchivoClaveValor(leer.salida);
    }
  }
  return { ...r, outputs };
}

/** Obtiene el SHA actual de HEAD en el repositorio anfitrión. */
export function shaActual() {
  const r = spawnSync('git', ['rev-parse', 'HEAD'], { cwd: ROOT, encoding: 'utf8' });
  if (r.status !== 0) throw new Error('No se pudo obtener git rev-parse HEAD.');
  return r.stdout.trim();
}

/** Obtiene el SHA del commit anterior (HEAD~1) si existe, o 40 ceros. */
export function shaAnterior() {
  const r = spawnSync('git', ['rev-parse', 'HEAD~1'], { cwd: ROOT, encoding: 'utf8' });
  if (r.status !== 0) return '0000000000000000000000000000000000000000';
  return r.stdout.trim();
}
