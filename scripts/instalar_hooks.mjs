#!/usr/bin/env node
// ---------------------------------------------------------------------------
// Instala, consulta o desinstala los hooks de Git del repositorio (`.githooks`)
// mediante `git config core.hooksPath .githooks`.
//
// Uso:
//   node scripts/instalar_hooks.mjs                # activa `.githooks/pre-push`
//   node scripts/instalar_hooks.mjs --estado       # muestra la configuración actual
//   node scripts/instalar_hooks.mjs --desinstalar  # restaura los hooks por defecto de Git
// ---------------------------------------------------------------------------

import { spawnSync } from 'node:child_process';
import { chmodSync, existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const RUTA_HOOK = path.join(ROOT, '.githooks', 'pre-push');

function git(args) {
  return spawnSync('git', args, { cwd: ROOT, encoding: 'utf8' });
}

function estadoActual() {
  const r = git(['config', '--local', '--get', 'core.hooksPath']);
  return r.status === 0 ? r.stdout.trim() : '';
}

function main(argv) {
  const arg = argv[0] ?? '';

  if (arg === '--help' || arg === '-h') {
    console.log(
      'Uso: node scripts/instalar_hooks.mjs [--estado | --desinstalar]\n'
      + 'Activa `.githooks/pre-push` para validar localmente antes de cada `git push` a `main`.',
    );
    return;
  }

  if (arg === '--estado') {
    const actual = estadoActual();
    if (actual === '.githooks') {
      console.log('Hooks locales ACTIVOS: core.hooksPath = .githooks (.githooks/pre-push).');
    } else if (actual) {
      console.log(`Hooks locales configurados en otra ruta: core.hooksPath = ${actual}`);
    } else {
      console.log('Hooks locales INACTIVOS (core.hooksPath no configurado). Ejecute `node scripts/instalar_hooks.mjs` para activarlos.');
    }
    return;
  }

  if (arg === '--desinstalar') {
    const actual = estadoActual();
    if (!actual) {
      console.log('Los hooks locales ya estaban desactivados.');
      return;
    }
    const r = git(['config', '--local', '--unset', 'core.hooksPath']);
    if (r.status !== 0) {
      throw new Error(`No se pudo limpiar core.hooksPath: ${r.stderr}`);
    }
    console.log('Hooks locales desactivados (core.hooksPath restaurado).');
    return;
  }

  if (arg !== '') {
    throw new Error(`Opción desconocida: ${arg} (use --estado o --desinstalar).`);
  }

  if (!existsSync(RUTA_HOOK)) {
    throw new Error(`No se encontró ${RUTA_HOOK}.`);
  }
  const contenido = readFileSync(RUTA_HOOK, 'utf8');
  if (contenido.includes('\r')) {
    throw new Error('.githooks/pre-push contiene saltos CRLF; conviértalo a LF para compatibilidad con sh/Git Bash.');
  }
  if (process.platform !== 'win32') {
    chmodSync(RUTA_HOOK, 0o755);
  }

  const r = git(['config', '--local', 'core.hooksPath', '.githooks']);
  if (r.status !== 0) {
    throw new Error(`No se pudo configurar core.hooksPath: ${r.stderr}`);
  }
  console.log('Hooks locales activados: `git config --local core.hooksPath .githooks`.');
  console.log('Al hacer `git push` hacia `main`, se ejecutará automáticamente `scripts/pre_push.mjs`.');
  console.log('Modos disponibles: QCA_PREPUSH_MODO=completo (predeterminado) | rapido | docker');
}

function isDirectEntry() {
  if (!process.argv[1]) return false;
  return import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
}

if (isDirectEntry()) {
  try {
    main(process.argv.slice(2));
  } catch (err) {
    console.error(`ERROR: ${err instanceof Error ? err.message : String(err)}`);
    process.exitCode = 1;
  }
}
