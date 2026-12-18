// Modular frontend & infrastructure test suite (05_simulacion_docker.test.mjs)
// Verifies the GitHub deployment Docker simulation helpers, workflow hardening,
// and Compose / Nginx / Dockerfile security invariants without requiring Docker.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import { ROOT } from '../test_helpers.mjs';
import {
  IMAGENES_FIJAS,
  evaluarCondicionIf,
  expandirExpresiones,
  extraerVersionesRepositorio,
  parsearArchivoClaveValor,
  recursosEjecutor,
  recursosPorShard,
  resolverMatriz,
} from '../apoyo/ejecutor.mjs';
import {
  SHA_CERO,
  clasificarCambiosLocales,
  construirPlanPrePush,
  parsearLineasPrePush,
} from '../pre_push.mjs';

test('Simulación Docker: extraerVersionesRepositorio sincroniza rust-toolchain, Cargo.toml, Cargo.lock y ci.yml', () => {
  const v = extraerVersionesRepositorio(ROOT);
  assert.match(v.rustToolchain, /^\d+\.\d+\.\d+$/);
  assert.match(v.rustMsrv, /^\d+\.\d+(?:\.\d+)?$/);
  assert.match(v.wasmBindgen, /^\d+\.\d+\.\d+$/);
  assert.match(v.nodeMajor, /^\d+$/);
  assert.match(v.pythonVersion, /^\d+\.\d+$/);
  assert.match(v.cargoAudit, /^\d+\.\d+\.\d+$/);
  assert.match(v.cargoNextest, /^\d+\.\d+\.\d+$/);
  assert.match(v.wasmPack, /^\d+\.\d+\.\d+$/);
});

test('Simulación Docker: parsearArchivoClaveValor soporta clave=valor y heredoc multilínea', () => {
  const parsed = parsearArchivoClaveValor(
    'rust=true\npython=false\nmsg<<EOF\nlinea 1\nlinea 2\nEOF\nempty=\n',
  );
  assert.deepEqual(parsed, {
    rust: 'true',
    python: 'false',
    msg: 'linea 1\nlinea 2',
    empty: '',
  });
  assert.throws(() => parsearArchivoClaveValor('broken<<EOF\nsin cerrar\n'), /sin cerrar/);
  assert.throws(() => parsearArchivoClaveValor('sin_igual'), /inválida/);
});

test('Simulación Docker: expandirExpresiones y evaluarCondicionIf reproducen la lógica de ci.yml', () => {
  const ctx = {
    github: {
      ref: 'refs/heads/main',
      event_name: 'push',
      sha: 'abc123',
      event: { before: '0000000000000000000000000000000000000000', pull_request: {} },
    },
    inputs: { full_test_suite: true },
    needs: {
      'detect-changes': { result: 'success', outputs: { rust: 'true', full_rust: 'true', msrv: 'true' } },
      'rust-tests': { result: 'success', outputs: {} },
      'msrv-check': { result: 'skipped', outputs: {} },
      'python-independent-verification': { result: 'success', outputs: {} },
      'wasm-build-and-pages': { result: 'success', outputs: {} },
    },
    steps: {
      wb_ver: { outputs: { version: '0.2.129' } },
    },
  };

  assert.equal(
    expandirExpresiones('wasm-pack@0.15.2,wasm-bindgen-cli@${{ steps.wb_ver.outputs.version }}', ctx),
    'wasm-pack@0.15.2,wasm-bindgen-cli@0.2.129',
  );
  assert.equal(expandirExpresiones('${{ github.event.pull_request.base.sha }}', ctx), '');
  assert.throws(() => expandirExpresiones('${{ secrets.NO_EXISTE }}', ctx), /sin valor/);

  const deployCond = `
    always() &&
    !cancelled() &&
    needs.detect-changes.result == 'success' &&
    needs.wasm-build-and-pages.result == 'success' &&
    (needs.rust-tests.result == 'success' || needs.rust-tests.result == 'skipped') &&
    (needs.msrv-check.result == 'success' || needs.msrv-check.result == 'skipped') &&
    (needs.python-independent-verification.result == 'success' || needs.python-independent-verification.result == 'skipped') &&
    github.ref == 'refs/heads/main' &&
    (github.event_name == 'push' || (github.event_name == 'workflow_dispatch' && needs.detect-changes.outputs.full_rust == 'true'))
  `;
  assert.equal(evaluarCondicionIf(deployCond, ctx), true);

  const ctxPr = { ...ctx, github: { ...ctx.github, event_name: 'pull_request' } };
  assert.equal(evaluarCondicionIf(deployCond, ctxPr), false);
});

test('Simulación Docker: recursosEjecutor calcula límites publico/privado con cpuset y cota segura de RAM', () => {
  const pub = recursosEjecutor('publico', { ncpu: 16, memBytes: 14 * 1024 ** 3 });
  assert.equal(pub.cpuset, '0-3');
  assert.equal(pub.memoriaGb, 13);
  assert.deepEqual(pub.args, ['--cpuset-cpus', '0-3', '--memory', '13g']);

  const priv = recursosEjecutor('privado', { ncpu: 16, memBytes: 14 * 1024 ** 3 });
  assert.equal(priv.cpuset, '0-1');
  assert.equal(priv.memoriaGb, 8);
  assert.throws(() => recursosEjecutor('desconocido', { ncpu: 4, memBytes: 8 * 1024 ** 3 }), /desconocido/);
});

test('Simulación Docker: endurecimiento de Dockerfile, compose.simulacion.yaml, nginx.conf y .github/', () => {
  // Todas las imágenes auxiliares fijadas por digest sha256
  for (const [nombre, img] of Object.entries(IMAGENES_FIJAS)) {
    assert.match(img, /@sha256:[0-9a-f]{64}$/, `IMAGENES_FIJAS.${nombre} debe estar fijada por digest sha256`);
  }

  const dockerfile = fs.readFileSync(path.join(ROOT, 'docker', 'ejecutor', 'Dockerfile'), 'utf8');
  assert.match(dockerfile, /^FROM ubuntu:24\.04@sha256:[0-9a-f]{64}$/m, 'Dockerfile debe fijar ubuntu:24.04 por digest');
  assert.ok(dockerfile.includes('SHELL ["/bin/bash", "-euo", "pipefail", "-c"]'), 'Dockerfile debe activar pipefail');
  assert.ok(dockerfile.includes('USER 1000:1000'), 'Dockerfile debe ejecutarse como usuario numérico sin privilegios 1000:1000 (runner)');
  assert.ok(dockerfile.includes('sha256sum -c -'), 'Dockerfile debe verificar SHA-256 de Node.js');

  const dockerfileE2e = fs.readFileSync(path.join(ROOT, 'docker', 'e2e', 'Dockerfile'), 'utf8');
  assert.match(
    dockerfileE2e,
    /^FROM mcr\.microsoft\.com\/playwright\/python:v1\.62\.0-jammy@sha256:[0-9a-f]{64}$/m,
    'docker/e2e/Dockerfile debe fijar la imagen de Playwright por digest',
  );
  assert.ok(dockerfileE2e.includes('USER 1000:1000'), 'docker/e2e/Dockerfile debe ejecutarse como usuario numérico 1000:1000');

  const compose = fs.readFileSync(path.join(ROOT, 'compose.simulacion.yaml'), 'utf8');
  assert.ok(!/^version:/m.test(compose), 'compose.simulacion.yaml no debe usar clave obsoleta version:');
  assert.ok(compose.includes('nginxinc/nginx-unprivileged:1.30-alpine@sha256:'), 'compose debe fijar nginx-unprivileged por digest');
  assert.ok(compose.includes('read_only: true'), 'compose debe montar rootfs read_only');
  assert.ok(compose.includes('no-new-privileges:true'), 'compose debe activar no-new-privileges');
  assert.ok(compose.includes('- ALL'), 'compose debe retirar todas las capacidades (cap_drop: ALL)');
  assert.ok(compose.includes('healthcheck:'), 'compose debe declarar healthcheck');

  const nginx = fs.readFileSync(path.join(ROOT, 'docker', 'paginas', 'nginx.conf'), 'utf8');
  assert.ok(nginx.includes('listen 8080;'), 'nginx sin privilegios debe escuchar en 8080');
  assert.ok(nginx.includes('server_tokens off;'), 'nginx debe ocultar versión');
  assert.ok(nginx.includes('location = /qca-spacetime-lab'), 'nginx debe emular redirección 301 de subruta GitHub Pages');
  assert.ok(nginx.includes('location /qca-spacetime-lab/'), 'nginx debe servir bajo /qca-spacetime-lab/');
  assert.ok(!/\btypes\s*\{[^}]*\bwasm\b/.test(nginx), 'nginx no debe redeclarar extensión wasm duplicando mime.types');

  const dependabot = fs.readFileSync(path.join(ROOT, '.github', 'dependabot.yml'), 'utf8');
  assert.ok(dependabot.includes('cooldown:') && dependabot.includes('default-days: 7'), 'dependabot.yml debe configurar cooldown de 7 días');

  const ciYml = fs.readFileSync(path.join(ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
  assert.ok(ciYml.includes('scripts/ci_local.mjs') && ciYml.includes('scripts/simular_despliegue.mjs'), 'ci.yml debe comprobar sintaxis de scripts de simulación');
  assert.ok(ciYml.includes('scripts/pre_push.mjs') && ciYml.includes('scripts/instalar_hooks.mjs'), 'ci.yml debe comprobar sintaxis de scripts pre-push');
  assert.ok(ciYml.includes('scripts/apoyo/e2e_paginas.py'), 'ci.yml debe comprobar sintaxis de e2e_paginas.py');
  assert.ok(ciYml.includes('cargo nextest archive --cargo-profile ci-test'), 'ci.yml debe compilar y archivar una sola vez con [profile.ci-test]');
  assert.ok(ciYml.includes('--partition "slice:${SHARD}/4"'), 'ci.yml debe particionar la suite Rust completa en 4 shards paralelos');
  assert.ok(ciYml.includes('retention-days: 1'), 'el artefacto intermedio de pruebas Rust debe expirar en 1 día');
});

test('Optimización CI: resolverMatriz, recursosPorShard, [profile.ci-test] y .config/nextest.toml', () => {
  const ctx4 = {
    needs: { 'detect-changes': { outputs: { rust_shards: '[1,2,3,4]' } } },
  };
  const m4 = resolverMatriz({ matrix: { shard: '${{ fromJson(needs.detect-changes.outputs.rust_shards) }}' } }, ctx4);
  assert.deepEqual(m4, [{ shard: 1 }, { shard: 2 }, { shard: 3 }, { shard: 4 }]);

  const ctx1 = {
    needs: { 'detect-changes': { outputs: { rust_shards: '[1]' } } },
  };
  const m1 = resolverMatriz({ matrix: { shard: '${{ fromJson(needs.detect-changes.outputs.rust_shards) }}' } }, ctx1);
  assert.deepEqual(m1, [{ shard: 1 }]);

  const base = recursosEjecutor('publico', { ncpu: 16, memBytes: 14 * 1024 ** 3 });
  const s0 = recursosPorShard(base, 0, 4, { ncpu: 16 });
  const s1 = recursosPorShard(base, 1, 4, { ncpu: 16 });
  const s2 = recursosPorShard(base, 2, 4, { ncpu: 16 });
  const s3 = recursosPorShard(base, 3, 4, { ncpu: 16 });
  assert.deepEqual([s0.cpuset, s1.cpuset, s2.cpuset, s3.cpuset], ['0-3', '4-7', '8-11', '12-15']);
  assert.equal(s0.memoriaGb, 3);

  const cargoToml = fs.readFileSync(path.join(ROOT, 'Cargo.toml'), 'utf8');
  assert.match(cargoToml, /\[profile\.ci-test\][\s\S]*inherits = "release"[\s\S]*lto = false[\s\S]*codegen-units = 16/);

  const nextestToml = fs.readFileSync(path.join(ROOT, '.config', 'nextest.toml'), 'utf8');
  assert.ok(nextestToml.includes('[profile.ci]') && nextestToml.includes('fail-fast = false'));
  assert.ok(nextestToml.includes('priority = 100'), '.config/nextest.toml debe priorizar pruebas 3D largas (LPT)');
});

test('Hook local pre-push: parseo de refs, clasificación de cambios, plan determinista y fin de línea LF', () => {
  const hookRaw = fs.readFileSync(path.join(ROOT, '.githooks', 'pre-push'), 'utf8');
  assert.ok(!hookRaw.includes('\r'), '.githooks/pre-push debe usar saltos de línea LF (sin CRLF)');
  assert.ok(hookRaw.includes('node scripts/pre_push.mjs --hook'), '.githooks/pre-push debe delegar en scripts/pre_push.mjs --hook');

  const refs = parsearLineasPrePush(
    `refs/heads/main aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa refs/heads/main bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n`
    + `refs/heads/feat/x cccccccccccccccccccccccccccccccccccccccc refs/heads/feat/x ${SHA_CERO}\n`
    + `(delete) ${SHA_CERO} refs/heads/vieja dddddddddddddddddddddddddddddddddddddddd\n`,
  );
  assert.equal(refs.length, 3);
  assert.equal(refs[0].esMain, true);
  assert.equal(refs[0].esBorrado, false);
  assert.equal(refs[1].esMain, false);
  assert.equal(refs[2].esBorrado, true);

  const soloRustTest = clasificarCambiosLocales(['src/tests/phase22_p0_hardening.rs']);
  assert.equal(soloRustTest.rust, true);
  assert.equal(soloRustTest.python, false);
  assert.equal(soloRustTest.pages, true);
  assert.equal(soloRustTest.wasmCompilar, false);

  const soloJs = clasificarCambiosLocales(['js/hud.js']);
  assert.equal(soloJs.rust, false);
  assert.equal(soloJs.python, false);
  assert.equal(soloJs.pages, true);

  const soloNota = clasificarCambiosLocales(['ANALISIS.md']);
  assert.equal(soloNota.rust, false);
  assert.equal(soloNota.python, false);
  assert.equal(soloNota.pages, false);

  const planCompleto = construirPlanPrePush(soloRustTest, {
    modo: 'completo',
    tieneCargoAudit: true,
    tieneNextest: false,
    tieneWasmPack: false,
    wasmListo: true,
    pythonBin: null,
  });
  assert.ok(planCompleto.some((p) => p.args.includes('audit')), 'plan completo debe incluir cargo audit cuando está disponible');
  assert.ok(planCompleto.some((p) => p.args.includes('ci-test') && p.args.includes('--lib') && !p.args.includes('--no-default-features')), 'plan completo debe correr suite Rust completa con ci-test');

  const planRapido = construirPlanPrePush(soloRustTest, {
    modo: 'rapido',
    tieneCargoAudit: false,
    tieneNextest: true,
    tieneWasmPack: false,
    wasmListo: false,
    pythonBin: null,
  });
  assert.ok(planRapido.some((p) => p.cmd === 'cargo-nextest' && p.args.some((a) => a.includes('phase(1[89]|2[0-6])'))));

  const planDocker = construirPlanPrePush(soloRustTest, { modo: 'docker' });
  assert.equal(planDocker.length, 1);
  assert.deepEqual(planDocker[0].args, ['scripts/simular_despliegue.mjs']);
});
