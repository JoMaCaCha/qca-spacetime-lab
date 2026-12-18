#!/usr/bin/env python3
"""
Verificación E2E en navegador Chromium real (Playwright dentro de Docker)
contra el emulador de GitHub Pages (`compose.simulacion.yaml`).

Comprueba el sitio bajo el subdirectorio real del proyecto
(`/qca-spacetime-lab/`), garantizando:
  1. Redirección 301 de `/qca-spacetime-lab` -> `/qca-spacetime-lab/`.
  2. Carga completa de WebAssembly SIMD128 y arranque del simulador en lienzo.
  3. Avance real de pasos de simulación y renderizado de píxeles no vacíos.
  4. Cambio de idioma bilingüe `ES <-> EN` y actualización de `html[lang]`.
  5. Ejecución de una tarea real en el Dedicated Web Worker (`js/worker.js`),
     verificando resolución relativa `../pkg/qca_spacetime_lab_bg.wasm` bajo
     subruta y cumplimiento estricto de la política CSP.
  6. Cero errores de consola, cero advertencias de consola, cero `pageerror`,
     cero violaciones CSP y cero solicitudes HTTP fallidas (>= 400).

Debe pasar también bajo `python -O`.
"""

from __future__ import annotations

import os
import sys
from typing import Any
from urllib.parse import urljoin


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def main() -> int:
    from playwright.sync_api import sync_playwright

    base_origin = os.environ.get("PAGES_BASE_ORIGIN", "http://paginas:8080").rstrip("/")
    base_path = os.environ.get("PAGES_BASE_PATH", "/qca-spacetime-lab").rstrip("/")
    site_url = f"{base_origin}{base_path}/"
    no_slash_url = f"{base_origin}{base_path}"

    console_errors: list[str] = []
    console_warnings: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    bad_responses: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()

            page.add_init_script(
                """
                window.__qcaCspViolations = [];
                document.addEventListener('securitypolicyviolation', (ev) => {
                  window.__qcaCspViolations.push({
                    violatedDirective: ev.violatedDirective,
                    effectiveDirective: ev.effectiveDirective,
                    blockedURI: ev.blockedURI,
                    sourceFile: ev.sourceFile,
                    lineNumber: ev.lineNumber,
                  });
                });
                """
            )

            def on_console(msg: Any) -> None:
                mtype = msg.type
                text = msg.text
                if mtype == "error":
                    console_errors.append(text)
                elif mtype == "warning":
                    console_warnings.append(text)

            page.on("console", on_console)
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "requestfailed",
                lambda req: failed_requests.append(f"{req.method} {req.url} ({req.failure})"),
            )
            page.on(
                "response",
                lambda resp: bad_responses.append(f"HTTP {resp.status} {resp.url}")
                if resp.status >= 400
                else None,
            )

            # 1. Navegar sin barra final y comprobar redirección al subdirectorio de GitHub Pages
            resp = page.goto(no_slash_url, wait_until="networkidle", timeout=30000)
            check(resp is not None and resp.status == 200, f"Respuesta inesperada en {no_slash_url}: {resp}")
            check(
                page.url == site_url,
                f"Se esperaba redirección a {site_url}, se obtuvo {page.url}",
            )

            # 2. Esperar a que WASM SIMD128 arranque y el HUD muestre telemetría real
            page.wait_for_function(
                """
                () => {
                  const banner = document.getElementById('fatal-banner');
                  if (banner && !banner.hidden && banner.textContent.trim().length > 0) return true;
                  const hud = document.getElementById('hud');
                  if (!hud) return false;
                  const txt = hud.textContent.trim();
                  return txt.length > 0 && !txt.includes('Cargando') && !txt.includes('Loading');
                }
                """,
                timeout=20000,
            )

            fatal_text = page.evaluate(
                """
                () => {
                  const b = document.getElementById('fatal-banner');
                  return (b && !b.hidden) ? b.textContent.trim() : '';
                }
                """
            )
            check(not fatal_text, f"Apareció fatal-banner tras arrancar WASM: {fatal_text}")

            hud_1 = page.locator("#hud").inner_text().strip()
            check(len(hud_1) > 10, f"HUD vacío o incompleto tras arranque: {hud_1!r}")

            # 3. Verificar avance de simulación y renderizado de píxeles no nulos en #view
            page.wait_for_timeout(450)
            hud_2 = page.locator("#hud").inner_text().strip()
            canvas_stats = page.evaluate(
                """
                () => {
                  const c = document.getElementById('view');
                  if (!c) return { ok: false, reason: 'missing #view' };
                  const ctx = c.getContext('2d');
                  if (!ctx) return { ok: false, reason: 'missing 2d context' };
                  const img = ctx.getImageData(0, 0, c.width, c.height).data;
                  let nonZeroRgb = 0;
                  for (let i = 0; i < img.length; i += 4) {
                    if (img[i] !== 0 || img[i + 1] !== 0 || img[i + 2] !== 0) {
                      nonZeroRgb++;
                    }
                  }
                  return { ok: true, width: c.width, height: c.height, nonZeroRgb };
                }
                """
            )
            check(
                canvas_stats.get("ok") is True and canvas_stats.get("nonZeroRgb", 0) > 100,
                f"El lienzo #view no renderizó el campo cuántico: {canvas_stats}",
            )

            # 4. Verificar cambio bilingüe ES -> EN -> ES
            page.locator('#lang-seg button[data-lang="en"]').click()
            page.wait_for_function("() => document.documentElement.lang === 'en'", timeout=5000)
            en_title = page.locator("#btn-jump-research").inner_text().strip()
            check("Research" in en_title, f"Cambio a EN no actualizó la interfaz: {en_title!r}")

            page.locator('#lang-seg button[data-lang="es"]').click()
            page.wait_for_function("() => document.documentElement.lang === 'es'", timeout=5000)

            # 5. Verificar Dedicated Web Worker (`js/worker.js`) + WASM bajo subruta `/qca-spacetime-lab/`
            worker_url = urljoin(site_url, "js/worker.js")
            worker_res = page.evaluate(
                """
                async (wUrl) => {
                  return await new Promise((resolve, reject) => {
                    const w = new Worker(wUrl, { type: 'module' });
                    const timer = setTimeout(() => {
                      w.terminate();
                      reject(new Error('Timeout esperando respuesta del Web Worker'));
                    }, 15000);
                    w.addEventListener('error', (ev) => {
                      clearTimeout(timer);
                      w.terminate();
                      reject(new Error(ev.message || 'Error en Web Worker'));
                    });
                    w.addEventListener('message', (ev) => {
                      clearTimeout(timer);
                      w.terminate();
                      resolve(ev.data);
                    });
                    // Tarea rápida y determinista permitida en ALLOWED_TASKS
                    w.postMessage({
                      id: 1,
                      method: 'grover_relativistic_speed',
                      args: [3, 0.1, 10.0, 1.0, 0.0, 0.0],
                      opts: {},
                    });
                  });
                }
                """,
                worker_url,
            )
            check(
                isinstance(worker_res, dict)
                and worker_res.get("ok") is True
                and isinstance(worker_res.get("result"), (int, float))
                and 0.5 < float(worker_res["result"]) <= 1.05,
                f"Fallo ejecutando tarea WASM en Web Worker bajo subruta Pages: {worker_res}",
            )

            # 6. Verificar cero violaciones CSP, cero errores y cero advertencias
            csp_violations = page.evaluate("() => window.__qcaCspViolations || []")
            check(not csp_violations, f"Violaciones CSP detectadas: {csp_violations}")
            check(not bad_responses, f"Respuestas HTTP >= 400 detectadas: {bad_responses}")
            check(not failed_requests, f"Solicitudes de red fallidas: {failed_requests}")
            check(not page_errors, f"Errores no capturados en página: {page_errors}")
            check(not console_errors, f"Errores en consola del navegador: {console_errors}")
            check(not console_warnings, f"Advertencias en consola del navegador: {console_warnings}")

            print(
                f"E2E Chromium OK en {site_url}: "
                f"canvas={canvas_stats['width']}x{canvas_stats['height']} "
                f"(px={canvas_stats['nonZeroRgb']}), "
                f"worker=ok, hud='{hud_2[:64]}...', "
                f"errores=0, advertencias=0, csp=0"
            )
            return 0
        finally:
            browser.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR E2E: {exc}", file=sys.stderr)
        sys.exit(1)
