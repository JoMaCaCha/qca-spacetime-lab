# Security Policy

## Scope & Architecture

**QCA Spacetime Lab** is a static, client-side scientific web application (`index.html`, `styles/`, `js/`, plus compiled Rust/WebAssembly SIMD artifacts in `pkg/`) paired with local native Rust CLI tools (`qsu_cli`) and standalone Python verification scripts.

- The `pkg/` WebAssembly bundle (`pkg/qca_spacetime_lab.js` and `pkg/qca_spacetime_lab_bg.wasm`) is **not committed to source control**; it is generated deterministically at local build time (`node scripts/build_wasm.mjs`, using `[profile.wasm-release]` + `wasm-opt`) and in GitHub Actions CI before deploying to GitHub Pages.
- The web laboratory runs **100 % locally and offline** in the user's browser with a strict Content Security Policy (CSP): no third-party CDN scripts, external fonts, remote API calls, or eval/inline script execution.
- It has **no backend server, no authentication, no user accounts, no database, and no tracking/analytics**.
- Only a lightweight UI language preference (`qca_lang`: `en` or `es`) is stored in browser `localStorage`.

## Recommended HTTP Security Headers (Self-Hosting / Reverse Proxy)

`index.html` ships a `<meta http-equiv="Content-Security-Policy">` baseline for static hosts (such as GitHub Pages) that do not allow custom response headers. Under CSP3, `frame-ancestors` is ignored inside `<meta>` tags, and Dedicated Web Workers loaded by URL (`js/worker.js`) do **not** inherit the document's `<meta>` CSP. When self-hosting behind Nginx, Cloudflare, Caddy, or another reverse proxy, configure the following HTTP response headers on both `index.html` and `js/worker.js`:

```http
Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; connect-src 'self'; worker-src 'self'; frame-src 'none'; frame-ancestors 'none'; media-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'
X-Content-Type-Options: nosniff
Referrer-Policy: no-referrer
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Resource-Policy: same-origin
```

## Supported Versions

Security fixes are applied to the latest release on the `main` branch:

| Version | Supported |
| --- | --- |
| `1.1.x` (latest) | Yes |
| `< 1.1.0` | No |

## Reporting a Vulnerability

If you discover a security vulnerability (for example, in a Rust/WebAssembly dependency, GitHub Actions workflow, or XSS/injection vector in `index.html`), please report it privately rather than opening a public issue:

- **Email:** `johan.m.cabrera.ch@gmail.com`
- **Subject line:** `[Security] QCA Spacetime Lab — <short summary>`

Please include a clear description of the issue and minimal reproduction steps. You can expect an initial acknowledgment within 5 business days.
