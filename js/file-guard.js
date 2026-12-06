// Classic (non-module) guard executed even under file:// where ES modules are blocked by CORS.
(function () {
  if (typeof window === 'undefined' || !window.location || window.location.protocol !== 'file:') {
    return;
  }
  function showFileProtocolError() {
    if (!document.body) return;
    var root = document.createElement('div');
    root.className = 'boot-err';

    var h2 = document.createElement('h2');
    h2.textContent = 'No se puede abrir directamente como archivo local (file://) / Cannot run directly from file://';

    var pEs = document.createElement('p');
    pEs.textContent = 'Has abierto index.html directamente desde file://. Los navegadores bloquean los módulos ES, Web Workers y WebAssembly por CORS en file://. Ejecútalo desde un servidor HTTP local (por ejemplo: python -m http.server 8000 en esta carpeta) y abre http://localhost:8000.';

    var pEn = document.createElement('p');
    pEn.className = 'boot-err-en';
    pEn.textContent = 'You opened index.html directly via file://. Browsers block ES modules, Web Workers, and WebAssembly over file:// due to CORS. Serve this folder over HTTP (e.g. python -m http.server 8000) and open http://localhost:8000.';

    root.append(h2, pEs, pEn);
    document.body.replaceChildren(root);
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', showFileProtocolError, { once: true });
  } else {
    showFileProtocolError();
  }
})();
