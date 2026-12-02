// Shared helpers used across multiple experiment submodules.

import { $, minImage } from '../utils.js';

export const MS2 = 2 * Math.tan(0.5);
export const MS3 = 3 * Math.tan(0.5);

export function createExperimentHelpers(api) {
  const { Universe } = api;

  function tracker(u, x, y, z, win) {
    const t = { pos: [x, y, z], un: [x, y, z] };
    t.update = () => {
      const dims = [u.width(), u.height(), u.depth()];
      const dim = u.dim();
      const np = t.pos.slice();
      for (let a = 0; a < dim; a++) np[a] = u.centroid_window(a, t.pos[0], t.pos[1], t.pos[2], win, 2);
      for (let a = 0; a < dim; a++) t.un[a] += minImage(np[a] - t.pos[a], dims[a]);
      t.pos = np;
      return t.un;
    };
    return t;
  }

  function auxUniverse(w, h, d, m = 0.5, g = 0.1) {
    const a = new Universe(w, h, d, m, g, 1);
    a.set_neighbor_coupling(0);
    a.set_capacity(0);
    return a;
  }

  function setEMUI(mode, q, kappa, s) {
    $('em-mode').value = String(mode);
    $('s-subs').value = s;
    $('o-subs').textContent = s;
    $('s-q').value = q;
    $('o-q').textContent = q.toFixed(4);
    $('s-cgam').value = Math.sqrt(kappa);
    $('o-cgam').textContent = Math.sqrt(kappa).toFixed(2);
  }

  function emOn(u, mode, q, kappa, s = 1) {
    u.set_field_substeps(s);
    u.set_em(mode, q, kappa);
    setEMUI(mode, q, kappa, s);
    return u;
  }

  /** Auxiliary off-screen universe initialized to a given scenario. */
  function auxScenario(W, H, D, sc, m) {
    const u = new Universe(W, H, D, m, 0, 1);
    try {
      u.set_scenario(sc);
      u.set_mass(m);
      return u;
    } catch (err) {
      u.free();
      throw err;
    }
  }

  return { tracker, auxUniverse, MS2, MS3, setEMUI, emOn, auxScenario };
}
