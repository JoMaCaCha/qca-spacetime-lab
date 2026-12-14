// Facade registering all 143 computational physics experiments in canonical order.

import { createExperimentHelpers } from './experiments/helpers.js';
import { registerSolitonsGravity } from './experiments/solitons-gravity.js';
import { registerVorticesDiracEm } from './experiments/vortices-dirac-em.js';
import { registerYangMills } from './experiments/yang-mills.js';
import { registerHiggsWalls } from './experiments/higgs-walls.js';
import { registerDirac3dWeylLight } from './experiments/dirac3d-weyl-light.js';
import { registerSmPairs } from './experiments/sm-pairs.js';
import { registerWilsonSkyrmeAnalog } from './experiments/wilson-skyrme-analog.js';
import { registerOpenQuantumMps } from './experiments/open-quantum-mps.js';
import { registerResearchPathways } from './experiments/research-pathways.js';

export function registerExperiments(api) {
  const helpers = createExperimentHelpers(api);
  registerSolitonsGravity(api, helpers);
  registerVorticesDiracEm(api, helpers);
  registerYangMills(api, helpers);
  registerHiggsWalls(api, helpers);
  registerDirac3dWeylLight(api, helpers);
  registerSmPairs(api, helpers);
  registerWilsonSkyrmeAnalog(api, helpers);
  registerOpenQuantumMps(api, helpers);
  registerResearchPathways(api, helpers);
}
