// Strict static allowlist of WebAssembly methods executable in the Web Worker.
// Return layouts are defined solely here — never trusted from client message options.

export const ALLOWED_TASKS = Object.freeze({
  // Interactive tools & Phase 10/11 heavy analyses
  skyrme_radial_quantization: Object.freeze({ mode: 'fixedPtr', len: 7 }),
  chiral_mode_counts: Object.freeze({ mode: 'typedArray' }),
  vortex_radial_bdg: Object.freeze({ mode: 'fixedPtr', len: 2 }),
  unruh_occupations: Object.freeze({ mode: 'fixedPtr', len: 20 }),
  unruh_entanglement_spectrum: Object.freeze({ mode: 'typedArray' }),
  bdg_power_rate: Object.freeze({ mode: 'scalar', allowedSetup: Object.freeze(['acoustic_strip_init']) }),

  // Phase 10 (Wilson–Dirac 3D)
  twd_pair_rate_higgs: Object.freeze({ mode: 'scalar' }),
  twd_landau_zener: Object.freeze({ mode: 'scalar' }),
  twd_homogeneous_run: Object.freeze({ mode: 'prefixPtr', hdr: 1, countIdx: 0, stride: 2 }),
  twd_anomaly_run: Object.freeze({ mode: 'scalar' }),

  // Phase 11–13
  thomas_fermi_radial: Object.freeze({ mode: 'fixedPtr', len: 5 }),
  thomas_fermi_profiles: Object.freeze({ mode: 'typedArray' }),
  discover_envelope_equation: Object.freeze({ mode: 'typedArrayOrPtr', len: 14 }),
  envelope_eft_complexity: Object.freeze({ mode: 'typedArrayOrPtr', len: 7 }),

  // Phase 14–15 (Open quantum systems, MPS, causal sets, Lorentz, Floquet)
  false_vacuum_lockdown: Object.freeze({ mode: 'oqOut' }),
  wigner_open_oscillator: Object.freeze({ mode: 'wigner', statsLen: 11 }),
  reverse_physics_high_entropy_limit: Object.freeze({ mode: 'oqOut' }),
  reverse_physics_hilbert_topology: Object.freeze({ mode: 'typedArray' }),
  reverse_physics_lindblad_measurement: Object.freeze({ mode: 'oqOut' }),
  gaussian_desqueezing_run: Object.freeze({ mode: 'prefixPtr', hdr: 7, countIdx: 6, stride: 4 }),
  gaussian_same_purity_comparison: Object.freeze({ mode: 'typedArray' }),
  analog_bogoliubov_entanglement: Object.freeze({ mode: 'typedArray' }),
  vacuum_polarization_spectrum: Object.freeze({ mode: 'typedArray' }),
  kramers_kronig_vp_check: Object.freeze({ mode: 'typedArray' }),
  pair_rate_zprime: Object.freeze({ mode: 'typedArray' }),
  mps_schwinger_confinement: Object.freeze({ mode: 'typedArray' }),
  mps_schwinger_string_breaking: Object.freeze({ mode: 'oqOut' }),
  collins_one_loop_lv: Object.freeze({ mode: 'typedArray' }),
  mps_interacting_velocity: Object.freeze({ mode: 'typedArray' }),
  causal_set_lorentz_test: Object.freeze({ mode: 'fixedPtr', len: 7 }),
  dynamic_graph_walk_test: Object.freeze({ mode: 'oqOut' }),
  scan_3d_lightlike_walk: Object.freeze({ mode: 'typedArray' }),
  search_3d_lightlike_doublers: Object.freeze({ mode: 'typedArray' }),
  discover_discrete_floquet_map: Object.freeze({ mode: 'typedArray' }),
  fermion_cpt_lorentz_bounds: Object.freeze({ mode: 'typedArray' }),

  // Phase 16–20 (Research platform & Pathways A–C)
  spin2_emergent_gravity_check: Object.freeze({ mode: 'typedArray' }),
  noncubic_lattice_lv_map: Object.freeze({ mode: 'typedArray' }),
  dmrg_xxz_cft_scaling: Object.freeze({ mode: 'oqOut' }),
  two_species_lorentz_rg_study: Object.freeze({ mode: 'oqOut' }),
  causal_set_bd_mc: Object.freeze({ mode: 'oqOut' }),
  lattice_su2_4d_mc: Object.freeze({ mode: 'oqOut' }),
  real_catalog_lv_likelihood: Object.freeze({ mode: 'oqOut' }),
  chiral_4comp_kaplan_sen_test: Object.freeze({ mode: 'oqOut' }),
  study1_two_species_lorentz_phases: Object.freeze({ mode: 'oqOut' }),
  study2_3d_qca_triple_classification: Object.freeze({ mode: 'oqOut' }),
  study3_causal_set_matter_backreaction: Object.freeze({ mode: 'oqOut' }),
  via_a_realspace_n4_qca: Object.freeze({ mode: 'oqOut' }),
  via_b_causal_pt_scaling: Object.freeze({ mode: 'oqOut' }),
  via_c_schwinger2f_lorentz: Object.freeze({ mode: 'oqOut' }),
  via_a_chiral_kaplan_sen_n4: Object.freeze({ mode: 'oqOut' }),
  via_b_adaptive_fss: Object.freeze({ mode: 'oqOut' }),
  via_c_continuum_and_scaling: Object.freeze({ mode: 'oqOut' }),
  via_a_coupled_yee4_3d: Object.freeze({ mode: 'oqOut' }),
  via_b_wl_and_matter_sweep: Object.freeze({ mode: 'oqOut' }),
  via_c_tdvp_and_bkt_diagram: Object.freeze({ mode: 'oqOut' }),
});

/** Bounds-checked f64 copy from WASM linear memory. */
export function readF64Checked(memBuf, ptr, len) {
  if (!Number.isInteger(len) || len < 0 || len > 10_000_000) {
    throw new RangeError(`Invalid output length: ${len}`);
  }
  if (len === 0) return new Float64Array(0);
  const bytes = len * 8;
  if (!Number.isInteger(ptr) || ptr <= 0 || (ptr & 7) !== 0 || ptr + bytes > memBuf.byteLength) {
    throw new RangeError(`Out-of-bounds WASM pointer read: ptr=${ptr}, bytes=${bytes}, mem=${memBuf.byteLength}`);
  }
  return new Float64Array(memBuf, ptr, len).slice();
}

/** Validates and executes an allowlisted task on Universe `u` using WASM memory `mem`. */
export function executeAllowedTask(u, mem, method, args = [], opts = {}) {
  if (typeof method !== 'string' || !Object.prototype.hasOwnProperty.call(ALLOWED_TASKS, method)) {
    throw new Error(`Disallowed worker task: ${String(method)}`);
  }
  if (!Array.isArray(args)) {
    throw new Error('Worker task arguments must be an array');
  }
  const task = ALLOWED_TASKS[method];

  if (opts && opts.setup !== undefined) {
    if (!task.allowedSetup || !Array.isArray(opts.setup) || opts.setup.length > 2) {
      throw new Error(`Disallowed setup for worker task: ${method}`);
    }
    for (const step of opts.setup) {
      if (!Array.isArray(step) || step.length < 1 || step.length > 2) {
        throw new Error('Invalid worker setup step');
      }
      const [sName, sArgs = []] = step;
      if (typeof sName !== 'string' || !task.allowedSetup.includes(sName) || typeof u[sName] !== 'function') {
        throw new Error(`Disallowed worker setup method: ${String(sName)}`);
      }
      if (!Array.isArray(sArgs) || !sArgs.every((v) => typeof v === 'number' && Number.isFinite(v))) {
        throw new Error(`Invalid setup arguments for ${sName}`);
      }
      u[sName](...sArgs);
    }
  }

  if (typeof u[method] !== 'function') {
    throw new Error(`Missing WASM method: ${method}`);
  }

  const res = u[method](...args);
  const buf = mem.buffer;

  switch (task.mode) {
    case 'scalar':
      return { out: res, transfer: [] };

    case 'typedArray': {
      const copy = ArrayBuffer.isView(res) ? res.slice() : new Float64Array(0);
      return { out: copy, transfer: [copy.buffer] };
    }

    case 'typedArrayOrPtr': {
      const copy = ArrayBuffer.isView(res)
        ? res.slice()
        : readF64Checked(buf, res, task.len);
      return { out: copy, transfer: [copy.buffer] };
    }

    case 'fixedPtr': {
      const copy = readF64Checked(buf, res, task.len);
      return { out: copy, transfer: [copy.buffer] };
    }

    case 'oqOut': {
      const len = u.open_quantum_out_len();
      const copy = readF64Checked(buf, res, len);
      return { out: copy, transfer: [copy.buffer] };
    }

    case 'prefixPtr': {
      const head = readF64Checked(buf, res, task.hdr);
      const count = Math.floor(head[task.countIdx]);
      if (!Number.isFinite(count) || count < 0 || count > 10_000_000) {
        throw new Error(`Invalid prefixed output length: ${count}`);
      }
      const total = task.hdr + task.stride * count;
      const copy = readF64Checked(buf, res, total);
      return { out: copy, transfer: [copy.buffer] };
    }

    case 'wigner': {
      const stats = readF64Checked(buf, res, task.statsLen);
      const ngrid = u.wigner_grid_size();
      if (!Number.isInteger(ngrid) || ngrid < 0 || ngrid > 2048) {
        throw new Error(`Invalid Wigner grid size: ${ngrid}`);
      }
      const gridPtr = u.wigner_grid_ptr();
      const grid = ngrid > 0 ? readF64Checked(buf, gridPtr, ngrid * ngrid) : new Float64Array(0);
      return {
        out: { stats, ngrid, grid },
        transfer: [stats.buffer, grid.buffer],
      };
    }

    default:
      throw new Error(`Unsupported task mode: ${task.mode}`);
  }
}
