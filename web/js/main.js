// CoastMind AI digital twin - application entry point.
import { loadManifest, loadScenario, slice, DataError } from './data-loader.js?v=202612021202';
import { Stage } from './scene.js?v=202612021202';
import { Terrain } from './terrain.js?v=202612021202';
import { Harbour } from './harbor.js?v=202612021202';
import { Currents, TIME_LAPSE } from './currents.js?v=202612021202';
import { Water } from './waves.js?v=202612021202';
import { drawLegend, symLimit } from './heatmap.js?v=202612021202';
import { computeTelemetry, renderTelemetry, renderAISkill, renderDredgeTable } from './telemetry.js?v=202612021202';
import { Controls } from './controls.js?v=202612021202';

const DATA_BASE = 'public/demo-data';
const statusEl = document.getElementById('status');
const infoEl = document.getElementById('overlay-info');
const legendEls = {
  canvas: document.getElementById('legend'),
  labels: { min: document.getElementById('leg-min'), max: document.getElementById('leg-max'),
    title: document.getElementById('leg-title'), note: document.getElementById('leg-note') },
};

let stage, S = null, terrain, harbour, currents, water, controls, manifest;
const cache = new Map();

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle('error', isError);
  statusEl.classList.toggle('hidden', !msg);
}

function webglAvailable() {
  try {
    const c = document.createElement('canvas');
    return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl')));
  } catch { return false; }
}

async function selectScenario(id) {
  const entry = manifest.scenarios.find((s) => s.id === id);
  if (!entry) { setStatus(`Scenario ${id} not listed in manifest`, true); return; }
  setStatus(`Loading ${id} (${(entry.size_bytes / 1e6).toFixed(1)} MB)…`);
  try {
    if (!cache.has(id)) cache.set(id, await loadScenario(DATA_BASE, entry.file));
  } catch (e) {
    setStatus(e instanceof DataError ? e.message : `Failed to load ${id}: ${e.message}`, true);
    return;
  }
  S = cache.get(id);
  for (const obj of [terrain, harbour, currents, water]) if (obj) obj.dispose();
  stage.setDomain(S.nx * S.dx, S.ny * S.dy, S.x0, S.y0);
  terrain = new Terrain(stage, S);
  harbour = new Harbour(stage, S);
  harbour.build();
  currents = new Currents(stage, S);
  water = new Water(stage, S);
  document.getElementById('scenario-desc').textContent =
    `${S.meta.description}. ${S.nx}×${S.ny} grid, ${S.dx} m cells, MORFAC ${S.time.morfac}. Synthetic model output.`;
  document.getElementById('badge-version').textContent = `v${S.meta.project_version}`;
  const models = S.ai ? Object.keys(S.ai.models) : [];
  const keep = models.includes(controls.state.model) ? controls.state.model : (S.ai ? S.ai.default_model : '');
  controls.populateModels(models, keep);
  controls.setTimeRange(S.nt);
  controls.setTicks(S.time.morph_time_s.map((v) => v / 86400));
  setStatus('');
  refresh();
}

function currentBed(st) {
  const t = st.t;
  if (st.seabed === 'initial') return { z: S.zb0, label: 'initial seabed' };
  if (st.seabed === 'ai' && S.ai && S.ai.models[st.model]) {
    const t0 = S.ai.t0_index;
    const z0 = slice(S.fields.z_b, t0, S.n);
    const dz = S.ai.models[st.model].dz;
    const z = new Float32Array(S.n);
    for (let k = 0; k < S.n; k++) z[k] = Number.isFinite(dz[k]) ? z0[k] + dz[k] : z0[k];
    return { z, label: `AI-predicted seabed (${st.model}) at t = ${(S.time.hydro_time_s[S.ai.t_end_index] / 3600).toFixed(1)} h` };
  }
  return { z: slice(S.fields.z_b, t, S.n), label: `simulated seabed at t = ${(S.time.hydro_time_s[t] / 3600).toFixed(1)} h` };
}

function colorLayer(st, z) {
  const n = S.n, wet = new Uint8Array(n);
  for (let k = 0; k < n; k++) wet[k] = S.masks.solid[k] ? 0 : 1;
  const dz = new Float32Array(n);
  for (let k = 0; k < n; k++) dz[k] = z[k] - S.zb0[k];
  const req = S.dredging ? S.dredging.required_charted_depth_m : 10.5;
  switch (st.color) {
    case 'natural':
      return { values: z, map: 'water', vmin: 0, vmax: 13, natural: true, opacity: 1.0, title: 'water depth [m]',
        note: 'Water colour shows simulated depth (turquoise = shallow, navy = deep); seabed and land in natural '
          + 'colours. White foam marks where the model wave height reaches the depth limit.' };
    case 'change': {
      const lim = symLimit(dz, wet);
      return { values: dz, map: 'brbg', vmin: -lim, vmax: lim, title: 'Δz_b [m]',
        note: 'Brown = erosion, teal = deposition, relative to the initial seabed.' };
    }
    case 'erosion': {
      const ero = new Float32Array(n), m = new Uint8Array(n);
      for (let k = 0; k < n; k++) { ero[k] = -dz[k]; m[k] = wet[k] && dz[k] < -0.01 ? 1 : 0; }
      return { values: ero, map: 'ylorrd', vmin: 0, vmax: symLimit(ero, m), mask: m, title: 'erosion [m]',
        note: 'Cells where the bed lowered by more than 1 cm. Sand colour = no significant change.' };
    }
    case 'deposition': {
      const m = new Uint8Array(n);
      for (let k = 0; k < n; k++) m[k] = wet[k] && dz[k] > 0.01 ? 1 : 0;
      const lim = symLimit(dz, m);
      return { values: dz, map: 'brbg', vmin: -lim, vmax: lim, mask: m, title: 'deposition [m]',
        note: 'Cells where the bed rose by more than 1 cm (teal half of the scale). Sand colour = no significant change.' };
    }
    case 'ai_error': {
      if (!S.ai || !S.ai.models[st.model]) break;
      const e = new Float32Array(n), p = S.ai.models[st.model].dz;
      for (let k = 0; k < n; k++) e[k] = p[k] - S.ai.simulated[k];
      const lim = symLimit(e, wet);
      return { values: e, map: 'rdbu', vmin: -lim, vmax: lim, title: 'predicted − simulated Δz [m]',
        note: `Error of ${st.model} over the ${(S.ai.horizon_morph_s / 86400).toFixed(1)}-day horizon (vs. simulator, not reality).` };
    }
    case 'uncertainty': {
      const m = S.ai && S.ai.models[st.model];
      if (!m || !m.std) {
        return { values: new Float32Array(n).fill(NaN), map: 'viridis', vmin: 0, vmax: 1, title: 'n/a',
          note: `No uncertainty estimate is available for ${st.model}. Choose a Random Forest model.` };
      }
      return { values: m.std, map: 'viridis', vmin: 0, vmax: symLimit(m.std, wet), title: 'tree spread σ [m]',
        note: 'Spread of the Random Forest trees: an uncertainty INDICATOR, not a calibrated probability.' };
    }
    case 'dredging': {
      const key = S.dredging && (S.dredging.strategies[`ai_lp_${st.model}`] ? `ai_lp_${st.model}` : S.dredging.default_strategy);
      const s = key && S.dredging.strategies[key];
      if (!s || !s.cut) break;
      const m = new Uint8Array(n);
      for (let k = 0; k < n; k++) m[k] = s.cut[k] > 0.005 ? 1 : 0;
      return { values: s.cut, map: 'ylorrd', vmin: 0, vmax: Math.max(symLimit(s.cut, m), 0.1), mask: m,
        title: 'planned cut [m]', note: `Dredging plan '${key}'. Red outline = exclusion zone (no dredging).`, strategy: key };
    }
    case 'compliance': {
      const v = new Float32Array(n);
      for (let k = 0; k < n; k++) v[k] = (-S.cdBelow - z[k]) - req;
      return { values: v, map: 'rdylgn', vmin: -1, vmax: 1, mask: S.masks.navigation, title: 'depth − required [m]',
        note: `Charted depth below chart datum minus the required ${req} m. Red cells are too shallow.` };
    }
    default: break;
  }
  return { values: z, map: 'viridis', vmin: -16, vmax: 0, mask: wet, title: 'z_b [m, MSL]',
    note: 'Bed elevation relative to model mean sea level (positive up). Grey/brown = land, breakwaters.' };
}

function refresh() {
  if (!S) return;
  const st = controls.state;
  const t = Math.min(st.t, S.nt - 1);
  stage.exag = st.exag;
  const bed = currentBed(st);
  const layer = colorLayer(st, bed.z);
  terrain.update(bed.z, layer.values, layer.map, layer.vmin, layer.vmax, layer.mask, !!layer.natural);
  drawLegend(legendEls.canvas, layer.map, layer.vmin, layer.vmax, layer.title, layer.note, legendEls.labels);

  const u = slice(S.fields.u, t, S.n), v = slice(S.fields.v, t, S.n), h = slice(S.fields.h, t, S.n);
  const eta = slice(S.fields.eta, t, S.n), hs = slice(S.fields.hs_local, t, S.n);
  currents.setField(u, v, h, eta);
  currents.setVisible(st.particles, st.vectors);
  water.setState(eta, hs, bed.z, h, S.forcing.series.wave_period_s[t], S.forcing.wave_direction_deg);
  water.setVisible(st.water, st.waves);
  water.setOpacity(layer.opacity ?? (st.color === 'depth' ? 0.75 : 0.3));
  harbour.build();
  harbour.setVisible(st.harbour);
  harbour.outlines.visible = st.dredge;

  const req = S.dredging ? S.dredging.required_charted_depth_m : 10.5;
  const T = computeTelemetry(S, t, req);
  renderTelemetry(document.getElementById('tele-grid'), T, req, st.model || 'none');
  renderAISkill(document.getElementById('ai-skill'), S, st.model);
  renderDredgeTable(document.getElementById('dredge-table'), S, layer.strategy ||
    (S.dredging && S.dredging.strategies[`ai_lp_${st.model}`] ? `ai_lp_${st.model}` : S.dredging?.default_strategy));
  controls.setReadout(`Day ${T.morphD.toFixed(2)}`, `hydro ${T.hydroH.toFixed(1)} h · snapshot ${t + 1}/${S.nt}`);
  infoEl.innerHTML = `Showing the ${bed.label}. ` +
    `Particles advected by the simulated depth-averaged velocity, time-lapse ×${TIME_LAPSE}. ` +
    `Wave height, period, direction and foam come from the model; individual crest positions are illustrative. Vertical exaggeration ×${st.exag} (waves ≤ ×8).`;
}

function main() {
  if (!webglAvailable()) { setStatus('WebGL is not available in this browser - the 3D view cannot be shown.', true); return; }
  stage = new Stage(document.getElementById('viewport'));
  controls = new Controls((st, reason) => {
    if (reason === 'scenario') selectScenario(st.scenario);
    else refresh();
  });
  // Playback clock is independent of rendering: one snapshot per second at 1x.
  let acc = 0;
  setInterval(() => {
    const st = controls.state;
    if (!S || !st.playing) { acc = 0; return; }
    acc += 0.1 * st.speed;
    if (acc >= 1.0) {
      acc = 0;
      controls.set({ t: (st.t + 1) % S.nt });
    }
  }, 100);
  let last = performance.now(), tAnim = 0;
  const loop = (now) => {
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    tAnim += dt;
    if (currents) currents.update(dt);
    if (water) water.update(tAnim);
    stage.render();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  loadManifest(DATA_BASE).then((m) => {
    manifest = m;
    controls.populateScenarios(m.scenarios);
    // optional URL parameters, e.g. ?scenario=S5&t=12&color=change&seabed=ai (shareable views)
    const q = new URLSearchParams(location.search);
    const first = m.scenarios.find((s) => s.id === (q.get('scenario') || 'S3')) || m.scenarios[0];
    controls.el.scenario.value = first.id;
    controls.state.scenario = first.id;
    if (q.has('t')) controls.state.t = Math.max(0, parseInt(q.get('t'), 10) || 0);
    if (q.has('color')) {
      const r = document.querySelector(`input[name=color][value="${CSS.escape(q.get('color'))}"]`);
      if (r) { r.checked = true; controls.state.color = r.value; }
    }
    if (q.has('seabed')) {
      const b = document.querySelector(`#seabed-mode button[data-mode="${CSS.escape(q.get('seabed'))}"]`);
      if (b) { document.querySelectorAll('#seabed-mode button').forEach((x) => x.classList.toggle('on', x === b));
        controls.state.seabed = b.dataset.mode; }
    }
    selectScenario(first.id);
  }).catch((e) => setStatus(e.message, true));
}

main();
