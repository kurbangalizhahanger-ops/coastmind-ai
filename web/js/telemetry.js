// Telemetry computed from the exported arrays for the selected time step. No hard-coded values.
import { slice } from './data-loader.js';

const fmt = (v, d = 2, unit = '') => (Number.isFinite(v) ? `${v.toFixed(d)}${unit ? ' ' + unit : ''}` : 'n/a');

export function computeTelemetry(S, t, required) {
  const n = S.n;
  const u = slice(S.fields.u, t, n), v = slice(S.fields.v, t, n), h = slice(S.fields.h, t, n);
  const zb = slice(S.fields.z_b, t, n), q = slice(S.fields.q_mag, t, n);
  const { solid, navigation } = S.masks;
  const A = S.dx * S.dy;
  let sumU = 0, maxU = 0, nWet = 0, sumQ = 0, sumDz = 0, nDz = 0, maxEro = 0, maxDep = 0;
  let minNav = Infinity, deficitVol = 0, nNav = 0, nOk = 0;
  for (let k = 0; k < n; k++) {
    if (solid[k]) continue;
    const dz = zb[k] - S.zb0[k];
    if (Number.isFinite(dz)) {
      sumDz += dz; nDz++;
      if (-dz > maxEro) maxEro = -dz;
      if (dz > maxDep) maxDep = dz;
    }
    if (h[k] > 0.1) {
      const s = Math.hypot(u[k], v[k]);
      if (Number.isFinite(s)) { sumU += s; nWet++; if (s > maxU) maxU = s; }
      if (Number.isFinite(q[k])) sumQ += q[k];
    }
    if (navigation[k]) {
      const d = -S.cdBelow - zb[k];           // charted depth below chart datum
      nNav++;
      if (d < minNav) minNav = d;
      if (d >= required) nOk++; else deficitVol += (required - d) * A;
    }
  }
  const f = S.forcing.series;
  return {
    hydroH: S.time.hydro_time_s[t] / 3600,
    morphD: S.time.morph_time_s[t] / 86400,
    level: f.boundary_level_m[t],
    meanU: nWet ? sumU / nWet : NaN, maxU,
    hs: f.wave_height_m[t], tp: f.wave_period_s[t], wind: f.wind_speed_ms[t], current: f.current_speed_ms[t],
    meanQ: nWet ? sumQ / nWet : NaN,
    meanDz: nDz ? sumDz / nDz : NaN, maxEro, maxDep,
    minNav, deficitVol, compliance: nNav ? nOk / nNav : NaN,
    waterErr: S.meta.diagnostics.water_mass_error_m3[t], sedErr: S.meta.diagnostics.sediment_mass_error_m3[t],
  };
}

export function renderTelemetry(el, T, required, model) {
  const rows = [
    ['Simulation time', `${fmt(T.hydroH, 1, 'h')} hydro`],
    ['Morphological time', fmt(T.morphD, 2, 'days')],
    ['Water level (offshore bc)', fmt(T.level, 2, 'm')],
    ['Average current speed', fmt(T.meanU, 2, 'm/s')],
    ['Maximum current speed', fmt(T.maxU, 2, 'm/s')],
    ['Boundary current (forcing)', fmt(T.current, 2, 'm/s')],
    ['Wave height Hs (offshore)', fmt(T.hs, 2, 'm')],
    ['Wave period Tp', fmt(T.tp, 1, 's')],
    ['Wind speed', fmt(T.wind, 1, 'm/s')],
    ['Mean transport rate |q|', T.meanQ > 0 ? `${(T.meanQ * 1e6).toFixed(2)} mm²/s` : '0'],
    ['Average seabed change', fmt(T.meanDz * 100, 2, 'cm')],
    ['Maximum erosion', fmt(T.maxEro, 3, 'm')],
    ['Maximum deposition', fmt(T.maxDep, 3, 'm')],
    ['Min. navigation depth (CD)', fmt(T.minNav, 2, 'm'), T.minNav >= required ? 'good' : 'bad'],
    ['Required depth (CD)', fmt(required, 2, 'm')],
    ['Est. dredging volume', `${Math.round(T.deficitVol).toLocaleString('en-US')} m³`],
    ['Depth compliance', fmt(100 * T.compliance, 1, '%'), T.compliance >= 0.999 ? 'good' : 'bad'],
    ['Active AI model', model],
    ['Water mass error', `${T.waterErr.toExponential(1)} m³`],
    ['Sediment mass error', `${T.sedErr.toExponential(1)} m³`],
  ];
  el.innerHTML = rows.map(([k, v, c]) => `<div class="k">${k}</div><div class="v ${c || ''}">${v}</div>`).join('');
}

export function renderAISkill(el, S, model) {
  if (!S.ai || !S.ai.models[model]) { el.innerHTML = '<div class="k">No AI prediction in this dataset</div><div></div>'; return; }
  const m = S.ai.models[model].metrics;
  const days = S.ai.horizon_morph_s / 86400;
  const rows = [['Horizon', `${days.toFixed(1)} morph. days`]];
  for (const region of ['all', 'navigation']) {
    if (!m[region]) continue;
    rows.push([`RMSE (${region})`, `${(m[region].rmse_m * 100).toFixed(2)} cm`]);
    rows.push([`R² (${region})`, Number.isFinite(m[region].r2) ? m[region].r2.toFixed(3) : 'n/a']);
  }
  el.innerHTML = rows.map(([k, v]) => `<div class="k">${k}</div><div class="v">${v}</div>`).join('');
}

export function renderDredgeTable(el, S, selected) {
  if (!S.dredging) { el.textContent = 'No dredging results in this dataset.'; return; }
  const st = S.dredging.strategies;
  let html = '<table><tr><th>strategy</th><th>dredged m³</th><th>shortfall m³</th><th>OK %</th><th>cost kHCU</th></tr>';
  for (const [name, s] of Object.entries(st)) {
    html += `<tr class="${name === selected ? 'sel' : ''}"><td>${name.replace('ai_lp_', 'AI·').replace(/_/g, ' ')}</td>` +
      `<td>${Math.round(s.planned_volume_m3).toLocaleString('en-US')}</td>` +
      `<td>${Math.round(s.remaining_shortfall_volume_m3).toLocaleString('en-US')}</td>` +
      `<td>${(100 * s.compliance_fraction).toFixed(1)}</td><td>${(s.total_cost_hcu / 1000).toFixed(0)}</td></tr>`;
  }
  el.innerHTML = html + '</table><p class="hint">Evaluated on the simulated bed at the end of the planning horizon. ' +
    'Oracle = perfect foresight (upper bound). Costs are hypothetical.</p>';
}
