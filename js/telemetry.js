// Telemetry computed from the exported arrays for the selected time step. No hard-coded values.
import { slice } from './data-loader.js?v=202612021202';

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

const num = (v, d) => (Number.isFinite(v) ? v.toFixed(d) : 'n/a');
const card = (k, v, unit, cls = '', title = '') =>
  `<div class="card ${cls}" title="${title || k}"><div class="k">${k}</div><div class="v">${v}<small>${unit}</small></div></div>`;
const group = (title, note, body) =>
  `<div class="tgroup"><div class="tgroup-title">${title}<em>${note || ''}</em></div>${body}</div>`;

export function renderTelemetry(el, T, required) {
  const ok = T.minNav >= required;
  const pct = Number.isFinite(T.compliance) ? 100 * T.compliance : NaN;
  const q = T.meanQ > 0 ? (T.meanQ * 1e6).toFixed(1) : '0';
  el.innerHTML =
    group('Navigation channel', 'below chart datum',
      `<div class="nav-card">
         <div class="nav-row">
           <div><div class="nav-label">Minimum depth</div>
             <div class="nav-big ${ok ? 'good' : 'bad'}">${num(T.minNav, 2)}<small>m</small></div></div>
           <div style="text-align:right"><div class="nav-label">Cells deep enough</div>
             <div class="nav-big ${pct >= 99.9 ? 'good' : 'bad'}">${num(pct, 1)}<small>%</small></div></div>
         </div>
         <div class="bar"><i style="width:${Number.isFinite(pct) ? pct : 0}%"></i></div>
         <div class="nav-meta"><span>Required <b>${num(required, 1)} m</b></span>
           <span>To dredge <b>${Math.round(T.deficitVol).toLocaleString('en-US')} m³</b></span></div>
       </div>`) +
    group('Hydrodynamics', `t = ${num(T.hydroH, 1)} h`,
      `<div class="cards">${card('Water level', num(T.level, 2), 'm', '', 'Offshore boundary water level relative to MSL')}` +
      `${card('Mean current', num(T.meanU, 2), 'm/s', '', 'Average depth-averaged speed over wet cells')}` +
      `${card('Max current', num(T.maxU, 2), 'm/s')}</div>`) +
    group('Forcing', 'scenario input',
      `<div class="cards">${card('Wave Hs', num(T.hs, 2), 'm', '', 'Offshore significant wave height')}` +
      `${card('Period Tp', num(T.tp, 1), 's')}${card('Wind', num(T.wind, 1), 'm/s')}</div>`) +
    group('Seabed', `day ${num(T.morphD, 2)}`,
      `<div class="cards">${card('Max erosion', num(T.maxEro, 2), 'm')}${card('Max deposit', num(T.maxDep, 2), 'm')}` +
      `${card('Mean change', num(T.meanDz * 100, 1), 'cm')}` +
      `${card('Transport', q, 'mm²/s', '', 'Mean sediment transport rate |q| [mm²/s]')}` +
      `${card('Water err.', T.waterErr.toExponential(0), 'm³', '', 'Water volume balance error (round-off level)')}` +
      `${card('Sand err.', T.sedErr.toExponential(0), 'm³', '', 'Sediment volume balance error (round-off level)')}</div>`);
}

export function renderAISkill(el, S, model) {
  if (!S.ai || !S.ai.models[model]) { el.innerHTML = '<div class="k">No AI forecast in this dataset</div><div></div>'; return; }
  const m = S.ai.models[model].metrics;
  const days = S.ai.horizon_morph_s / 86400;
  const rows = [['Model', model.replace(/_/g, ' ')], ['Forecast horizon', `${days.toFixed(1)} days`]];
  if (m.navigation) rows.push(['Error in channel (RMSE)', `${(m.navigation.rmse_m * 100).toFixed(2)} cm`]);
  if (m.all) rows.push(['Error, whole area (RMSE)', `${(m.all.rmse_m * 100).toFixed(2)} cm`]);
  if (m.all && Number.isFinite(m.all.r2)) rows.push(['R², whole area', m.all.r2.toFixed(3)]);
  el.innerHTML = rows.map(([k, v]) => `<div class="k">${k}</div><div class="v">${v}</div>`).join('') +
    '<div class="footnote" style="grid-column:span 2">Scored against the simulator, not field measurements.</div>';
}

const LABELS = {
  no_predictive_maintenance: 'No planning', threshold: 'Threshold rule', oracle_lp: 'Perfect foresight',
};

export function renderDredgeTable(el, S, selected) {
  if (!S.dredging) { el.textContent = 'No dredging results in this dataset.'; return; }
  const st = S.dredging.strategies;
  let html = '<table><tr><th>Strategy</th><th>Dredged m³</th><th>Shortfall m³</th><th>OK %</th><th>kHCU</th></tr>';
  for (const [name, s] of Object.entries(st)) {
    const label = LABELS[name] || name.replace('ai_lp_', 'AI · ').replace(/_/g, ' ');
    html += `<tr class="${name === selected ? 'sel' : ''}"><td>${label}</td>` +
      `<td>${Math.round(s.planned_volume_m3).toLocaleString('en-US')}</td>` +
      `<td>${Math.round(s.remaining_shortfall_volume_m3).toLocaleString('en-US')}</td>` +
      `<td>${(100 * s.compliance_fraction).toFixed(1)}</td><td>${(s.total_cost_hcu / 1000).toFixed(0)}</td></tr>`;
  }
  el.innerHTML = html + '</table><p>Evaluated on the simulated seabed at the end of the planning horizon. ' +
    'Perfect foresight is an upper bound, not a usable strategy. Costs are hypothetical.</p>';
}
