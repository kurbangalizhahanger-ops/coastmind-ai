// Data loading and decoding for the CoastMind JSON schema (docs/json_schema.md).
// The viewer never invents data: missing values stay NaN and missing blocks are reported.

export class DataError extends Error {}

async function fetchJSON(url) {
  let res;
  try {
    res = await fetch(url, { cache: 'no-cache' });
  } catch (e) {
    throw new DataError(`Network error while loading ${url}: ${e.message}. ` +
      'If you opened index.html directly from disk, serve the folder over HTTP instead (see docs/deployment.md).');
  }
  if (!res.ok) throw new DataError(`Dataset unavailable: ${url} (HTTP ${res.status})`);
  try {
    return await res.json();
  } catch (e) {
    throw new DataError(`File ${url} is not valid JSON: ${e.message}`);
  }
}

export async function loadManifest(base) {
  const m = await fetchJSON(`${base}/manifest.json`);
  if (!Array.isArray(m.scenarios) || m.scenarios.length === 0) {
    throw new DataError('Manifest contains no scenarios');
  }
  return m;
}

/** Decode an int16-base64-le encoded array into a Float32Array (NaN for missing). */
export function decodeArray(obj) {
  if (!obj) return null;
  if (obj.encoding !== 'int16-base64-le') throw new DataError(`Unsupported encoding ${obj.encoding}`);
  const bin = atob(obj.data);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const n = bytes.length / 2;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const q = view.getInt16(2 * i, true);
    out[i] = q === obj.missing ? NaN : q * obj.scale;
  }
  return out;
}

export function decodeMask(str) {
  const out = new Uint8Array(str.length);
  for (let i = 0; i < str.length; i++) out[i] = str.charCodeAt(i) === 49 ? 1 : 0;
  return out;
}

/** Load one scenario and convert it into typed arrays ready for rendering. */
export async function loadScenario(base, file) {
  const doc = await fetchJSON(`${base}/${file}`);
  const required = ['grid', 'fields', 'masks', 'time', 'bathymetry'];
  for (const k of required) if (!(k in doc)) throw new DataError(`Scenario ${file} is missing '${k}'`);
  const { nx, ny } = doc.grid;
  const n = nx * ny;
  const nt = doc.time.hydro_time_s.length;
  const fields = {};
  for (const [name, enc] of Object.entries(doc.fields)) {
    const arr = decodeArray(enc);
    if (arr.length !== nt * n) throw new DataError(`Field ${name} has ${arr.length} values, expected ${nt * n}`);
    fields[name] = { data: arr, units: enc.units, description: enc.description };
  }
  const masks = {};
  for (const [k, v] of Object.entries(doc.masks)) masks[k] = decodeMask(v);

  let ai = null;
  if (doc.ai_predictions) {
    const a = doc.ai_predictions;
    ai = { ...a, simulated: decodeArray(a.simulated_dz), models: {} };
    for (const [name, m] of Object.entries(a.models)) {
      ai.models[name] = { dz: decodeArray(m.dz), std: m.std ? decodeArray(m.std) : null, metrics: m.metrics };
    }
  }
  let dredging = null;
  if (doc.dredging) {
    dredging = { ...doc.dredging, strategies: {} };
    for (const [name, s] of Object.entries(doc.dredging.strategies)) {
      dredging.strategies[name] = { ...s, cut: s.cut ? decodeArray(s.cut) : null };
    }
  }
  return {
    meta: doc, nx, ny, n, nt, dx: doc.grid.dx_m, dy: doc.grid.dy_m,
    x0: doc.grid.x0_m, y0: doc.grid.y0_m,
    zb0: decodeArray(doc.bathymetry.z_b_initial),
    fields, masks, ai, dredging,
    time: doc.time, forcing: doc.forcing,
    cdBelow: doc.coordinate_system.chart_datum_below_msl_m,
  };
}

/** View of one time slice of a field: returns a subarray (no copy). */
export function slice(field, t, n) {
  return field.data.subarray(t * n, (t + 1) * n);
}
