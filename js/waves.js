// Water surface and wave display.
//
// What is DATA and what is ILLUSTRATIVE:
//  * mean surface height  = simulated free-surface elevation eta(t)           (data)
//  * water colour/opacity = simulated water depth h(t)                        (data)
//  * wave amplitude       = Hs_local / 2 from the model's parametric field    (data)
//  * wave period, direction = scenario forcing Tp(t) and wave direction       (data)
//  * local wavelength     = linear dispersion (Fenton & McKee approximation) from the
//                           local depth, so crests shorten towards the shore  (derived)
//  * surf-zone foam       = where Hs_local approaches the depth limit gamma*h (derived)
//  * wave PHASE / crest pattern and the two secondary components are illustrative only:
//    the model has no wave-propagation solver, so individual crests are not simulated.
//
// Fields are bilinearly up-sampled (R x finer than the model grid) on the CPU when the
// time step changes; per-frame animation runs entirely on the GPU.
import * as THREE from 'three';

const G = 9.81;
const R = 4;            // mesh refinement factor relative to the model grid
const GAMMA = 0.6;      // breaking index used by the model's wave field

const VERT = /* glsl */`
  attribute float aEta;      // m
  attribute float aHs;       // m
  attribute float aDepth;    // m
  attribute float aPhase;    // rad (spatial phase of the primary component)
  attribute float aK;        // rad/m (local wavenumber)
  uniform float uTime, uOmega, uYScale, uWaveScale, uWaves;
  uniform vec2 uDir;         // wave direction in scene (x, z)
  varying float vDepth, vFoam, vCrest;
  varying vec3 vNormal, vWorldPos;

  void main() {
    float A = 0.5 * aHs * uWaves;
    // three components: primary + two shorter, slightly oblique ones (illustrative)
    vec2 perp = vec2(-uDir.y, uDir.x);
    float s = dot(position.xz, perp) * 10.0;            // metres across the crests
    float p1 = aPhase - uOmega * uTime;
    float p2 = 1.63 * aPhase + 0.62 * aK * s - 1.27 * uOmega * uTime + 1.7;
    float p3 = 2.31 * aPhase - 0.81 * aK * s - 1.52 * uOmega * uTime + 4.1;
    float p4 = 3.10 * aPhase + 1.40 * aK * s - 1.76 * uOmega * uTime + 0.6;
    // wave groups: slow modulation of the amplitude along and across the crests
    float group = 0.70 + 0.30 * sin(0.19 * aPhase - 0.21 * uOmega * uTime + 0.0045 * s)
                       * (0.8 + 0.2 * sin(0.011 * s + 0.05 * aPhase));
    A *= group;
    float h = A * (0.52 * sin(p1) + 0.27 * sin(p2) + 0.14 * sin(p3) + 0.07 * sin(p4));
    // gradient of h in scene units (1 scene unit = 10 m horizontally)
    vec2 d1 = uDir * aK * 10.0;
    vec2 d2 = (1.63 * uDir + 0.62 * perp) * aK * 10.0;
    vec2 d3 = (2.31 * uDir - 0.81 * perp) * aK * 10.0;
    vec2 d4 = (3.10 * uDir + 1.40 * perp) * aK * 10.0;
    vec2 grad = A * (0.52 * cos(p1) * d1 + 0.27 * cos(p2) * d2 + 0.14 * cos(p3) * d3 + 0.07 * cos(p4) * d4)
                * uWaveScale;
    vNormal = normalize(vec3(-grad.x, 1.0, -grad.y));
    vec3 pos = vec3(position.x, aEta * uYScale + h * uWaveScale, position.z);
    vec4 world = modelMatrix * vec4(pos, 1.0);
    vWorldPos = world.xyz;
    vDepth = aDepth;
    float breaking = aHs / max(GAMMA_ * aDepth, 1e-3);
    float hn = h / max(A, 1e-3);                       // normalised elevation, about -1..1
    vCrest = smoothstep(0.35, 0.95, hn);
    float patchy = smoothstep(0.55, 1.0, sin(0.013 * s + 0.21 * aPhase) * 0.5 + 0.5);
    vFoam = smoothstep(0.78, 1.0, breaking) * (0.35 + 0.65 * vCrest) * uWaves
          + smoothstep(1.2, 2.6, aHs) * smoothstep(0.75, 1.0, hn) * patchy * 0.45 * uWaves;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`.replace('GAMMA_', GAMMA.toFixed(2));

const FRAG = /* glsl */`
  uniform vec3 uSunDir;
  uniform float uOpacity;
  uniform float uTime;
  varying float vDepth, vFoam, vCrest;
  varying vec3 vNormal, vWorldPos;
  // small-scale animated ripples (visual texture only, not model output)
  vec2 ripple(vec2 p, float t) {
    vec2 g = vec2(0.0);
    g += vec2(0.8, 0.6)  * cos(dot(p, vec2(0.8, 0.6))  * 3.1 + t * 1.7) * 0.35;
    g += vec2(-0.5, 0.86)* cos(dot(p, vec2(-0.5, 0.86))* 4.7 - t * 2.1) * 0.25;
    g += vec2(0.97,-0.26)* cos(dot(p, vec2(0.97,-0.26))* 7.3 + t * 2.9) * 0.15;
    g += vec2(-0.2,-0.98)* cos(dot(p, vec2(-0.2,-0.98))* 11.0 - t * 3.7) * 0.10;
    return g;
  }
  void main() {
    if (vDepth < 0.06) discard;                         // dry land / structures
    vec2 rg = ripple(vWorldPos.xz, uTime) * 0.10;
    vec3 N = normalize(vNormal + vec3(-rg.x, 0.0, -rg.y));
    vec3 V = normalize(cameraPosition - vWorldPos);
    float t = smoothstep(0.0, 13.0, vDepth);
    vec3 shallow = vec3(0.20, 0.66, 0.68);
    vec3 mid     = vec3(0.07, 0.38, 0.55);
    vec3 deep    = vec3(0.02, 0.13, 0.27);
    vec3 col = mix(mix(shallow, mid, smoothstep(0.0, 0.45, t)), deep, smoothstep(0.45, 1.0, t));
    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    vec3 sky = vec3(0.50, 0.64, 0.80);
    col = mix(col, sky, 0.15 + 0.55 * fres);
    float diff = 0.78 + 0.22 * max(dot(N, uSunDir), 0.0);
    col *= diff;
    vec3 H = normalize(uSunDir + V);
    col += vec3(1.0, 0.94, 0.82) * (pow(max(dot(N, H), 0.0), 220.0) * 1.3 + pow(max(dot(N, H), 0.0), 30.0) * 0.08);
    col += vec3(0.05, 0.07, 0.08) * vCrest * 0.3;
    float foam = clamp(vFoam, 0.0, 1.0);
    col = mix(col, vec3(0.93, 0.96, 0.98), foam);
    // shoreline fade so the water edge does not look cut out
    float edge = smoothstep(0.06, 0.6, vDepth);
    float alpha = (mix(0.42, 0.9, t) + 0.25 * fres + 0.5 * foam) * edge;
    gl_FragColor = vec4(col, clamp(alpha * uOpacity, 0.0, 1.0));
  }
`;

/** Bilinear sampler on cell-centred data (arrays already NaN-free). */
function makeSampler(S) {
  const { nx, ny } = S;
  return (arr, fi, fj) => {
    const i = Math.min(Math.max(Math.floor(fi), 0), nx - 2);
    const j = Math.min(Math.max(Math.floor(fj), 0), ny - 2);
    const a = Math.min(Math.max(fi - i, 0), 1), b = Math.min(Math.max(fj - j, 0), 1);
    const k = j * nx + i;
    return (1 - a) * (1 - b) * arr[k] + a * (1 - b) * arr[k + 1] + (1 - a) * b * arr[k + nx] + a * b * arr[k + nx + 1];
  };
}

/** Local wavenumber [rad/m] from depth (Fenton & McKee 1990 explicit approximation). */
function wavenumber(omega, h) {
  const k0 = omega * omega / G;
  const hh = Math.max(h, 0.3);
  return k0 / Math.pow(Math.tanh(Math.pow(k0 * hh, 0.75)), 2 / 3);
}

export class Water {
  constructor(stage, S) {
    this.stage = stage;
    this.S = S;
    const { nx, ny, dx, dy, x0, y0 } = S;
    this.NX = (nx - 1) * R + 1;
    this.NY = (ny - 1) * R + 1;
    const nv = this.NX * this.NY;
    const pos = new Float32Array(nv * 3);
    for (let r = 0; r < this.NY; r++) {
      for (let c = 0; c < this.NX; c++) {
        const o = 3 * (r * this.NX + c);
        pos[o] = stage.sx(x0 + (c / R + 0.5) * dx);
        pos[o + 2] = stage.sz(y0 + (r / R + 0.5) * dy);
      }
    }
    const idx = new Uint32Array((this.NX - 1) * (this.NY - 1) * 6);
    let q = 0;
    for (let r = 0; r < this.NY - 1; r++) for (let c = 0; c < this.NX - 1; c++) {
      const a = r * this.NX + c, b = a + 1, cc = a + this.NX, d = cc + 1;
      idx[q++] = a; idx[q++] = cc; idx[q++] = b; idx[q++] = b; idx[q++] = cc; idx[q++] = d;
    }
    this.geom = new THREE.BufferGeometry();
    this.geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    for (const name of ['aEta', 'aHs', 'aDepth', 'aPhase', 'aK']) {
      this.geom.setAttribute(name, new THREE.BufferAttribute(new Float32Array(nv), 1));
    }
    this.geom.setIndex(new THREE.BufferAttribute(idx, 1));
    this.geom.computeBoundingSphere();
    this.uniforms = {
      uTime: { value: 0 }, uOmega: { value: 0.8 }, uYScale: { value: 1.5 }, uWaveScale: { value: 0.6 },
      uWaves: { value: 1 }, uDir: { value: new THREE.Vector2(0, -1) }, uOpacity: { value: 1 },
      uSunDir: { value: new THREE.Vector3(-0.45, 0.75, 0.48).normalize() },
    };
    this.mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, uniforms: this.uniforms,
      transparent: true, depthWrite: false, side: THREE.DoubleSide,
    });
    this.mesh = new THREE.Mesh(this.geom, this.mat);
    this.mesh.renderOrder = 2;
    this.mesh.frustumCulled = false;
    stage.scene.add(this.mesh);

    // translucent "cut-away" side walls of the water body along the domain edges
    this.wallMat = new THREE.MeshBasicMaterial({ color: 0x1b6e9e, transparent: true, opacity: 0.38,
      side: THREE.DoubleSide, depthWrite: false });
    this.walls = new THREE.Mesh(new THREE.BufferGeometry(), this.wallMat);
    this.walls.renderOrder = 1;
    stage.scene.add(this.walls);
    this.sample = makeSampler(S);
  }

  /**
   * Update from one simulation snapshot.
   * eta, hs, h: Float32Array per cell (NaN on solid cells); zb: bed shown by the terrain;
   * tp [s]; dirDeg: wave direction (toward, CCW from +x).
   */
  setState(eta, hs, zb, h, tp, dirDeg) {
    const S = this.S, n = S.n;
    // fill NaNs: dry/solid cells get depth 0, mean wet water level and zero waves
    let sum = 0, cnt = 0;
    for (let k = 0; k < n; k++) if (Number.isFinite(eta[k]) && h[k] > 0.05) { sum += eta[k]; cnt++; }
    const etaMean = cnt ? sum / cnt : 0;
    const etaF = new Float32Array(n), hsF = new Float32Array(n), hF = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const wet = !S.masks.solid[k] && Number.isFinite(h[k]) && h[k] > 0.05;
      etaF[k] = wet && Number.isFinite(eta[k]) ? eta[k] : etaMean;
      hsF[k] = wet && Number.isFinite(hs[k]) ? hs[k] : 0;
      hF[k] = wet ? h[k] : 0;
    }
    const T = tp > 0 ? tp : 8;
    const omega = 2 * Math.PI / T;
    const th = dirDeg * Math.PI / 180;
    const cx = Math.cos(th), cy = Math.sin(th);
    const A = this.geom.attributes;
    const NX = this.NX, NY = this.NY;
    const dyv = S.dy / R, dxv = S.dx / R;
    const phaseRow = new Float64Array(NX);   // running integral of k along y
    for (let r = 0; r < NY; r++) {
      const fj = r / R;
      for (let c = 0; c < NX; c++) {
        const fi = c / R;
        const v = r * NX + c;
        const depth = this.sample(hF, fi, fj);
        const k = wavenumber(omega, depth);
        phaseRow[c] += k * dyv * cy;
        A.aEta.array[v] = this.sample(etaF, fi, fj);
        A.aHs.array[v] = this.sample(hsF, fi, fj);
        A.aDepth.array[v] = depth;
        A.aK.array[v] = k;
        A.aPhase.array[v] = phaseRow[c] + k * (c * dxv) * cx;
      }
    }
    for (const name of ['aEta', 'aHs', 'aDepth', 'aPhase', 'aK']) A[name].needsUpdate = true;
    this.uniforms.uOmega.value = omega;
    // scene direction: model +x -> scene +x, model +y -> scene -z
    this.uniforms.uDir.value.set(cx, -cy);
    this._buildWalls(etaF, hF, zb);
  }

  _buildWalls(etaF, hF, zb) {
    const S = this.S, st = this.stage, { nx, ny, dx, dy, x0, y0 } = S;
    const pts = [];
    const edge = (cells, xy) => {
      for (let m = 0; m < cells.length - 1; m++) {
        const ka = cells[m], kb = cells[m + 1];
        if (hF[ka] <= 0.05 || hF[kb] <= 0.05) continue;
        const [xa, ya] = xy(m), [xb, yb] = xy(m + 1);
        const ta = etaF[ka], tb = etaF[kb], ba = zb[ka], bb = zb[kb];
        // two triangles: bottom (bed) to top (surface), heights scaled at render time via userData
        pts.push(xa, ba, ya, xb, bb, yb, xa, ta, ya, xb, bb, yb, xb, tb, yb, xa, ta, ya);
      }
    };
    const row = (j) => Array.from({ length: nx }, (_, i) => j * nx + i);
    const col = (i) => Array.from({ length: ny }, (_, j) => j * nx + i);
    edge(row(0), (i) => [st.sx(x0 + (i + 0.5) * dx), st.sz(y0 + 0.5 * dy)]);
    edge(row(ny - 1), (i) => [st.sx(x0 + (i + 0.5) * dx), st.sz(y0 + (ny - 0.5) * dy)]);
    edge(col(0), (j) => [st.sx(x0 + 0.5 * dx), st.sz(y0 + (j + 0.5) * dy)]);
    edge(col(nx - 1), (j) => [st.sx(x0 + (nx - 0.5) * dx), st.sz(y0 + (j + 0.5) * dy)]);
    const arr = new Float32Array(pts);
    for (let i = 1; i < arr.length; i += 3) arr[i] = st.sy(arr[i]);
    this.walls.geometry.dispose();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    this.walls.geometry = g;
  }

  update(tAnim) {
    this.uniforms.uTime.value = tAnim;
    this.uniforms.uYScale.value = this.stage.exag * 0.1;
    // waves drawn with at most 8x vertical exaggeration so they stay readable
    this.uniforms.uWaveScale.value = Math.min(this.stage.exag, 8) * 0.1;
  }

  setVisible(water, waves) {
    this.mesh.visible = water;
    this.walls.visible = water;
    this.uniforms.uWaves.value = waves ? 1 : 0;
  }

  /** Lower opacity when a seabed heat map should be visible through the water. */
  setOpacity(o) { this.uniforms.uOpacity.value = o; }

  dispose() {
    this.stage.scene.remove(this.mesh, this.walls);
    this.geom.dispose(); this.mat.dispose();
    this.walls.geometry.dispose(); this.wallMat.dispose();
  }
}
