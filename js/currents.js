// Current visualisation driven ONLY by the exported velocity field.
// Particles are advected with the bilinearly interpolated (u, v) of the selected snapshot,
// time-lapsed by TIME_LAPSE (1 s of animation = TIME_LAPSE s of model time).
// Arrows: one glyph every STRIDE cells, length proportional to |U|.
import * as THREE from 'three';
import { colorAt } from './heatmap.js?v=202612021202';

export const TIME_LAPSE = 300;
const N_PARTICLES = 2500;
const STRIDE = 3;
const MAX_AGE = 12; // seconds of animation before respawn

export class Currents {
  constructor(stage, S) {
    this.stage = stage;
    this.S = S;
    this.u = null; this.v = null; this.h = null; this.eta = null;
    this.px = new Float32Array(N_PARTICLES);
    this.py = new Float32Array(N_PARTICLES);
    this.age = new Float32Array(N_PARTICLES);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N_PARTICLES * 3), 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(N_PARTICLES * 3), 3));
    this.points = new THREE.Points(g, new THREE.PointsMaterial({ size: 1.6, vertexColors: true, sizeAttenuation: true,
      transparent: true, opacity: 0.95, depthWrite: false }));
    stage.scene.add(this.points);
    this.arrows = new THREE.LineSegments(new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85 }));
    stage.scene.add(this.arrows);
    this.vmax = 1;
    for (let p = 0; p < N_PARTICLES; p++) this.respawn(p, Math.random() * MAX_AGE);
  }

  setField(u, v, h, eta) {
    this.u = u; this.v = v; this.h = h; this.eta = eta;
    let m = 0.05;
    for (let k = 0; k < u.length; k++) {
      const s = Math.hypot(u[k], v[k]);
      if (Number.isFinite(s) && s > m) m = s;
    }
    this.vmax = m;
    this.buildArrows();
  }

  /** Bilinear interpolation of field f at model coordinates (x, y) [m]; NaN outside wet cells. */
  sample(f, x, y) {
    const { nx, ny, dx, dy, x0, y0 } = this.S;
    const fi = (x - x0) / dx - 0.5, fj = (y - y0) / dy - 0.5;
    const i = Math.floor(fi), j = Math.floor(fj);
    if (i < 0 || j < 0 || i >= nx - 1 || j >= ny - 1) return NaN;
    const a = fi - i, b = fj - j;
    const k = j * nx + i;
    const f00 = f[k], f10 = f[k + 1], f01 = f[k + nx], f11 = f[k + nx + 1];
    if (!(Number.isFinite(f00) && Number.isFinite(f10) && Number.isFinite(f01) && Number.isFinite(f11))) return NaN;
    return (1 - a) * (1 - b) * f00 + a * (1 - b) * f10 + (1 - a) * b * f01 + a * b * f11;
  }

  wetAt(x, y) {
    const { nx, dx, dy, x0, y0, masks } = this.S;
    const i = Math.floor((x - x0) / dx), j = Math.floor((y - y0) / dy);
    if (i < 0 || j < 0 || i >= nx || j >= this.S.ny) return false;
    const k = j * nx + i;
    return !masks.solid[k] && this.h && this.h[k] > 0.1;
  }

  respawn(p, age = 0) {
    const { nx, ny, dx, dy, x0, y0 } = this.S;
    for (let tries = 0; tries < 30; tries++) {
      const x = x0 + Math.random() * nx * dx, y = y0 + Math.random() * ny * dy;
      if (!this.h || this.wetAt(x, y)) { this.px[p] = x; this.py[p] = y; break; }
    }
    this.age[p] = age;
  }

  update(dtAnim) {
    if (!this.u || !this.points.visible) return;
    const pos = this.points.geometry.attributes.position.array;
    const col = this.points.geometry.attributes.color.array;
    const st = this.stage;
    const dt = dtAnim * TIME_LAPSE;
    for (let p = 0; p < N_PARTICLES; p++) {
      let uu = this.sample(this.u, this.px[p], this.py[p]);
      let vv = this.sample(this.v, this.px[p], this.py[p]);
      this.age[p] += dtAnim;
      if (!Number.isFinite(uu) || !Number.isFinite(vv) || this.age[p] > MAX_AGE || !this.wetAt(this.px[p], this.py[p])) {
        this.respawn(p);
        uu = 0; vv = 0;
      }
      this.px[p] += uu * dt;
      this.py[p] += vv * dt;
      const eta = this.sample(this.eta, this.px[p], this.py[p]);
      pos[3 * p] = st.sx(this.px[p]);
      pos[3 * p + 1] = st.sy(Number.isFinite(eta) ? eta : 0) + 0.4;
      pos[3 * p + 2] = st.sz(this.py[p]);
      colorAt('magma', 0.25 + 0.75 * Math.hypot(uu, vv) / this.vmax, col, 3 * p);
    }
    this.points.geometry.attributes.position.needsUpdate = true;
    this.points.geometry.attributes.color.needsUpdate = true;
  }

  buildArrows() {
    const { nx, ny, dx, dy, x0, y0, masks } = this.S;
    const st = this.stage;
    const pts = [];
    const lenScale = (STRIDE * dx * 0.9) / this.vmax;  // longest arrow ~ 0.9 x spacing
    for (let j = 1; j < ny; j += STRIDE) for (let i = 1; i < nx; i += STRIDE) {
      const k = j * nx + i;
      if (masks.solid[k] || !(this.h[k] > 0.1)) continue;
      const u = this.u[k], v = this.v[k];
      if (!Number.isFinite(u) || Math.hypot(u, v) < 0.01) continue;
      const x = x0 + (i + 0.5) * dx, y = y0 + (j + 0.5) * dy;
      const ex = x + u * lenScale, ey = y + v * lenScale;
      const yy = st.sy(Number.isFinite(this.eta[k]) ? this.eta[k] : 0) + 0.6;
      pts.push(st.sx(x), yy, st.sz(y), st.sx(ex), yy, st.sz(ey));
      // arrow head
      const ang = Math.atan2(v, u), hl = 0.3 * Math.hypot(ex - x, ey - y);
      for (const s of [-1, 1]) {
        const a = ang + Math.PI + s * 0.45;
        pts.push(st.sx(ex), yy, st.sz(ey), st.sx(ex + hl * Math.cos(a)), yy, st.sz(ey + hl * Math.sin(a)));
      }
    }
    this.arrows.geometry.dispose();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    this.arrows.geometry = g;
  }

  setVisible(particles, vectors) {
    this.points.visible = particles;
    this.arrows.visible = vectors;
  }

  dispose() {
    this.stage.scene.remove(this.points, this.arrows);
    this.points.geometry.dispose(); this.points.material.dispose();
    this.arrows.geometry.dispose(); this.arrows.material.dispose();
  }
}
