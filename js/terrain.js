// Seabed / land mesh built from the bathymetric grid (vertices at cell centres), plus
// cut-away side walls ("block diagram") showing a schematic sediment column.
// Heights and vertex colours are updated in place when the layer or time changes.
import * as THREE from 'three';
import { colorAt } from './heatmap.js?v=202612021202';

const BASE_Z = -18;   // bottom of the block [m, MSL]

// deterministic per-vertex grain so sand and land do not look like flat plastic
function grain(i, j) {
  const s = Math.sin(i * 12.9898 + j * 78.233) * 43758.5453;
  return (s - Math.floor(s)) - 0.5;
}

/** Natural colours: wet sand below MSL, beach, then vegetated land. Writes into out[o..o+2]. */
function naturalColor(z, g, out, o) {
  let r, gg, b;
  if (z < -8) { r = 0.55; gg = 0.50; b = 0.40; }                       // deeper, darker sand
  else if (z < 0) { const t = (z + 8) / 8; r = 0.55 + 0.20 * t; gg = 0.50 + 0.17 * t; b = 0.40 + 0.10 * t; }
  else if (z < 1.5) { r = 0.82; gg = 0.74; b = 0.55; }                 // dry beach
  else { const t = Math.min((z - 1.5) / 4, 1); r = 0.46 - 0.10 * t; gg = 0.52 - 0.06 * t; b = 0.32 - 0.05 * t; }
  const n = 1 + 0.10 * g;
  out[o] = r * n; out[o + 1] = gg * n; out[o + 2] = b * n;
}

export class Terrain {
  constructor(stage, S) {
    this.stage = stage;
    this.S = S;
    const { nx, ny } = S;
    const pos = new Float32Array(nx * ny * 3);
    const col = new Float32Array(nx * ny * 3);
    const idx = [];
    for (let j = 0; j < ny - 1; j++) {
      for (let i = 0; i < nx - 1; i++) {
        const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
        idx.push(a, c, b, b, c, d);
      }
    }
    this.geom = new THREE.BufferGeometry();
    this.geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
    this.geom.setIndex(idx);
    this.mesh = new THREE.Mesh(this.geom, new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.95, metalness: 0.0, side: THREE.DoubleSide,
    }));
    this.mesh.renderOrder = 0;
    stage.scene.add(this.mesh);
    this.skirt = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 1.0, side: THREE.DoubleSide }));
    stage.scene.add(this.skirt);
  }

  cellX(i) { return this.S.x0 + (i + 0.5) * this.S.dx; }
  cellY(j) { return this.S.y0 + (j + 0.5) * this.S.dy; }

  /**
   * Update heights from bed elevation z (Float32Array, length n) and colours from `values`
   * using colour map `map` on [vmin, vmax]. NaN values (no data) are drawn dark grey.
   * `colorMask` (optional) limits colouring to cells where mask = 1; other cells get
   * natural sand/land colours. `natural` = true draws natural colours everywhere.
   */
  update(z, values, map, vmin, vmax, colorMask, natural = false) {
    const { nx, ny, masks } = this.S;
    const st = this.stage;
    const pos = this.geom.attributes.position.array;
    const col = this.geom.attributes.color.array;
    const span = vmax - vmin || 1;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        const o = 3 * k;
        const zz = Number.isFinite(z[k]) ? z[k] : this.S.zb0[k];
        pos[o] = st.sx(this.cellX(i));
        pos[o + 1] = st.sy(zz);
        pos[o + 2] = st.sz(this.cellY(j));
        const g = grain(i, j);
        if (masks.solid[k]) {
          if (masks.breakwater[k]) { const s = 0.50 + 0.12 * g; col[o] = s; col[o + 1] = s * 0.98; col[o + 2] = s * 0.93; }
          else naturalColor(zz, g, col, o);
        } else if (natural || (colorMask && !colorMask[k])) {
          naturalColor(zz, g, col, o);
        } else {
          const v = values[k];
          if (!Number.isFinite(v)) { col[o] = 0.2; col[o + 1] = 0.2; col[o + 2] = 0.22; }
          else {
            colorAt(map, (v - vmin) / span, col, o);
            const n = 1 + 0.05 * g;
            col[o] *= n; col[o + 1] *= n; col[o + 2] *= n;
          }
        }
      }
    }
    this.geom.attributes.position.needsUpdate = true;
    this.geom.attributes.color.needsUpdate = true;
    this.geom.computeVertexNormals();
    this.geom.computeBoundingSphere();
    this._buildSkirt(z);
  }

  /** Vertical side walls from the terrain edge down to the block base, with sediment layers. */
  _buildSkirt(z) {
    const { nx, ny } = this.S;
    const st = this.stage;
    const pos = [], col = [];
    const yb = st.sy(BASE_Z);
    const layer = (y) => {
      // schematic strata: sand on top, darker compacted sediment below, banded
      const t = (y - yb) / Math.max(st.sy(6) - yb, 1e-6);
      const band = 0.04 * Math.sin(t * 40.0);
      return [0.30 + 0.30 * t + band, 0.25 + 0.24 * t + band, 0.20 + 0.16 * t + band];
    };
    const push = (x, y, zz) => { pos.push(x, y, zz); col.push(...layer(y)); };
    const edge = (cells) => {
      for (let m = 0; m < cells.length - 1; m++) {
        const [ia, ja] = cells[m], [ib, jb] = cells[m + 1];
        const za = Number.isFinite(z[ja * nx + ia]) ? z[ja * nx + ia] : this.S.zb0[ja * nx + ia];
        const zb = Number.isFinite(z[jb * nx + ib]) ? z[jb * nx + ib] : this.S.zb0[jb * nx + ib];
        const xa = st.sx(this.cellX(ia)), xb = st.sx(this.cellX(ib));
        const wa = st.sz(this.cellY(ja)), wb = st.sz(this.cellY(jb));
        const ta = st.sy(za), tb = st.sy(zb);
        push(xa, yb, wa); push(xb, yb, wb); push(xa, ta, wa);
        push(xb, yb, wb); push(xb, tb, wb); push(xa, ta, wa);
      }
    };
    edge(Array.from({ length: nx }, (_, i) => [i, 0]));
    edge(Array.from({ length: nx }, (_, i) => [i, ny - 1]));
    edge(Array.from({ length: ny }, (_, j) => [0, j]));
    edge(Array.from({ length: ny }, (_, j) => [nx - 1, j]));
    // block bottom
    const x0 = st.sx(this.cellX(0)), x1 = st.sx(this.cellX(nx - 1));
    const z0 = st.sz(this.cellY(0)), z1 = st.sz(this.cellY(ny - 1));
    for (const [x, zz] of [[x0, z0], [x1, z0], [x0, z1], [x1, z0], [x1, z1], [x0, z1]]) {
      pos.push(x, yb, zz); col.push(0.12, 0.10, 0.09);
    }
    this.skirt.geometry.dispose();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
    g.computeVertexNormals();
    this.skirt.geometry = g;
  }

  dispose() {
    this.stage.scene.remove(this.mesh, this.skirt);
    this.geom.dispose();
    this.mesh.material.dispose();
    this.skirt.geometry.dispose();
    this.skirt.material.dispose();
  }
}
