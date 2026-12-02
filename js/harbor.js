// Port structures derived from the exported masks: rock breakwaters, a flat concrete
// terminal apron, the navigation-channel outline and the dredging exclusion zone.
// These are schematic context objects; their positions come from the data masks.
import * as THREE from 'three';

export class Harbour {
  constructor(stage, S) {
    this.stage = stage;
    this.S = S;
    this.group = new THREE.Group();
    stage.scene.add(this.group);
    this.outlines = new THREE.Group();
    stage.scene.add(this.outlines);
  }

  build() {
    const { stage, S } = this;
    this.clear();
    const { nx, ny, dx, dy, masks } = S;
    const bwMat = new THREE.MeshStandardMaterial({ color: 0x9a948a, roughness: 1.0, flatShading: true });
    const termMat = new THREE.MeshStandardMaterial({ color: 0x80858c, roughness: 0.92 });   // concrete
    const box = new THREE.BoxGeometry(dx * 0.1, 1, dy * 0.1);
    const rock = new THREE.DodecahedronGeometry(dx * 0.062, 0);   // armour-stone look
    const bwCells = [], termCells = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      if (masks.breakwater[k]) bwCells.push([i, j]);
      if (masks.terminal && masks.terminal[k]) termCells.push([i, j]);
    }
    const crest = 4.0;
    const m = new THREE.Matrix4();
    // breakwater core plus a scatter of armour stones on the crest (schematic)
    const bw = new THREE.InstancedMesh(box, bwMat, bwCells.length);
    const stones = new THREE.InstancedMesh(rock, bwMat, bwCells.length * 4);
    const q = new THREE.Quaternion(), e = new THREE.Euler(), sc = new THREE.Vector3(), p = new THREE.Vector3();
    let ns = 0;
    const rnd = (a) => { const v = Math.sin(a * 91.17) * 43758.5453; return v - Math.floor(v); };
    bwCells.forEach(([i, j], n) => {
      const zb = S.zb0[j * nx + i];
      const base = stage.sy(Math.min(zb, -2));
      const h = Math.max(stage.sy(crest) - base, 0.5);
      const cx = stage.sx(S.x0 + (i + 0.5) * dx), cz = stage.sz(S.y0 + (j + 0.5) * dy);
      m.makeScale(0.92, h, 0.92).setPosition(cx, base + h / 2, cz);
      bw.setMatrixAt(n, m);
      for (let s = 0; s < 4; s++) {
        const r1 = rnd(n * 7 + s), r2 = rnd(n * 13 + s * 3), r3 = rnd(n * 29 + s * 5);
        p.set(cx + (r1 - 0.5) * dx * 0.08, base + h + 0.1 + r3 * 0.4, cz + (r2 - 0.5) * dy * 0.08);
        e.set(r1 * 6.3, r2 * 6.3, r3 * 6.3); q.setFromEuler(e);
        const k = 0.55 + 0.5 * r3; sc.set(k, k * 0.8, k);
        stones.setMatrixAt(ns++, m.compose(p, q, sc));
      }
    });
    this.group.add(bw, stones);

    // terminal: one flat concrete apron over the terminal cells, with a quay-edge line
    // on the basin side. Deliberately schematic (no cranes or containers): the model
    // contains no information about terminal equipment.
    if (termCells.length) {
      const is = termCells.map((c) => c[0]), js = termCells.map((c) => c[1]);
      const i0 = Math.min(...is), i1 = Math.max(...is), j0 = Math.min(...js), j1 = Math.max(...js);
      let zTop = -Infinity;
      for (const [i, j] of termCells) zTop = Math.max(zTop, S.zb0[j * nx + i]);
      const xa = stage.sx(S.x0 + i0 * dx), xb = stage.sx(S.x0 + (i1 + 1) * dx);
      const za = stage.sz(S.y0 + j0 * dy), zb = stage.sz(S.y0 + (j1 + 1) * dy);
      const top = stage.sy(zTop) + 0.25, bottom = stage.sy(-2);
      const apron = new THREE.Mesh(new THREE.BoxGeometry(Math.abs(xb - xa), top - bottom, Math.abs(zb - za)), termMat);
      apron.position.set((xa + xb) / 2, (top + bottom) / 2, (za + zb) / 2);
      this.group.add(apron);
      const edge = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(xa, top + 0.02, za), new THREE.Vector3(xb, top + 0.02, za)]);
      this.group.add(new THREE.Line(edge, new THREE.LineBasicMaterial({ color: 0xd9dee4 })));
    }
    this.buildOutlines();
  }

  /** Dashed outlines for the navigation area and solid outline for exclusion zones. */
  buildOutlines() {
    const { stage, S } = this;
    this.outlines.clear();
    const add = (mask, color, dashed) => {
      const pts = [];
      const { nx, ny, dx, dy } = S;
      const y = stage.sy(0.3);
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        if (!mask[k]) continue;
        const xl = S.x0 + i * dx, xr = xl + dx, yb = S.y0 + j * dy, yt = yb + dy;
        if (i === 0 || !mask[k - 1]) pts.push(stage.sx(xl), y, stage.sz(yb), stage.sx(xl), y, stage.sz(yt));
        if (i === nx - 1 || !mask[k + 1]) pts.push(stage.sx(xr), y, stage.sz(yb), stage.sx(xr), y, stage.sz(yt));
        if (j === 0 || !mask[k - nx]) pts.push(stage.sx(xl), y, stage.sz(yb), stage.sx(xr), y, stage.sz(yb));
        if (j === ny - 1 || !mask[k + nx]) pts.push(stage.sx(xl), y, stage.sz(yt), stage.sx(xr), y, stage.sz(yt));
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
      const mat = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 2, gapSize: 1.5 })
        : new THREE.LineBasicMaterial({ color });
      const ls = new THREE.LineSegments(g, mat);
      if (dashed) ls.computeLineDistances();
      this.outlines.add(ls);
    };
    add(S.masks.navigation, 0xffffff, true);
    if (S.masks.exclusion) add(S.masks.exclusion, 0xff5a5a, false);
  }

  setVisible(v) { this.group.visible = v; }

  clear() {
    for (const g of [this.group, this.outlines]) {
      g.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
      g.clear();
    }
  }

  dispose() {
    this.clear();
    this.stage.scene.remove(this.group, this.outlines);
  }
}
