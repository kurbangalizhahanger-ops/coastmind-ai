// Renderer, camera, lights and the model-to-scene coordinate mapping.
// Scene units: 1 unit = 10 m horizontally. Vertical = elevation [m] x exaggeration / 10.
// Model x (alongshore) -> scene X; model y (cross-shore, landward) -> scene -Z
// (so the offshore boundary faces the default camera).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export const H_SCALE = 0.1;

/** Subtle vertical gradient for the background (dark control-room navy). */
function skyTexture() {
  const c = document.createElement('canvas');
  c.width = 4; c.height = 256;
  const g = c.getContext('2d');
  const grd = g.createLinearGradient(0, 0, 0, 256);
  grd.addColorStop(0, '#050c16');
  grd.addColorStop(0.6, '#0b1a2c');
  grd.addColorStop(1, '#16304a');
  g.fillStyle = grd;
  g.fillRect(0, 0, 4, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class Stage {
  constructor(container) {
    this.container = container;
    this.exag = 15;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x08121f, 1);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = skyTexture();
    this.scene.fog = new THREE.Fog(0x0b1828, 600, 1400);
    this.camera = new THREE.PerspectiveCamera(45, 1, 1, 4000);
    this.camera.position.set(-170, 230, 330);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, -10, -20);
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.enableDamping = true;

    this.scene.add(new THREE.HemisphereLight(0xcfe4ff, 0x2a2418, 1.0));
    const sun = new THREE.DirectionalLight(0xfff1dc, 1.9);
    sun.position.set(-190, 320, 200);    // same direction as the water shader's sun glint
    this.scene.add(sun);
    const fill = new THREE.DirectionalLight(0x9fbfff, 0.35);
    fill.position.set(220, 120, -260);
    this.scene.add(fill);

    const grid = new THREE.GridHelper(600, 30, 0x1d3756, 0x12263d);
    grid.position.y = -40;
    this.scene.add(grid);

    this._resize = () => this.resize();
    window.addEventListener('resize', this._resize);
    this.resize();
  }

  /** Set domain size (metres) so the coordinate mapping is centred. */
  setDomain(lx, ly, x0 = 0, y0 = 0) {
    this.lx = lx; this.ly = ly; this.x0 = x0; this.y0 = y0;
  }

  sx(x) { return (x - this.x0 - this.lx / 2) * H_SCALE; }
  sz(y) { return -(y - this.y0 - this.ly / 2) * H_SCALE; }
  sy(z) { return z * this.exag * H_SCALE; }

  resize() {
    const w = this.container.clientWidth || 800;
    const h = this.container.clientHeight || 600;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
