// UI bindings. Holds view state and notifies main.js through callbacks.
export class Controls {
  constructor(onChange) {
    this.onChange = onChange;
    this.state = {
      scenario: null, seabed: 'simulated', color: 'natural', model: null,
      particles: true, vectors: false, water: true, waves: true, dredge: true, harbour: true,
      exag: 15, t: 0, playing: false, speed: 1,
    };
    const $ = (id) => document.getElementById(id);
    this.el = {
      scenario: $('scenario-select'), model: $('model-select'), timeline: $('timeline'),
      readout: $('time-readout'), exag: $('exag'), exagOut: $('exag-out'), speed: $('speed'),
    };
    this.el.scenario.addEventListener('change', () => this.set({ scenario: this.el.scenario.value }, 'scenario'));
    this.el.model.addEventListener('change', () => this.set({ model: this.el.model.value }));
    document.querySelectorAll('#seabed-mode button').forEach((b) => b.addEventListener('click', () => {
      document.querySelectorAll('#seabed-mode button').forEach((x) => x.classList.toggle('on', x === b));
      this.set({ seabed: b.dataset.mode });
    }));
    document.querySelectorAll('input[name=color]').forEach((r) => r.addEventListener('change', () => {
      if (r.checked) this.set({ color: r.value });
    }));
    const toggles = { 'tg-particles': 'particles', 'tg-vectors': 'vectors', 'tg-water': 'water', 'tg-waves': 'waves',
      'tg-dredge': 'dredge', 'tg-harbour': 'harbour' };
    for (const [id, key] of Object.entries(toggles)) {
      $(id).addEventListener('change', (e) => this.set({ [key]: e.target.checked }));
    }
    this.el.exag.addEventListener('input', () => {
      this.el.exagOut.textContent = `${this.el.exag.value}×`;
      this.set({ exag: Number(this.el.exag.value) }, 'exag');
    });
    this.el.timeline.addEventListener('input', () => this.set({ t: Number(this.el.timeline.value), playing: false }));
    this.el.speed.addEventListener('change', () => this.set({ speed: Number(this.el.speed.value) }));
    $('btn-play').addEventListener('click', () => this.set({ playing: true }));
    $('btn-pause').addEventListener('click', () => this.set({ playing: false }));
    $('btn-reset').addEventListener('click', () => this.set({ t: 0, playing: false }));
  }

  set(patch, reason = 'view') {
    Object.assign(this.state, patch);
    if ('t' in patch) this.el.timeline.value = String(this.state.t);
    this.onChange(this.state, reason);
  }

  populateScenarios(list) {
    this.el.scenario.innerHTML = list.map((s) => `<option value="${s.id}">${s.id} - ${s.description}</option>`).join('');
  }

  populateModels(names, selected) {
    this.el.model.innerHTML = names.map((n) => `<option value="${n}">${n.replace(/_/g, ' ')}</option>`).join('');
    this.el.model.value = selected;
    this.state.model = selected;
  }

  setTimeRange(nt) {
    this.el.timeline.max = String(nt - 1);
    if (this.state.t > nt - 1) this.state.t = 0;
    this.el.timeline.value = String(this.state.t);
  }

  setReadout(text) { this.el.readout.textContent = text; }
}
