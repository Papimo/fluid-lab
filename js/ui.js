'use strict';

// Control panel, pointer tools, undo/redo and the 2D overlay (faucets, drains, heaters,
// pumps, machine states, shape previews, brush cursor, snap grid) and the colour map legend.
class UI {
  static TOOLS = ['push', 'faucet', 'wall', 'erase', 'drain', 'water', 'machine', 'heat'];
  static HEAT_TEMP = { hot: 90, boil: 150, cold: 0 };
  // Overlay colours per fluid (faucet nozzle, water preview).
  static FLUID_COLOR = { water: '#4fb3ff', oil: '#dcb833', honey: '#cc700d', lava: '#ff6a1a', sand: '#d1b375' };
  // Blueprint overlay colours.
  static BP = { line: '#d4ecff', dim: 'rgba(160, 210, 255, 0.55)', paper: '#0b2140', on: '#3fd8ff', off: '#6b7c93', hot: '#ff9a5a', cold: '#7fc8ff' };
  static STAMP = { won: '#5be38a', lost: '#ff6b6b' };
  static LEGEND = {
    speed: ['Snelheid', '0', '2', '4 m/s'],
    pressure: ['Druk', '0', '0,15', '0,3 bar'],
    temp: ['Temperatuur', '0 °C', '100 °C', '1100 °C'],
  };

  // `panel` is the element holding all controls (the top bar and the sidebar).
  constructor({ settings, sim, history, overlay, panel, getView, onPreset, onReset, onResolution, onDashboard, onSound, onClean, onSidebar, onEco, onZoom, onStopChallenge, getChallenge, backend, onMeasure }) {
    this.getView = getView;
    this.settings = settings;
    this.sim = sim;
    this.history = history;
    this.overlay = overlay;
    this.ctx = overlay.getContext('2d');
    this.panel = panel;
    this.onPreset = onPreset;
    this.onReset = onReset;
    this.onResolution = onResolution;
    this.onDashboard = onDashboard;
    this.onSound = onSound;
    this.onClean = onClean;
    this.onSidebar = onSidebar;
    this.onEco = onEco;
    this.backend = backend;
    this.onMeasure = onMeasure;
    this.onZoom = onZoom;
    this.onStopChallenge = onStopChallenge;
    this.getChallenge = getChallenge;
    this.legend = document.getElementById('legend');

    this.pointer = { inside: false, x: 0, y: 0, down: false, lastX: 0, lastY: 0, lastT: 0, moved: false };
    this.drag = null;
    this.lastWheelPush = 0;
    this.dirty = true;   // something changed that needs a redraw (used while paused)

    this._applySupport();
    this._bindPanel();
    this._bindPointer();
    this._bindKeys();
    this.sync();
  }

  // Hide controls the current simulation (GPU or light mode) cannot do.
  _applySupport() {
    const sup = this.sim.supports;
    this.panel.querySelectorAll('[data-requires]').forEach(el => {
      el.hidden = !sup[el.dataset.requires];
    });
    if (!sup.machines && this.settings.tool === 'machine') this.settings.tool = 'push';
    if (!sup.gpu && this.settings.tool === 'heat') this.settings.tool = 'push';
  }

  // ------------------------------------------------------------ panel

  _bindPanel() {
    const s = this.settings;
    const p = this.panel;

    const changed = key => {
      if (key === 'resolution' || key === 'tankWidth' || key === 'tankHeight') this.onResolution();
      if (key === 'spray' && !s.spray) this.sim.clearDiffuse();
      if (key === 'soundOn' || key === 'volume') this.onSound();
      if (key === 'eco') this.onEco();
      this.sync();
    };
    p.querySelectorAll('[data-setting]:not([data-value])').forEach(el => {
      const key = el.dataset.setting;
      const evt = el.type === 'range' ? 'input' : 'change';
      el.addEventListener(evt, () => {
        if (el.type === 'checkbox') s[key] = el.checked;
        else if (el.type === 'range' || el.dataset.type === 'number') s[key] = parseFloat(el.value);
        else s[key] = el.value;
        changed(key);
      });
    });
    // Segment buttons: one button per value.
    p.querySelectorAll('[data-setting][data-value]').forEach(el =>
      el.addEventListener('click', () => {
        const key = el.dataset.setting, v = el.dataset.type === 'number' ? parseFloat(el.dataset.value) : el.dataset.value;
        if (s[key] === v) return;
        s[key] = v;
        changed(key);
      }));

    p.querySelectorAll('[data-tool]').forEach(el =>
      el.addEventListener('click', () => { s.tool = el.dataset.tool; this.sync(); }));
    p.querySelectorAll('[data-shape]').forEach(el =>
      el.addEventListener('click', () => { s.shape = el.dataset.shape; this.sync(); }));
    p.querySelectorAll('[data-machine]').forEach(el =>
      el.addEventListener('click', () => { s.machine = el.dataset.machine; this.sync(); }));
    p.querySelectorAll('[data-fluid]').forEach(el =>
      el.addEventListener('click', () => { s.fluid = el.dataset.fluid; this.sync(); }));
    p.querySelectorAll('[data-heat]').forEach(el =>
      el.addEventListener('click', () => { s.heatMode = el.dataset.heat; this.sync(); }));
    p.querySelectorAll('[data-preset]').forEach(el =>
      el.addEventListener('click', () => { this.presetMenu(false); this.onPreset(el.dataset.preset); }));
    p.querySelectorAll('[data-goal]').forEach(el =>
      el.addEventListener('click', () => { this.presetMenu(false); this.onPreset(el.dataset.goal, true); }));
    // A click outside the scenario menu closes it.
    window.addEventListener('pointerdown', e => {
      if (!e.target.closest('#presets, [data-action="presets"]')) this.presetMenu(false);
    });
    try { document.body.classList.toggle('flat', localStorage.getItem('lab.glass') === '0'); } catch (e) { /* no storage */ }
    p.querySelectorAll('[data-action]').forEach(el =>
      el.addEventListener('click', () => this.action(el.dataset.action)));
    // Backend (WebGPU / WebGL / light): remembered, and switching needs a fresh page.
    p.querySelectorAll('[data-backend]').forEach(el => el.addEventListener('click', () => {
      if (el.dataset.backend === this.backend) return;
      try { localStorage.setItem('lab.backend', el.dataset.backend); } catch (e) { /* no storage */ }
      const u = new URL(location.href);
      for (const k of ['webgpu', 'webgl', 'lite']) u.searchParams.delete(k);
      if (el.dataset.backend === 'lite') u.searchParams.set('lite', '1');   // also works without storage
      location.href = u.toString();
    }));
  }

  action(name) {
    const s = this.settings, sim = this.sim, h = this.history;
    switch (name) {
      case 'pause': s.paused = !s.paused; break;
      case 'reset': this.onReset(); break;
      case 'bigWave': if (!(sim.wave.big >= 0)) sim.wave.big = 0; break;
      case 'undo': h.undo(); break;
      case 'redo': h.redo(); break;
      case 'dash': this.onDashboard(); break;
      case 'sidebar': this.onSidebar(); break;
      case 'presets': this.presetMenu(); break;
      case 'zoomIn': case 'zoomOut': case 'zoomFit':
      case 'panLeft': case 'panRight': case 'panUp': case 'panDown': this.onZoom(name); return;
      case 'glass': {
        // Plain panels instead of blurred glass (backdrop-filter costs GPU time).
        const flat = document.body.classList.toggle('flat');
        try { localStorage.setItem('lab.glass', flat ? '0' : '1'); } catch (e) { /* no storage */ }
        break;
      }
      case 'measure': this.onMeasure(); return;
      case 'clearWater': sim.clearWater(); break;
      case 'clearObstacles': h.push(); sim.clearObstacles(); break;
      case 'clearFaucets': h.push(); sim.faucets.length = 0; break;
      case 'clearDrains': h.push(); sim.drains.length = 0; break;
      case 'clearHeaters': h.push(); sim.heaters.length = 0; break;
      case 'clean':
        // An empty tank; the built things go into the undo history (water never does).
        h.push();
        sim.clearWater();
        sim.clearObstacles();
        sim.faucets.length = 0;
        sim.drains.length = 0;
        sim.heaters.length = 0;
        if (sim.machines) sim.machines.length = 0;
        sim.wave = { amp: 0, phase: 0, x: 0, vel: 0 };
        s.waveOn = false;
        this.onClean();   // the empty tank takes the current free space
        break;
      case 'clearMachines': h.push(); sim.machines.length = 0; break;
      case 'machinesOn':
      case 'machinesOff':
        h.push();
        for (const m of sim.machines) m.on = name === 'machinesOn';
        break;
    }
    this.sync();
  }

  sync() {
    const s = this.settings, p = this.panel;
    this.dirty = true;
    p.querySelectorAll('[data-setting]:not([data-value])').forEach(el => {
      const v = s[el.dataset.setting];
      if (el.type === 'checkbox') el.checked = !!v;
      else el.value = String(v);
    });
    p.querySelectorAll('[data-setting][data-value]').forEach(el => {
      el.classList.toggle('active', String(s[el.dataset.setting]) === el.dataset.value);
    });
    p.querySelectorAll('output[data-for]').forEach(out => {
      const input = p.querySelector(`[data-setting="${out.dataset.for}"]`);
      const step = parseFloat(input.step) || 1;
      const decimals = step >= 1 ? 0 : Math.min(2, Math.ceil(-Math.log10(step)));
      out.textContent = Number(s[out.dataset.for]).toFixed(decimals);
    });
    p.querySelectorAll('[data-tool]').forEach(el => el.classList.toggle('active', el.dataset.tool === s.tool));
    p.querySelectorAll('[data-shape]').forEach(el => el.classList.toggle('active', el.dataset.shape === s.shape));
    p.querySelectorAll('[data-machine]').forEach(el => el.classList.toggle('active', el.dataset.machine === s.machine));
    p.querySelectorAll('[data-fluid]').forEach(el => el.classList.toggle('active', el.dataset.fluid === s.fluid));
    p.querySelectorAll('[data-heat]').forEach(el => el.classList.toggle('active', el.dataset.heat === s.heatMode));
    p.querySelectorAll('[data-for-fluid]').forEach(el => {
      el.hidden = !el.dataset.forFluid.split(' ').includes(s.fluid);
    });
    p.querySelectorAll('[data-for-tools]').forEach(el => {
      el.hidden = !el.dataset.forTools.split(' ').includes(s.tool);
    });
    p.querySelectorAll('[data-for-view]').forEach(el => {
      el.hidden = el.dataset.forView !== s.view3d || !this.sim.supports.gpu;
    });
    p.querySelector('[data-action="pause"]').classList.toggle('active', s.paused);
    p.querySelector('[data-action="dash"]').classList.toggle('active', s.showDash);
    p.querySelectorAll('[data-action="sidebar"]').forEach(el => el.classList.toggle('active', s.sidebar));
    p.querySelector('[data-action="glass"]').classList.toggle('active', !document.body.classList.contains('flat'));
    p.querySelectorAll('[data-backend]').forEach(el => el.classList.toggle('active', el.dataset.backend === this.backend));
    p.querySelector('[data-action="undo"]').disabled = !this.history.canUndo;
    p.querySelector('[data-action="redo"]').disabled = !this.history.canRedo;
    this.overlay.style.cursor = s.tool === 'push' ? 'grab' : 'crosshair';
    this._syncLegend();
  }

  _syncLegend() {
    const L = UI.LEGEND[this.settings.heatmap];
    this.legend.hidden = !L || !this.sim.supports.gpu;
    if (this.legend.hidden) return;
    this.legend.querySelector('#legend-title').textContent = L[0];
    this.legend.querySelectorAll('.legend-labels span').forEach((el, i) => { el.textContent = L[i + 1]; });
  }

  presetMenu(open) {
    const menu = document.getElementById('presets');
    menu.hidden = open === undefined ? !menu.hidden : !open;
  }

  // Shows the scenario name in the brand panel.
  setPreset(name) {
    const btn = this.panel.querySelector(`[data-preset="${name}"]`);
    if (btn) document.getElementById('scn-name').textContent = btn.textContent;
    this.hint = (PRESETS[name] && PRESETS[name].hint) || null;
    this.panel.querySelectorAll('[data-preset]').forEach(el => el.classList.toggle('active', el === btn));
  }

  // Material and temperature for new faucets and water.
  _fluid() { return { mat: this.settings.fluid, temp: this.settings.fluidTemp }; }

  setStatus(text) {
    this.panel.querySelector('#status').textContent = text;
  }

  setFps(fps, extra) {
    this.panel.querySelector('#fps').textContent = `${fps.toFixed(0)} fps${extra ? ' · ' + extra : ''}`;
  }

  // Label of the measure button while measuring / waiting to copy ('' = normal).
  setMeasure(text) {
    const b = this.panel.querySelector('[data-action="measure"] span');
    b.textContent = text || 'Meet 10 s';
    b.parentElement.classList.toggle('active', !!text);
  }

  setInfo(text) {
    this.panel.querySelector('#info').textContent = text;
  }

  // ------------------------------------------------------------ pointer helpers

  // Pointer -> cell, through the current view (flat or aquarium camera).
  _toCell(e) { return this.getView().toCell(e.clientX, e.clientY); }

  _snap(p) {
    const g = this.settings.snap;
    if (!g) return { x: p.x, y: p.y };
    return { x: Math.round(p.x / g) * g, y: Math.round(p.y / g) * g };
  }

  _nearest(list, x, y, maxDist) {
    let best = null, bestD = maxDist;
    for (const item of list) {
      const d = Math.hypot(item.x - x, item.y - y);
      if (d < bestD) { best = item; bestD = d; }
    }
    return best;
  }

  _heaterAt(x, y) {
    for (const h of this.sim.heaters) if (Math.hypot(h.x - x, h.y - y) < Math.max(h.r, 3)) return h;
    return null;
  }

  // Glass panels (menus, bars, settings) in overlay pixels, so labels can keep clear of them.
  _panelRects(W, H) {
    const o = this.overlay.getBoundingClientRect();
    const kx = W / Math.max(1, o.width), ky = H / Math.max(1, o.height), out = [];
    for (const el of document.querySelectorAll('.glass')) {
      const r = el.getBoundingClientRect();
      if (r.width < 1 || r.height < 1) continue;   // hidden
      out.push({ x0: (r.left - o.left) * kx, y0: (r.top - o.top) * ky, x1: (r.right - o.left) * kx, y1: (r.bottom - o.top) * ky });
    }
    return out;
  }

  // Moves a text box {x, y, w, h} off the panels with the smallest step: sideways or up.
  _clear(b, gap, W) {
    const rects = this.rects || [];
    for (let n = 0; n < 8; n++) {
      const r = rects.find(q => b.x < q.x1 && b.x + b.w > q.x0 && b.y < q.y1 && b.y + b.h > q.y0);
      if (!r) break;
      const opts = [];
      if (r.x1 + gap + b.w <= W) opts.push(['x', r.x1 + gap - b.x]);
      if (r.x0 - gap - b.w >= 0) opts.push(['x', r.x0 - gap - b.w - b.x]);
      if (r.y0 - gap - b.h >= 0) opts.push(['y', r.y0 - gap - b.h - b.y]);
      if (!opts.length) break;
      opts.sort((p, q) => Math.abs(p[1]) - Math.abs(q[1]));
      b[opts[0][0]] += opts[0][1];
    }
    return b;
  }

  _machineAt(x, y) {
    const list = this.sim.machines || [];
    for (let i = list.length - 1; i >= 0; i--) if (Machines.hit(list[i], x, y)) return list[i];
    return null;
  }

  _removeNear(x, y) {
    const sim = this.sim;
    const f = this._nearest(sim.faucets, x, y, 5);
    const d = f ? null : this._nearest(sim.drains, x, y, 6);
    const h = f || d ? null : this._heaterAt(x, y);
    const m = f || d || h ? null : this._machineAt(x, y);
    if (!f && !d && !h && !m) return;
    this.history.push();
    if (f) sim.faucets.splice(sim.faucets.indexOf(f), 1);
    else if (d) sim.drains.splice(sim.drains.indexOf(d), 1);
    else if (h) sim.heaters.splice(sim.heaters.indexOf(h), 1);
    else sim.machines.splice(sim.machines.indexOf(m), 1);
    this.sync();
  }

  // Obstacle shape from drag start a to end b (both already snapped).
  _applyShape(a, b, erase) {
    const s = this.settings, sim = this.sim, r = s.brushSize;
    const len = Math.hypot(b.x - a.x, b.y - a.y);
    switch (s.shape) {
      case 'line':
        sim.paintShape('line', a, b, a, r, erase);
        return true;
      case 'rect':
        if (Math.abs(b.x - a.x) < 1 || Math.abs(b.y - a.y) < 1) return false;
        sim.paintShape('rect', a, b, a, 0, erase);
        return true;
      case 'circle':
        if (len < 1) return false;
        sim.paintShape('circle', a, b, a, len, erase);
        return true;
      case 'ramp': {
        if (Math.abs(b.x - a.x) < 1 || Math.abs(b.y - a.y) < 1) return false;
        const lo = a.y < b.y ? a : b, hi = a.y < b.y ? b : a;
        sim.paintShape('tri', lo, hi, { x: hi.x, y: lo.y }, 0, erase);
        return true;
      }
    }
    return false;
  }

  // ------------------------------------------------------------ pointer events

  _bindPointer() {
    const o = this.overlay, s = this.settings, sim = this.sim, ptr = this.pointer;

    o.addEventListener('contextmenu', e => e.preventDefault());

    o.addEventListener('pointerdown', e => {
      // Aquarium: middle mouse button or Alt + drag turns the camera.
      if ((e.button === 1 || e.altKey) && this.getView().is3D) {
        e.preventDefault();
        o.setPointerCapture(e.pointerId);
        ptr.down = true;
        this.drag = { kind: 'orbit', sx: e.clientX, sy: e.clientY };
        return;
      }
      const { x, y } = this._toCell(e);
      Object.assign(ptr, { down: true, x, y, lastX: x, lastY: y, lastT: e.timeStamp, inside: true });
      if (e.button === 2) { this._removeNear(x, y); ptr.down = false; return; }
      o.setPointerCapture(e.pointerId);
      // A click on a machine (sluice gate, pump, wheel) switches it with every tool, not only
      // the machine tool: the scenario hints say "klik op sluisdeur M1".
      if (e.button === 0 && s.tool !== 'machine') {
        const m = this._machineAt(x, y);
        if (m && m.type !== 'plate') {
          this.history.push();
          this.drag = { kind: 'machine-click', item: m };
          this.sync();
          return;
        }
      }
      const start = this._snap({ x, y });

      switch (s.tool) {
        case 'push':
          this.drag = { kind: 'push' };
          Object.assign(sim.mouse, { active: true, x, y, vx: 0, vy: 0, radius: s.brushSize * 2 });
          o.style.cursor = 'grabbing';
          break;
        case 'faucet': {
          const f = this._nearest(sim.faucets, x, y, 5);
          if (f) {
            this.history.push();
            this.drag = { kind: 'move', item: f, dx: f.x - x, dy: f.y - y };
          } else if (sim.faucets.length < FluidSim.MAX_FAUCETS) {
            this.history.push();
            const nf = { x, y, angle: -Math.PI / 2, carry: 0, ...this._fluid() };
            sim.faucets.push(nf);
            this.drag = { kind: 'faucet-aim', item: nf };
          } else this.setStatus(`Max ${FluidSim.MAX_FAUCETS} kranen`);
          break;
        }
        case 'drain': {
          this.history.push();
          const d = this._nearest(sim.drains, x, y, 6);
          if (d) this.drag = { kind: 'move', item: d, dx: d.x - x, dy: d.y - y };
          else if (sim.drains.length < FluidSim.MAX_DRAINS) {
            const nd = { x, y, r: 3 };
            sim.drains.push(nd);
            this.drag = { kind: 'move', item: nd, dx: 0, dy: 0 };
          } else this.setStatus(`Max ${FluidSim.MAX_DRAINS} afvoeren`);
          break;
        }
        case 'wall':
        case 'erase':
          this.history.push();
          if (s.shape === 'free') {
            this.drag = { kind: 'paint' };
            sim.paint(x, y, x, y, s.brushSize, s.tool === 'erase');
          } else {
            this.drag = { kind: 'shape', a: start, b: start };
          }
          break;
        case 'water':
          this.drag = { kind: 'water', a: start, b: start };
          break;
        case 'heat': {
          this.history.push();
          const h = this._heaterAt(x, y);
          if (h) this.drag = { kind: 'move', item: h, dx: h.x - x, dy: h.y - y };
          else if (sim.heaters.length < FluidSim.MAX_HEATERS) {
            const nh = { x, y, r: Math.max(3, s.brushSize * 2), temp: UI.HEAT_TEMP[s.heatMode] };
            sim.heaters.push(nh);
            this.drag = { kind: 'move', item: nh, dx: 0, dy: 0 };
          } else {
            this.history.undoStack.pop();
            this.setStatus(`Max ${FluidSim.MAX_HEATERS} warmtebronnen`);
          }
          break;
        }
        case 'machine': {
          const m = this._machineAt(x, y);
          this.history.push();
          if (m) this.drag = { kind: 'machine-move', item: m, lastX: x, lastY: y, moved: false };
          else this.drag = { kind: 'machine-new', a: start, b: start };
          break;
        }
      }
      this.sync();
    });

    o.addEventListener('pointermove', e => {
      this.dirty = true;
      if (this.drag && this.drag.kind === 'orbit') {
        const d = this.drag;
        s.aqYaw = ((s.aqYaw - (e.clientX - d.sx) * 0.3 + 540) % 360) - 180;
        s.aqPitch = Math.max(0, Math.min(80, s.aqPitch + (e.clientY - d.sy) * 0.2));
        d.sx = e.clientX;
        d.sy = e.clientY;
        this.sync();
        return;
      }
      const { x, y } = this._toCell(e);
      ptr.inside = true;
      ptr.x = x;
      ptr.y = y;
      if (!ptr.down || !this.drag) return;
      const d = this.drag;
      switch (d.kind) {
        case 'push': {
          const dt = Math.max((e.timeStamp - ptr.lastT) / 1000, 1 / 240);
          const k = 0.5;
          sim.mouse.vx = sim.mouse.vx * (1 - k) + ((x - ptr.lastX) / dt) * k;
          sim.mouse.vy = sim.mouse.vy * (1 - k) + ((y - ptr.lastY) / dt) * k;
          // A hand moves water at most ~3 m/s; faster mouse flicks should not fling it.
          const vmax = 3 * sim.cellsPerMeter, vm = Math.hypot(sim.mouse.vx, sim.mouse.vy);
          if (vm > vmax) { sim.mouse.vx *= vmax / vm; sim.mouse.vy *= vmax / vm; }
          sim.mouse.x = x;
          sim.mouse.y = y;
          ptr.moved = true;
          break;
        }
        case 'move':
          d.item.x = x + d.dx;
          d.item.y = y + d.dy;
          break;
        case 'faucet-aim':
          if (Math.hypot(x - d.item.x, y - d.item.y) > 1.5) d.item.angle = Math.atan2(y - d.item.y, x - d.item.x);
          break;
        case 'paint':
          sim.paint(ptr.lastX, ptr.lastY, x, y, s.brushSize, s.tool === 'erase');
          break;
        case 'shape':
        case 'water':
        case 'machine-new':
          d.b = this._snap({ x, y });
          break;
        case 'machine-move':
          if (d.moved || Math.hypot(x - d.lastX, y - d.lastY) > 1) {
            Machines.move(d.item, x - d.lastX, y - d.lastY);
            d.lastX = x;
            d.lastY = y;
            d.moved = true;
          }
          break;
      }
      ptr.lastX = x;
      ptr.lastY = y;
      ptr.lastT = e.timeStamp;
    });

    const end = () => {
      const d = this.drag;
      if (d) this._finishDrag(d);
      ptr.down = false;
      this.drag = null;
      sim.mouse.active = false;
      this.sync();
    };
    o.addEventListener('pointerup', end);
    o.addEventListener('pointercancel', end);
    o.addEventListener('pointerleave', () => { ptr.inside = false; this.dirty = true; });

    // Scroll over a faucet or pump rotates it.
    o.addEventListener('wheel', e => {
      this.dirty = true;
      const { x, y } = this._toCell(e);
      const f = this._nearest(sim.faucets, x, y, 6);
      const m = f ? null : this._machineAt(x, y);
      const target = f || (m && m.type === 'pump' ? m : null);
      if (!target) {
        // Aquarium: zoom.
        if (this.getView().is3D) {
          e.preventDefault();
          s.aqZoom = Math.max(0.5, Math.min(3, s.aqZoom * Math.exp(-e.deltaY * 0.0015)));
          this.sync();
        }
        return;
      }
      e.preventDefault();
      if (e.timeStamp - this.lastWheelPush > 600) { this.history.push(); this.sync(); }
      this.lastWheelPush = e.timeStamp;
      target.angle += Math.sign(e.deltaY) * 0.12;
    }, { passive: false });
  }

  _finishDrag(d) {
    const s = this.settings, sim = this.sim;
    switch (d.kind) {
      case 'shape':
        if (!this._applyShape(d.a, d.b, s.tool === 'erase')) this.history.undoStack.pop();
        break;
      case 'water': {
        const w = Math.abs(d.b.x - d.a.x), h = Math.abs(d.b.y - d.a.y);
        if (w > 1.5 && h > 1.5) {
          sim.fillRect(Math.min(d.a.x, d.b.x), Math.min(d.a.y, d.b.y), Math.max(d.a.x, d.b.x), Math.max(d.a.y, d.b.y), { skipWater: true, ...this._fluid() });
        } else {
          sim.addBlob(d.a.x, d.a.y, s.brushSize * 1.5, this._fluid());
        }
        break;
      }
      case 'machine-new': {
        if (!Machines.canAdd(sim.machines, s.machine)) {
          this.setStatus(s.machine === 'pump' ? `Max ${Machines.MAX_PUMPS} pompen` : `Max ${Machines.MAX_SOLID} machines`);
          this.history.undoStack.pop();
          break;
        }
        sim.machines.push(Machines.create(s.machine, d.a, d.b, sim.cellsPerMeter));
        break;
      }
      case 'machine-move':
        if (!d.moved && d.item.type !== 'plate') d.item.on = !d.item.on;
        break;
      case 'machine-click':
        d.item.on = !d.item.on;
        break;
    }
  }

  _bindKeys() {
    const s = this.settings;
    window.addEventListener('keydown', e => {
      if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT' && e.target.type !== 'range') return;
      if (e.target.tagName === 'SUMMARY' && e.key === ' ') return;
      const k = e.key.toLowerCase();
      if (e.ctrlKey || e.metaKey) {
        if (k === 'z' && !e.shiftKey) { this.history.undo(); e.preventDefault(); }
        else if (k === 'y' || (k === 'z' && e.shiftKey)) { this.history.redo(); e.preventDefault(); }
        else return;
        this.sync();
        return;
      }
      if (e.altKey) return;
      if (k >= '1' && k <= '8') {
        const tool = UI.TOOLS[+k - 1];
        if (tool === 'machine' && !this.sim.supports.machines) return;
        if (tool === 'heat' && !this.sim.supports.gpu) return;
        s.tool = tool;
      }
      else if (k === ' ') { s.paused = !s.paused; e.preventDefault(); }
      else if (k === 'w') s.waveOn = !s.waveOn;
      else if (k === 'g') this.action('bigWave');
      else if (k === 'k') s.faucetsOn = !s.faucetsOn;
      else if (k === 'v') s.view = s.view === 'water' ? 'particles' : 'water';
      else if (k === 'f' && this.sim.supports.flow) s.flow = !s.flow;
      else if (k === 'd') this.onDashboard();
      else if (k === 'a' && this.sim.supports.gpu) s.view3d = s.view3d === 'aquarium' ? '2d' : 'aquarium';
      else if (k === 'r') this.onReset();
      else if (k === 'h' && this.sim.supports.gpu) {
        const modes = ['off', 'speed', 'pressure', 'temp'];
        s.heatmap = modes[(modes.indexOf(s.heatmap) + 1) % modes.length];
      }
      else if (k === 'm') { s.soundOn = !s.soundOn; this.onSound(); }
      else if (k === 'escape' && this.getChallenge()) { this.onStopChallenge(); return; }
      else if (k === '+' || k === '=') { this.onZoom('zoomIn'); return; }
      else if (k === '-') { this.onZoom('zoomOut'); return; }
      else if (k === '0') { this.onZoom('zoomFit'); return; }
      else if (k.startsWith('arrow') && e.target.type !== 'range') {
        this.onZoom({ arrowleft: 'panLeft', arrowright: 'panRight', arrowup: 'panUp', arrowdown: 'panDown' }[k]);
        e.preventDefault();
        return;
      }
      else return;
      this.sync();
    });
  }

  // Called once per frame: lets the push velocity decay when the pointer stands still.
  update() {
    const m = this.sim.mouse;
    if (!this.pointer.moved) { m.vx *= 0.8; m.vy *= 0.8; }
    this.pointer.moved = false;
  }

  // ------------------------------------------------------------ overlay

  resize() {
    this.dirty = true;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.overlay.width = Math.round(this.overlay.clientWidth * dpr);
    this.overlay.height = Math.round(this.overlay.clientHeight * dpr);
    this.dpr = dpr;
  }

  draw() {
    const ctx = this.ctx, sim = this.sim, s = this.settings;
    const W = this.overlay.width, H = this.overlay.height, dpr = this.dpr || 1;
    ctx.clearRect(0, 0, W, H);
    if (!sim.nx) return;
    const view = this.getView();
    const px = (x, y) => view.toScreen(x, y, W, H);
    const sx = view.scale(sim.nx / 2, sim.ny / 2, W, H), sy = sx;   // overlay px per cell
    const ang = (x, y, a) => view.angle(x, y, a, W, H);             // canvas rotation for a direction
    const shapeTool = s.tool === 'wall' || s.tool === 'erase';

    // Blueprint drawing: light lines, dimmed construction lines, monospace labels.
    const BP = UI.BP, u = Math.max(5 * dpr, Math.min(W, sx * sim.nx) / 160);   // u = 1/160 of the visible width
    const font = `600 ${Math.max(9 * dpr, Math.round(1.45 * u))}px ui-monospace, "DejaVu Sans Mono", monospace`;
    // Labels turn left before the settings sheet (it floats over the field).
    const sheet = document.getElementById('panel');
    let right = W;
    if (!sheet.hidden) {
      const o = this.overlay.getBoundingClientRect(), r = sheet.getBoundingClientRect();
      right = Math.min(W, (r.left - o.left) * W / Math.max(1, o.width));
    }
    this.rects = this._panelRects(W, H);
    const free = (x0, y0, x1, y1) => !this.rects.some(r => x0 < r.x1 && x1 > r.x0 && y0 < r.y1 && y1 > r.y0);
    const tag = (x, y, text, dx = 1, dy = -1) => {
      if (x + 18 * u > right) dx = -1;
      if (y - 8 * u < 0) dy = 1;
      // Turn the label to a side where no panel covers it.
      ctx.font = font;
      const tw = ctx.measureText(text).width, th = 1.6 * u;
      const box = (ex, ey) => {
        const tx = x + ex * 7 * u, ty = y + ey * 5 * u;
        return ex > 0 ? [tx, ty - th, tx + tw, ty + th] : [tx - tw, ty - th, tx, ty + th];
      };
      if (!free(...box(dx, dy))) {
        const alt = [[dx, -dy], [-dx, dy], [-dx, -dy]].find(([ex, ey]) => free(...box(ex, ey)));
        if (alt) [dx, dy] = alt;
      }
      const lx = x + dx * 5 * u, ly = y + dy * 5 * u;
      const lw = ctx.lineWidth;
      ctx.strokeStyle = BP.dim;
      ctx.lineWidth = Math.max(1, 0.15 * u);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(lx, ly);
      ctx.lineTo(lx + dx * 1.5 * u, ly);
      ctx.stroke();
      ctx.fillStyle = BP.line;
      ctx.font = font;
      ctx.textBaseline = 'middle';
      ctx.textAlign = dx > 0 ? 'left' : 'right';
      ctx.fillText(text, lx + dx * 2 * u, ly);
      ctx.lineWidth = lw;
    };
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.lineWidth = Math.max(1, 0.2 * u);

    // Snap grid dots while placing shapes.
    if (s.snap && (shapeTool && s.shape !== 'free' || s.tool === 'water' || s.tool === 'machine')) {
      ctx.fillStyle = 'rgba(140, 220, 255, 0.35)';
      const r = 1.5 * dpr;
      for (let y = 0; y <= sim.ny; y += s.snap) {
        for (let x = 0; x <= sim.nx; x += s.snap) {
          const [cx, cy] = px(x, y);
          ctx.fillRect(cx - r / 2, cy - r / 2, r, r);
        }
      }
    }

    // Ruler in metres along the top edge.
    if (!view.is3D) {
      const cpm = sim.cellsPerMeter, step = cpm / 10;
      ctx.strokeStyle = BP.line;
      ctx.fillStyle = BP.line;
      ctx.font = font;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.beginPath();
      for (let k = 0; k * step <= sim.nx + 1e-6; k++) {
        const [x] = px(k * step, sim.ny), big = k % 10 === 0, mid = k % 5 === 0;
        ctx.moveTo(x, 0);
        ctx.lineTo(x, (big ? 2.2 : mid ? 1.4 : 0.8) * u);
        if (big && k > 0 && free(x, 0, x + 6 * u, 4.2 * u)) ctx.fillText(`${k / 10} m`, x + 0.6 * u, 2.4 * u);
      }
      ctx.stroke();
    }

    // Drains: a circle with a cross.
    sim.drains.forEach((d, i) => {
      const [cx, cy] = px(d.x, d.y), r = d.r * sx, q = r * 0.7;
      ctx.strokeStyle = BP.line;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.moveTo(cx - q, cy - q); ctx.lineTo(cx + q, cy + q);
      ctx.moveTo(cx + q, cy - q); ctx.lineTo(cx - q, cy + q);
      ctx.stroke();
      tag(cx - r * 0.7, cy - r * 0.7, `A${i + 1} · AFVOER`, -1);
    });

    // Heaters: a resistor zigzag in a dashed circle; cold sources in blue, very hot ones in orange.
    sim.heaters.forEach((h, i) => {
      const [cx, cy] = px(h.x, h.y), r = h.r * sx, z = Math.min(r * 0.8, 4 * u);
      ctx.strokeStyle = h.temp > 100 ? BP.hot : h.temp < 20 ? BP.cold : BP.dim;
      ctx.setLineDash([0.8 * u, 0.6 * u]);
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = h.temp > 100 ? BP.hot : h.temp < 20 ? BP.cold : BP.line;
      ctx.beginPath();
      ctx.moveTo(cx - z, cy);
      for (let k = 0; k < 6; k++) ctx.lineTo(cx - z * 0.75 + k * z * 0.3, cy + (k % 2 ? 1 : -1) * z * 0.3);
      ctx.lineTo(cx + z, cy);
      ctx.stroke();
      tag(cx + r * 0.7, cy - r * 0.7, `W${i + 1} · ${h.temp} °C`);
    });

    this._drawMachines(px, sx, dpr, ang, u, tag);

    // Faucets: a double-line pipe with a centre line, a valve and a fluid-coloured square at the mouth.
    const width = s.flowWidth * sim.cellsPerMeter;
    sim.faucets.forEach((f, i) => {
      const [cx, cy] = px(f.x, f.y);
      const r = Math.max(4 * dpr, width * sy * 0.65), len = Math.max(46 * dpr, 12 * u), vs = Math.min(r * 1.3, 2.2 * u);
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(ang(f.x, f.y, f.angle));
      ctx.strokeStyle = BP.line;
      ctx.beginPath();
      ctx.moveTo(-len, -r); ctx.lineTo(0, -r); ctx.lineTo(0, r); ctx.lineTo(-len, r);
      ctx.stroke();
      ctx.strokeStyle = BP.dim;
      ctx.setLineDash([1.2 * u, 0.6 * u, 0.3 * u, 0.6 * u]);
      ctx.beginPath();
      ctx.moveTo(-len, 0); ctx.lineTo(2 * u, 0);
      ctx.stroke();
      ctx.setLineDash([]);
      // Valve (bow tie with a stem).
      const vx = -len * 0.55;
      ctx.fillStyle = BP.paper;
      ctx.strokeStyle = BP.line;
      ctx.beginPath();
      ctx.moveTo(vx - vs, -vs); ctx.lineTo(vx + vs, vs); ctx.lineTo(vx + vs, -vs); ctx.lineTo(vx - vs, vs);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(vx, -vs); ctx.lineTo(vx, -vs - 1.6 * u);
      ctx.moveTo(vx - 1.4 * u, -vs - 1.6 * u); ctx.lineTo(vx + 1.4 * u, -vs - 1.6 * u);
      ctx.stroke();
      const b = 1.1 * u;
      ctx.fillStyle = s.faucetsOn ? (UI.FLUID_COLOR[f.mat] || UI.FLUID_COLOR.water) : BP.off;
      ctx.fillRect(-b * 2.2, -b / 2, b, b);
      ctx.restore();
      tag(cx, cy, `K${i + 1} · KRAAN`);
    });
    ctx.restore();

    this._drawPreview(px, sx, dpr);
    this._drawChallenge(px, u, tag, right, W, H);
    this._drawHint(u, W, H);

    const ptr = this.pointer;
    const brushCursor = s.tool === 'push' || (shapeTool && s.shape === 'free') || (shapeTool && s.shape === 'line' && !this.drag);
    if (ptr.inside && brushCursor) {
      const [cx, cy] = px(ptr.x, ptr.y);
      const r = (s.tool === 'push' ? s.brushSize * 2 : s.brushSize) * sx;
      ctx.strokeStyle = s.tool === 'erase' ? 'rgba(255, 120, 120, 0.8)' : 'rgba(160, 225, 255, 0.7)';
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (ptr.inside && s.tool === 'water' && !this.drag) {
      const [cx, cy] = px(ptr.x, ptr.y);
      ctx.strokeStyle = 'rgba(120, 200, 255, 0.8)';
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      ctx.arc(cx, cy, s.brushSize * 1.5 * sx, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // Pumps are not drawn by the GPU (they are not solid): P&ID pump symbol over a dashed duct.
  // Every machine gets a label and an on/off badge (cyan on, grey off).
  _drawMachines(px, sx, dpr, ang, u, tag) {
    const ctx = this.ctx, list = this.sim.machines || [], BP = UI.BP;
    const t = performance.now() / 1000;
    const NAME = { wheel: 'SCHEPRAD', gate: 'SLUISDEUR', slider: 'SCHUIF', plate: 'SCHOT' };
    let nP = 0, nM = 0;
    for (const m of list) {
      if (m.type === 'pump') {
        const [cx, cy] = px(m.x, m.y);
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(ang(m.x, m.y, m.angle));
        const L = m.len * sx, Wd = m.width * sx, r = Math.min(2.6 * u, Wd * 1.2);
        ctx.strokeStyle = BP.dim;
        ctx.setLineDash([0.6 * u, 0.6 * u]);
        ctx.strokeRect(-L, -Wd, 2 * L, 2 * Wd);
        // Moving chevrons show the direction while the pump runs.
        const step = 14 * dpr, off = m.on ? ((t * 40 * dpr) % step) : 0;
        ctx.setLineDash([]);
        ctx.strokeStyle = m.on ? BP.on : BP.off;
        ctx.beginPath();
        for (let x = -L + off; x < L - 4 * dpr; x += step) {
          if (Math.abs(x + 2.5 * dpr) < r + 3 * dpr) continue;
          ctx.moveTo(x, -Wd * 0.5);
          ctx.lineTo(x + 5 * dpr, 0);
          ctx.lineTo(x, Wd * 0.5);
        }
        ctx.stroke();
        ctx.fillStyle = BP.paper;
        ctx.strokeStyle = BP.line;
        ctx.beginPath();
        ctx.arc(0, 0, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(-r * 0.55, -r * 0.6); ctx.lineTo(r * 0.75, 0); ctx.lineTo(-r * 0.55, r * 0.6);
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
        this._badge(cx, cy, m.on, u);
        tag(cx, cy, `P${++nP} · POMP · ${m.on ? 'AAN' : 'UIT'}`);
        continue;
      }
      const anchor = m.type === 'gate' ? [m.x, m.cy + m.h / 2 + 1.5]
        : m.type === 'slider' || m.type === 'plate' ? [m.x, m.y + m.hh + 1.5] : [m.x, m.y];
      const [bx, by] = px(anchor[0], anchor[1]);
      if (m.type === 'wheel') {
        const r = m.r * sx;
        ctx.strokeStyle = BP.dim;
        ctx.lineWidth = Math.max(1, 0.15 * u);
        ctx.beginPath();
        ctx.moveTo(bx - r - 1.5 * u, by); ctx.lineTo(bx + r + 1.5 * u, by);
        ctx.moveTo(bx, by - r - 1.5 * u); ctx.lineTo(bx, by + r + 1.5 * u);
        ctx.stroke();
        ctx.lineWidth = Math.max(1, 0.2 * u);
      }
      if (m.type === 'slider') {
        const [ax, ay] = px(m.x0, m.y0), [ex, ey] = px(m.x1, m.y1);
        ctx.strokeStyle = BP.dim;
        ctx.setLineDash([1.2 * u, 0.6 * u, 0.3 * u, 0.6 * u]);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      const label = `M${++nM} · ${NAME[m.type] || m.type.toUpperCase()}`;
      if (m.type === 'plate') { tag(bx, by, label); continue; }   // no on/off state
      this._badge(bx, by, m.on, u);
      tag(bx, by, `${label} · ${m.on ? 'AAN' : 'UIT'}`);
    }
  }

  // Operating note of the scenario (PRESETS.x.hint) in the lower left, above the playback bar.
  _drawHint(u, W, H) {
    const lines = this.hint;
    if (!lines || !lines.length) return;
    const ctx = this.ctx, BP = UI.BP, dpr = this.dpr || 1;
    const fs = Math.max(9 * dpr, 1.35 * u), lh = 1.35 * fs, pad = 1.1 * u;
    ctx.save();
    ctx.font = `600 ${Math.round(fs)}px ui-monospace, "DejaVu Sans Mono", monospace`;
    const bw = pad * 2 + Math.max(ctx.measureText('BEDIENING').width, ...lines.map(l => ctx.measureText(l).width));
    const bh = pad * 2 + lh * (lines.length + 1.2);
    const o = this.overlay.getBoundingClientRect(), barEl = document.querySelector('.lab-play');
    const barTop = barEl ? (barEl.getBoundingClientRect().top - o.top) * H / Math.max(1, o.height) : H;
    const b = this._clear({ x: 2 * u, y: Math.min(H, barTop) - bh - 2 * u, w: bw, h: bh }, 2 * u, W);
    const bx = b.x, by = b.y;
    ctx.fillStyle = 'rgba(11, 33, 64, 0.85)';
    ctx.fillRect(bx, by, bw, bh);
    ctx.strokeStyle = BP.line;
    ctx.lineWidth = Math.max(1, 0.18 * u);
    ctx.strokeRect(bx, by, bw, bh);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillStyle = BP.dim;
    ctx.fillText('BEDIENING', bx + pad, by + pad);
    ctx.fillStyle = BP.line;
    lines.forEach((l, i) => ctx.fillText(l, bx + pad, by + pad + lh * (i + 1.2)));
    ctx.restore();
  }

  _badge(x, y, on, u) {
    const ctx = this.ctx, b = Math.max(6 * this.dpr, 1.2 * u);
    ctx.fillStyle = on ? UI.BP.on : UI.BP.off;
    ctx.strokeStyle = UI.BP.paper;
    ctx.lineWidth = Math.max(1, 0.2 * u);
    ctx.fillRect(x - b / 2, y - b / 2, b, b);
    ctx.strokeRect(x - b / 2, y - b / 2, b, b);
  }

  // Assignment in blueprint style: dashed zones with their water fraction and level marks, a
  // title block in the lower right corner and, once decided, a stamp across the drawing.
  _drawChallenge(px, u, tag, right, W, H) {
    const c = this.getChallenge && this.getChallenge();
    if (!c) return;
    const ctx = this.ctx, sim = this.sim, BP = UI.BP, dpr = this.dpr || 1, fill = c.fill || {};
    const mono = size => `600 ${Math.round(size)}px ui-monospace, "DejaVu Sans Mono", monospace`;
    const fs = Math.max(9 * dpr, 1.45 * u);
    ctx.save();
    ctx.lineWidth = Math.max(1, 0.18 * u);

    for (const [k, z] of Object.entries(c.def.zones)) {
      const [x0, y0, x1, y1] = c.rects ? c.rects[k] : z.rect;
      const [ax, ay] = px(x0 * sim.nx, y1 * sim.ny), [bx, by] = px(x1 * sim.nx, y0 * sim.ny);
      ctx.setLineDash([6 * dpr, 4 * dpr]);
      ctx.strokeStyle = BP.on;
      ctx.strokeRect(ax, ay, bx - ax, by - ay);
      ctx.setLineDash([]);
      if (z.mark !== undefined) {
        // Level line with arrowheads on both sides, like a water level on a drawing.
        const my = by + (ay - by) * z.mark, t = 0.9 * u;
        ctx.strokeStyle = ctx.fillStyle = BP.hot;
        ctx.beginPath();
        ctx.moveTo(ax - t, my); ctx.lineTo(bx + t, my);
        ctx.stroke();
        for (const x of [ax - t, bx + t]) {
          ctx.beginPath();
          ctx.moveTo(x, my); ctx.lineTo(x - t * 0.7, my - t); ctx.lineTo(x + t * 0.7, my - t);
          ctx.fill();
        }
        ctx.font = mono(fs);
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(`${Math.round(z.mark * 100)} %`, bx + 1.6 * t, my - 0.2 * u);
      }
      tag(bx, ay, `${z.label} · ${Math.round((fill[k] || 0) * 100)} %`);
    }

    // Title block: OPDRACHT | title, the assignment, the status and a progress bar.
    const pad = 1.2 * u, lh = 1.35 * fs, bw = Math.min(64 * u, right - 4 * u);
    ctx.font = mono(fs);
    const lines = [];
    let line = '';
    for (const word of c.def.text.split(' ')) {
      const test = line ? `${line} ${word}` : word;
      if (ctx.measureText(test).width > bw - 2 * pad && line) { lines.push(line); line = word; } else line = test;
    }
    if (line) lines.push(line);
    const status = c.result ? c.result.reason : c.status.text;
    const bh = pad * 2 + lh * (lines.length + 3.4);
    // Above the playback bar when the field reaches the bottom of the window.
    const o = this.overlay.getBoundingClientRect(), bar = document.querySelector('.lab-play').getBoundingClientRect();
    const barTop = (bar.top - o.top) * H / Math.max(1, o.height);
    const b = this._clear({ x: right - bw - 2 * u, y: Math.min(H, barTop) - bh - 2 * u, w: bw, h: bh }, 2 * u, W);
    const bx = b.x, by = b.y;
    ctx.fillStyle = 'rgba(11, 33, 64, 0.88)';
    ctx.fillRect(bx, by, bw, bh);
    ctx.strokeStyle = BP.line;
    ctx.strokeRect(bx, by, bw, bh);
    ctx.strokeRect(bx + 0.4 * u, by + 0.4 * u, bw - 0.8 * u, bh - 0.8 * u);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    let y = by + pad;
    ctx.fillStyle = BP.dim;
    ctx.fillText('OPDRACHT', bx + pad, y);
    const lw = ctx.measureText('OPDRACHT  ').width;
    ctx.fillStyle = BP.line;
    ctx.font = mono(fs * 1.15);
    ctx.fillText(c.def.title.toUpperCase(), bx + pad + lw, y - 0.1 * fs);
    ctx.font = mono(fs);
    y += lh * 1.3;
    ctx.beginPath();
    ctx.moveTo(bx + 0.4 * u, y - lh * 0.3); ctx.lineTo(bx + bw - 0.4 * u, y - lh * 0.3);
    ctx.stroke();
    ctx.fillStyle = BP.dim;
    for (const l of lines) { ctx.fillText(l, bx + pad, y); y += lh; }
    ctx.fillStyle = c.result ? (c.result.won ? UI.STAMP.won : UI.STAMP.lost) : BP.on;
    ctx.fillText(status, bx + pad, y + 0.2 * lh);
    y += lh * 1.2;
    const pw = bw - 2 * pad, ph = 0.7 * u, prog = c.result ? 1 : Math.max(0, Math.min(1, c.status.progress || 0));
    ctx.strokeStyle = BP.dim;
    ctx.strokeRect(bx + pad, y + 0.2 * lh, pw, ph);
    ctx.fillRect(bx + pad, y + 0.2 * lh, pw * prog, ph);

    // Stamp: rotated double frame with GOEDGEKEURD / AFGEKEURD.
    if (c.result) {
      const won = c.result.won, col = won ? UI.STAMP.won : UI.STAMP.lost;
      const big = Math.max(22 * dpr, 6 * u), word = won ? 'GOEDGEKEURD' : 'AFGEKEURD';
      ctx.save();
      ctx.translate(Math.min(W / 2, right / 2 + 2 * u), H * 0.42);
      ctx.rotate(-0.12);
      ctx.font = mono(big);
      const tw = ctx.measureText(word).width, sw = tw + big * 1.2, sh = big * 2.3;
      ctx.globalAlpha = 0.9;
      ctx.strokeStyle = ctx.fillStyle = col;
      ctx.lineWidth = Math.max(2, 0.12 * big);
      ctx.strokeRect(-sw / 2, -sh / 2, sw, sh);
      ctx.lineWidth = Math.max(1, 0.04 * big);
      ctx.strokeRect(-sw / 2 + 0.18 * big, -sh / 2 + 0.18 * big, sw - 0.36 * big, sh - 0.36 * big);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(word, 0, -0.15 * big);
      ctx.font = mono(Math.max(9 * dpr, 0.3 * big));
      ctx.fillText('R = OPNIEUW · ESC = STOPPEN', 0, 0.62 * big);
      ctx.restore();
    }
    ctx.restore();
  }

  // Dashed preview of the shape / water block / machine being dragged.
  _drawPreview(px, sx, dpr) {
    const d = this.drag, s = this.settings, ctx = this.ctx;
    if (!d || !(d.kind === 'shape' || d.kind === 'water' || d.kind === 'machine-new')) return;
    const [ax, ay] = px(d.a.x, d.a.y), [bx, by] = px(d.b.x, d.b.y);
    ctx.save();
    ctx.setLineDash([5 * dpr, 4 * dpr]);
    ctx.lineWidth = 1.5 * dpr;
    ctx.strokeStyle = d.kind === 'water' ? (this.sim.supports.gpu ? UI.FLUID_COLOR[s.fluid] : 'rgba(120, 200, 255, 0.9)')
      : s.tool === 'erase' ? 'rgba(255, 120, 120, 0.9)' : 'rgba(160, 225, 255, 0.9)';
    ctx.beginPath();
    // Closed outline through cell-space points (projected, so it also works in the aquarium).
    const poly = pts => {
      pts.forEach(([x, y], i) => {
        const [qx, qy] = px(x, y);
        if (i === 0) ctx.moveTo(qx, qy); else ctx.lineTo(qx, qy);
      });
      ctx.closePath();
    };
    const kind = d.kind === 'shape' ? s.shape : d.kind === 'water' ? 'rect' : s.machine;
    switch (kind) {
      case 'line':
        ctx.lineWidth = Math.max(1.5 * dpr, s.brushSize * 2 * sx);
        ctx.lineCap = 'round';
        ctx.globalAlpha = 0.35;
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        break;
      case 'rect':
      case 'gate':
      case 'plate':
        poly([[d.a.x, d.a.y], [d.b.x, d.a.y], [d.b.x, d.b.y], [d.a.x, d.b.y]]);
        break;
      case 'circle':
      case 'wheel': {
        const r = Math.hypot(d.b.x - d.a.x, d.b.y - d.a.y), pts = [];
        for (let i = 0; i < 48; i++) {
          const t = (i / 48) * Math.PI * 2;
          pts.push([d.a.x + Math.cos(t) * r, d.a.y + Math.sin(t) * r]);
        }
        poly(pts);
        break;
      }
      case 'ramp': {
        const lo = d.a.y < d.b.y ? d.a : d.b, hi = d.a.y < d.b.y ? d.b : d.a;
        poly([[lo.x, lo.y], [hi.x, hi.y], [hi.x, lo.y]]);
        break;
      }
      default:   // pump, slider: direction/travel arrow
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.arc(bx, by, 3 * dpr, 0, Math.PI * 2);
    }
    ctx.stroke();
    ctx.restore();
  }
}
