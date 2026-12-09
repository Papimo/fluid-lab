'use strict';

// GPU time per frame via EXT_disjoint_timer_query_webgl2 (not offered by every browser).
// Queries are read back a few frames later, never blocking.
class GpuTimer {
  constructor(gl) {
    this.gl = gl;
    this.ext = gl ? gl.getExtension('EXT_disjoint_timer_query_webgl2') : null;
    this.pending = [];
    this.free = [];
    this.active = null;
    this.sum = {};
    this.count = {};
  }

  get available() { return !!this.ext; }

  begin(label) {
    if (!this.ext || this.active) return;
    const q = this.free.pop() || this.gl.createQuery();
    this.gl.beginQuery(this.ext.TIME_ELAPSED_EXT, q);
    this.active = { q, label };
  }

  end() {
    if (!this.active) return;
    this.gl.endQuery(this.ext.TIME_ELAPSED_EXT);
    this.pending.push(this.active);
    this.active = null;
  }

  poll() {
    if (!this.ext) return;
    const gl = this.gl;
    const disjoint = gl.getParameter(this.ext.GPU_DISJOINT_EXT);
    while (this.pending.length) {
      const p = this.pending[0];
      if (!gl.getQueryParameter(p.q, gl.QUERY_RESULT_AVAILABLE)) break;
      const ns = gl.getQueryParameter(p.q, gl.QUERY_RESULT);
      this.pending.shift();
      this.free.push(p.q);
      if (disjoint) continue;
      this.sum[p.label] = (this.sum[p.label] || 0) + ns / 1e6;
      this.count[p.label] = (this.count[p.label] || 0) + 1;
    }
  }

  // Average ms per measured frame for each label since the last call; resets the sums.
  take() {
    const out = {};
    for (const k in this.sum) out[k] = this.count[k] ? this.sum[k] / this.count[k] : 0;
    this.sum = {};
    this.count = {};
    return out;
  }
}

// Small performance panel (bottom left): frame rate, CPU (JS) time, GPU time, memory, and the
// limits the user can set (fps cap, max particles, render resolution).
class Dashboard {
  static HISTORY = 120;

  constructor({ gl, settings, getSim, getRenderer, quality, onLimits }) {
    this.gl = gl;
    this.settings = settings;
    this.getSim = getSim;
    this.getRenderer = getRenderer;
    this.quality = quality;
    this.onLimits = onLimits;
    this.gpu = new GpuTimer(gl);
    this.frames = [];          // recent frame intervals (ms)
    this.cpuSum = 0;
    this.frameCount = 0;
    this.intervalSum = 0;
    this.drawCalls = 0;
    this.lastUpdate = 0;
    this._build();
  }

  // ------------------------------------------------------------ measuring

  cpuBegin() { this.cpuStart = performance.now(); }
  cpuEnd() { this.cpuSum += performance.now() - this.cpuStart; }

  frame(intervalMs) {
    this.frames.push(intervalMs);
    if (this.frames.length > Dashboard.HISTORY) this.frames.shift();
    this.intervalSum += intervalMs;
    this.frameCount++;
    this.drawCalls += GLU.stats.drawCalls;
    GLU.stats.drawCalls = 0;
    this.gpu.poll();
    const now = performance.now();
    if (now - this.lastUpdate > 500) {
      this.lastUpdate = now;
      this._update();
    }
  }

  // ------------------------------------------------------------ DOM

  _build() {
    const el = document.createElement('aside');
    el.id = 'dash';
    el.innerHTML = `
      <header><h2>Prestaties</h2><button class="dash-toggle" title="In-/uitklappen (D)">–</button></header>
      <div class="dash-body">
        <canvas class="spark" width="240" height="40"></canvas>
        <div class="dash-grid">
          <span>FPS</span><b data-k="fps">–</b><i><u data-bar="fps"></u></i>
          <span>CPU (JS)</span><b data-k="cpu">–</b><i><u data-bar="cpu"></u></i>
          <span>GPU</span><b data-k="gpu">–</b><i><u data-bar="gpu"></u></i>
          <span>JS-geheugen</span><b data-k="ram">–</b><i><u data-bar="ram"></u></i>
          <span>GPU-geheugen</span><b data-k="vram">–</b><i></i>
          <span data-label="parts">Deeltjes</span><b data-k="parts">–</b><i><u data-bar="parts"></u></i>
          <span>Rooster</span><b data-k="grid">–</b><i></i>
          <span>Passes/frame</span><b data-k="passes">–</b><i></i>
          <span>Kwaliteit</span><b data-k="quality">–</b><i></i>
        </div>
        <h3>Limieten</h3>
        <label class="row">FPS-limiet
          <select data-limit="fpsLimit">
            <option value="0">Geen</option><option value="120">120</option><option value="60">60</option>
            <option value="45">45</option><option value="30">30</option>
          </select>
        </label>
        <label class="row">Max deeltjes <input type="range" data-limit="maxParticles" min="5000" step="1000"><output data-out="maxParticles"></output></label>
        <label class="row">Tekenresolutie <input type="range" data-limit="renderScale" min="0.15" max="0.6" step="0.05"><output data-out="renderScale"></output></label>
        <p class="dash-note">CPU = JS-tijd per frame t.o.v. de frametijd; loopt de GPU achter, dan telt ook het wachten daarop mee. GPU = gemeten tijd van de eigen GPU-passes (als de browser timer-queries aanbiedt; het samenstellen van het beeld valt erbuiten). Systeembrede CPU/GPU-percentages zijn in een browser niet uit te lezen.</p>
      </div>`;
    document.body.appendChild(el);
    this.el = el;
    this.spark = el.querySelector('.spark');
    el.querySelector('.dash-toggle').addEventListener('click', () => this.toggleCollapsed());

    el.querySelectorAll('[data-limit]').forEach(input => {
      const key = input.dataset.limit;
      input.addEventListener(input.tagName === 'SELECT' ? 'change' : 'input', () => {
        let v = parseFloat(input.value);
        if (key === 'maxParticles' && v >= parseFloat(input.max)) v = 0;   // slider at the end = no limit
        this.settings[key] = v;
        this.sync();
        this.onLimits(key);
      });
    });
    this.sync();
    this.setVisible(this.settings.showDash);
  }

  toggleCollapsed() {
    this.el.classList.toggle('collapsed');
    this.el.querySelector('.dash-toggle').textContent = this.el.classList.contains('collapsed') ? '+' : '–';
  }

  setVisible(v) {
    this.settings.showDash = v;
    this.el.hidden = !v;
  }

  // Refresh limit controls from settings (e.g. after a grid rebuild changed the capacity).
  sync() {
    const s = this.settings, sim = this.getSim();
    const el = this.el;
    const fps = el.querySelector('[data-limit="fpsLimit"]');
    fps.value = String(s.fpsLimit);
    const mp = el.querySelector('[data-limit="maxParticles"]');
    const cap = sim && sim.capacity ? sim.capacity : 100000;
    mp.max = String(cap);
    mp.value = String(s.maxParticles > 0 ? Math.min(s.maxParticles, cap) : cap);
    el.querySelector('[data-out="maxParticles"]').textContent =
      s.maxParticles > 0 && s.maxParticles < cap ? `${Math.round(s.maxParticles / 1000)}k` : 'max';
    // Modes without a particle limit (isometric world) hide that control.
    mp.closest('label').hidden = !!(sim && sim.supports && sim.supports.particleLimit === false);
    const rs = el.querySelector('[data-limit="renderScale"]');
    rs.value = String(s.renderScale);
    el.querySelector('[data-out="renderScale"]').textContent = `${Math.round(s.renderScale * 100)}%`;
    const r = this.getRenderer();
    rs.disabled = !!(r && (r.lite || r.fixedScale));
  }

  _set(k, text) { this.el.querySelector(`[data-k="${k}"]`).textContent = text; }

  _bar(k, frac, warn = 0.8) {
    const b = this.el.querySelector(`[data-bar="${k}"]`);
    if (!b) return;
    const f = Math.max(0, Math.min(1, frac || 0));
    b.style.width = `${(f * 100).toFixed(0)}%`;
    b.className = f > warn ? 'hot' : f > warn * 0.75 ? 'warm' : '';
  }

  _update() {
    if (this.el.hidden || !this.frameCount) { this._reset(); return; }
    const sim = this.getSim(), r = this.getRenderer();
    const avgInterval = this.intervalSum / this.frameCount;
    const fps = 1000 / avgInterval;
    const cpuMs = this.cpuSum / this.frameCount;
    const target = this.settings.fpsLimit > 0 ? this.settings.fpsLimit : 60;

    this._set('fps', `${fps.toFixed(0)} (${avgInterval.toFixed(1)} ms)`);
    this._bar('fps', 1 - Math.min(1, fps / target), 0.2);
    this._set('cpu', `${cpuMs.toFixed(1)} ms · ${Math.round((cpuMs / avgInterval) * 100)}%`);
    this._bar('cpu', cpuMs / avgInterval);

    if (this.gpu.available) {
      const g = this.gpu.take();
      const gpuMs = (g.sim || 0) + (g.render || 0);
      this._set('gpu', `${gpuMs.toFixed(1)} ms · sim ${(g.sim || 0).toFixed(1)} / beeld ${(g.render || 0).toFixed(1)}`);
      this._bar('gpu', gpuMs / avgInterval);
    } else {
      this._set('gpu', r && r.lite ? 'n.v.t. (lichte modus)' : 'niet meetbaar in deze browser');
      this._bar('gpu', 0);
    }

    const mem = performance.memory;
    if (mem) {
      this._set('ram', `${(mem.usedJSHeapSize / 1048576).toFixed(0)} / ${(mem.jsHeapSizeLimit / 1048576).toFixed(0)} MB`);
      this._bar('ram', mem.usedJSHeapSize / mem.jsHeapSizeLimit);
    } else {
      this._set('ram', 'n.v.t. (alleen Chrome)');
    }

    const canvasBytes = r && r.canvas ? r.canvas.width * r.canvas.height * 4 * 2 : 0;
    const vram = (r && r.lite ? 0 : GLU.stats.textureBytes) + canvasBytes;
    this._set('vram', `≈ ${(vram / 1048576).toFixed(0)} MB`);

    if (sim) {
      if (sim.statText) {
        this.el.querySelector('[data-label="parts"]').textContent = sim.statLabel || 'Status';
        this._set('parts', sim.statText);
        this._bar('parts', 0);
      } else {
        const lim = sim.limit || sim.capacity || 1;
        this._set('parts', `${sim.alive.toLocaleString('nl-NL')} / ${lim.toLocaleString('nl-NL')}`);
        this._bar('parts', sim.alive / lim, 0.9);
      }
      this._set('grid', `${sim.nx} × ${sim.ny}`);
    }
    this._set('passes', r && r.lite ? '–' : String(Math.round(this.drawCalls / this.frameCount)));
    const q = this.quality();
    this._set('quality', q.text);

    this._drawSpark(target);
    this._reset();
  }

  _reset() {
    this.cpuSum = 0;
    this.intervalSum = 0;
    this.frameCount = 0;
    this.drawCalls = 0;
  }

  // Frame time graph; the dashed line is the target frame time.
  _drawSpark(target) {
    const c = this.spark, ctx = c.getContext('2d');
    const w = c.width, h = c.height;
    ctx.clearRect(0, 0, w, h);
    const maxMs = Math.max(1000 / target * 2, ...this.frames);
    const y = ms => h - (ms / maxMs) * (h - 2) - 1;
    ctx.strokeStyle = 'rgba(255,255,255,0.25)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, y(1000 / target));
    ctx.lineTo(w, y(1000 / target));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = '#4fb3ff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    this.frames.forEach((ms, i) => {
      const x = (i / (Dashboard.HISTORY - 1)) * w;
      if (i === 0) ctx.moveTo(x, y(ms)); else ctx.lineTo(x, y(ms));
    });
    ctx.stroke();
  }
}
