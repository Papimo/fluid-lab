'use strict';

// Light mode for devices without WebGL2 / float render targets (or forced with ?lite):
// the same FLIP method on the CPU with a coarse grid and fewer particles, drawn with Canvas2D.
// Exposes the same interface as FluidSim / Renderer so the UI works unchanged; machines,
// spray and flow arrows are not available here.

// Shape distance functions shared with the GPU brush (cells, negative inside).
const LiteSDF = {
  seg(px, py, ax, ay, bx, by) {
    const pax = px - ax, pay = py - ay, bax = bx - ax, bay = by - ay;
    const h = Math.max(0, Math.min(1, (pax * bax + pay * bay) / Math.max(bax * bax + bay * bay, 1e-6)));
    return Math.hypot(pax - bax * h, pay - bay * h);
  },
  box(px, py, cx, cy, hx, hy) {
    const dx = Math.abs(px - cx) - hx, dy = Math.abs(py - cy) - hy;
    return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0);
  },
  tri(px, py, a, b, c) {
    const e = [[b.x - a.x, b.y - a.y], [c.x - b.x, c.y - b.y], [a.x - c.x, a.y - c.y]];
    const v = [[px - a.x, py - a.y], [px - b.x, py - b.y], [px - c.x, py - c.y]];
    const sg = Math.sign(e[0][0] * e[2][1] - e[0][1] * e[2][0]);
    let dmin = Infinity, smin = Infinity;
    for (let i = 0; i < 3; i++) {
      const [ex, ey] = e[i], [vx, vy] = v[i];
      const t = Math.max(0, Math.min(1, (vx * ex + vy * ey) / (ex * ex + ey * ey)));
      const qx = vx - ex * t, qy = vy - ey * t;
      dmin = Math.min(dmin, qx * qx + qy * qy);
      smin = Math.min(smin, sg * (vx * ey - vy * ex));
    }
    return -Math.sqrt(dmin) * Math.sign(smin);
  },
};

class LiteSim {
  static MAX_FAUCETS = 4;
  static MAX_DRAINS = 4;
  static REST_DENSITY = 4;
  static CAPACITY = 14000;

  constructor(settings) {
    this.settings = settings;
    this.supports = { machines: false, spray: false, flow: false, gpu: false, cpu: true };
    this.faucets = [];
    this.drains = [];
    this.heaters = [];   // not simulated in light mode
    this.mouse = { active: false, x: 0, y: 0, vx: 0, vy: 0, radius: 4 };
    this.wave = { amp: 0, phase: 0, x: 0, vel: 0 };
    this.alive = 0;
    this.full = false;
    this.capacity = LiteSim.CAPACITY;
  }

  get gridSize() { return [this.nx, this.ny]; }
  get cellsPerMeter() { return this.ny / (3 * (this.settings.tankHeight || 1)); }
  get drawCount() { return this.alive; }
  get limit() {
    const m = this.settings.maxParticles;
    return m > 0 ? Math.min(this.capacity, Math.floor(m)) : this.capacity;
  }

  init(nx, ny) {
    this.nx = nx;
    this.ny = ny;
    const nf = (nx + 1) * (ny + 1), nc = nx * ny;
    this.u = new Float32Array(nf);
    this.v = new Float32Array(nf);
    this.uOld = new Float32Array(nf);
    this.vOld = new Float32Array(nf);
    this.wu = new Float32Array(nf);
    this.wv = new Float32Array(nf);
    this.dens = new Float32Array(nc);
    this.type = new Uint8Array(nc);   // 0 air, 1 fluid, 2 solid
    this.mask = new Uint8Array(nc * 4);
    const cap = this.capacity;
    this.px = new Float32Array(cap);
    this.py = new Float32Array(cap);
    this.pvx = new Float32Array(cap);
    this.pvy = new Float32Array(cap);
    this.alive = 0;
    this.wave = { amp: 0, phase: 0, x: 0, vel: 0 };
  }

  // ------------------------------------------------------------ water

  clearWater() { this.alive = 0; }
  clearDiffuse() {}
  updateDiffuse() {}
  pollStats() {}

  _add(x, y, vx, vy) {
    if (this.alive >= this.limit) { this.full = true; return false; }
    const i = this.alive++;
    this.px[i] = x; this.py[i] = y; this.pvx[i] = vx; this.pvy[i] = vy;
    return true;
  }

  fillRect(x0, y0, x1, y1, opts = {}) {
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, r = (x1 - x0) / 2;
    for (let y = y0 + 0.25; y < y1; y += 0.5) {
      for (let x = x0 + 0.25; x < x1; x += 0.5) {
        if (opts.circle && Math.hypot(x - cx, y - cy) > r) continue;
        if (this._solidAt(x, y)) continue;
        if (opts.skipWater && this.dens[this._cell(x, y)] > 0.5 * LiteSim.REST_DENSITY) continue;
        if (!this._add(x + (Math.random() - 0.5) * 0.2, y + (Math.random() - 0.5) * 0.2, 0, 0)) return;
      }
    }
  }

  addBlob(x, y, r) { this.fillRect(x - r, y - r, x + r, y + r, { circle: true, skipWater: true }); }

  // ------------------------------------------------------------ obstacles

  setObstacles(data) { this.mask.set(data); }
  getObstacles() { return this.mask.slice(); }
  clearObstacles() { this.mask.fill(0); }

  paintShape(shape, a, b, c, radius, erase) {
    let x0, y0, x1, y1;
    if (shape === 'circle') { x0 = a.x - radius; x1 = a.x + radius; y0 = a.y - radius; y1 = a.y + radius; }
    else {
      const xs = [a.x, b.x].concat(shape === 'tri' ? [c.x] : []), ys = [a.y, b.y].concat(shape === 'tri' ? [c.y] : []);
      const pad = shape === 'line' ? radius : 0;
      x0 = Math.min(...xs) - pad; x1 = Math.max(...xs) + pad; y0 = Math.min(...ys) - pad; y1 = Math.max(...ys) + pad;
    }
    for (let j = Math.max(0, Math.floor(y0 - 1)); j <= Math.min(this.ny - 1, Math.ceil(y1 + 1)); j++) {
      for (let i = Math.max(0, Math.floor(x0 - 1)); i <= Math.min(this.nx - 1, Math.ceil(x1 + 1)); i++) {
        const px = i + 0.5, py = j + 0.5;
        let d;
        if (shape === 'line') d = LiteSDF.seg(px, py, a.x, a.y, b.x, b.y) - radius;
        else if (shape === 'rect') d = LiteSDF.box(px, py, (a.x + b.x) / 2, (a.y + b.y) / 2, Math.abs(b.x - a.x) / 2, Math.abs(b.y - a.y) / 2);
        else if (shape === 'circle') d = Math.hypot(px - a.x, py - a.y) - radius;
        else d = LiteSDF.tri(px, py, a, b, c);
        const t = Math.max(0, Math.min(1, d + 0.5));
        const cover = 1 - t * t * (3 - 2 * t);
        const k = (j * this.nx + i) * 4;
        const old = this.mask[k] / 255;
        const nv = erase ? Math.min(old, 1 - cover) : Math.max(old, cover);
        this.mask[k] = this.mask[k + 1] = this.mask[k + 2] = Math.round(nv * 255);
        this.mask[k + 3] = 255;
      }
    }
  }

  paint(ax, ay, bx, by, radius, erase) {
    this.paintShape('line', { x: ax, y: ay }, { x: bx, y: by }, { x: 0, y: 0 }, radius, erase);
  }

  _cell(x, y) {
    const i = Math.max(0, Math.min(this.nx - 1, Math.floor(x)));
    const j = Math.max(0, Math.min(this.ny - 1, Math.floor(y)));
    return j * this.nx + i;
  }

  _solidAt(x, y) { return this.mask[this._cell(x, y) * 4] > 127; }

  // ------------------------------------------------------------ step

  _updateWave(dt) {
    const s = this.settings, w = this.wave;
    const target = s.waveOn ? s.waveStroke * this.cellsPerMeter : 0;
    w.amp += (target - w.amp) * Math.min(1, dt * 1.5);
    w.phase = (w.phase + (2 * Math.PI / s.wavePeriod) * dt) % (2 * Math.PI);
    const x = w.amp * (0.5 - 0.5 * Math.cos(w.phase));
    w.vel = (x - w.x) / dt;
    w.x = x;
  }

  _spawn(dt) {
    const s = this.settings;
    this.full = false;
    if (!s.faucetsOn) return;
    const speed = s.flowSpeed * this.cellsPerMeter, width = s.flowWidth * this.cellsPerMeter;
    const rate = width * speed * LiteSim.REST_DENSITY;
    for (const f of this.faucets) {
      f.carry = (f.carry || 0) + rate * dt;
      const n = Math.floor(f.carry);
      f.carry -= n;
      const dx = Math.cos(f.angle), dy = Math.sin(f.angle);
      for (let k = 0; k < n; k++) {
        const a = (Math.random() - 0.5) * width, b = Math.random() * speed * dt;
        if (!this._add(f.x - dy * a + dx * b, f.y + dx * a + dy * b, dx * speed, dy * speed)) break;
      }
    }
  }

  step(dt, iters) {
    if (!this.u || dt < 1e-4) return;
    const s = this.settings, nx = this.nx, ny = this.ny, W = nx + 1;
    const { u, v, uOld, vOld, wu, wv, dens, type, px, py, pvx, pvy } = this;
    const rho0 = LiteSim.REST_DENSITY;
    this._updateWave(dt);
    this._spawn(dt);
    const n = this.alive;

    // Particles -> grid (tent weights, same layout as the GPU version).
    u.fill(0); v.fill(0); wu.fill(0); wv.fill(0); dens.fill(0);
    for (let p = 0; p < n; p++) {
      const x = px[p], y = py[p];
      this._splatFace(u, wu, x, y - 0.5, pvx[p]);
      this._splatFace(v, wv, x - 0.5, y, pvy[p]);
      const gx = x - 0.5, gy = y - 0.5, i0 = Math.floor(gx), j0 = Math.floor(gy), tx = gx - i0, ty = gy - j0;
      for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
        const i = i0 + di, j = j0 + dj;
        if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
        dens[j * nx + i] += (di ? tx : 1 - tx) * (dj ? ty : 1 - ty);
      }
    }
    for (let k = 0; k < u.length; k++) {
      u[k] = wu[k] > 1e-3 ? u[k] / wu[k] : 0;
      v[k] = wv[k] > 1e-3 ? v[k] / wv[k] : 0;
    }
    uOld.set(u);
    vOld.set(v);

    // Cell types.
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = j * nx + i;
      type[c] = (i + 0.5 < this.wave.x || this.mask[c * 4] > 127) ? 2 : dens[c] > 0.2 * rho0 ? 1 : 0;
    }
    const t = (i, j) => (i < 0 || j < 0 || i >= nx || j >= ny) ? 2 : type[j * nx + i];
    const solidU = i => (i - 0.5 < this.wave.x ? this.wave.vel : 0);

    // Solid faces take the wall velocity.
    for (let j = 0; j < ny; j++) for (let i = 0; i <= nx; i++) {
      if (t(i - 1, j) === 2 || t(i, j) === 2) u[j * W + i] = t(i - 1, j) === 2 ? solidU(i - 1) : 0;
    }
    for (let j = 0; j <= ny; j++) for (let i = 0; i < nx; i++) {
      if (t(i, j - 1) === 2 || t(i, j) === 2) v[j * W + i] = 0;
    }

    // Pressure: Gauss-Seidel with over-relaxation directly on the face velocities.
    const driftK = 8 / rho0;
    for (let it = 0; it < iters; it++) {
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        if (type[j * nx + i] !== 1) continue;
        const sl = t(i - 1, j) !== 2 ? 1 : 0, sr = t(i + 1, j) !== 2 ? 1 : 0;
        const sb = t(i, j - 1) !== 2 ? 1 : 0, st = t(i, j + 1) !== 2 ? 1 : 0;
        const sum = sl + sr + sb + st;
        if (!sum) continue;
        let div = u[j * W + i + 1] - u[j * W + i] + v[(j + 1) * W + i] - v[j * W + i];
        const ex = dens[j * nx + i] - rho0;
        if (ex > 0) div -= driftK * Math.min(ex, rho0);
        const p = (-div / sum) * 1.7;
        u[j * W + i] -= sl * p;
        u[j * W + i + 1] += sr * p;
        v[j * W + i] -= sb * p;
        v[(j + 1) * W + i] += st * p;
      }
    }

    // Grid -> particles, forces, advection, collisions, drains.
    const g = s.gravity * this.cellsPerMeter, flip = s.flip, m = this.mouse;
    const maxSpeed = 3 / dt;
    const validU = (i, j) => t(i - 1, j) === 1 || t(i, j) === 1;
    const validV = (i, j) => t(i, j - 1) === 1 || t(i, j) === 1;
    let w = 0;
    for (let p = 0; p < n; p++) {
      let x = px[p], y = py[p], vx = pvx[p], vy = pvy[p];
      const su = this._sampleFace(u, uOld, x, y - 0.5, validU);
      const sv = this._sampleFace(v, vOld, x - 0.5, y, validV);
      if (su[0] > 1e-4) vx = (1 - flip) * su[1] / su[0] + flip * (vx + su[2] / su[0]);
      if (sv[0] > 1e-4) vy = (1 - flip) * sv[1] / sv[0] + flip * (vy + sv[2] / sv[0]);
      vy -= g * dt;
      if (m.active) {
        const d = Math.hypot(x - m.x, y - m.y);
        if (d < m.radius) {
          const f = 1 - d / m.radius, a = 1 - Math.exp(-12 * dt * f * f);
          vx += (m.vx - vx) * a;
          vy += (m.vy - vy) * a;
        }
      }
      const sp = Math.hypot(vx, vy);
      if (sp > maxSpeed) { vx *= maxSpeed / sp; vy *= maxSpeed / sp; }
      let nxp = x + vx * dt, nyp = y + vy * dt;
      if (this._solidAt(nxp, nyp)) {
        if (!this._solidAt(x, nyp)) { nxp = x; vx *= -0.2; }
        else if (!this._solidAt(nxp, y)) { nyp = y; vy *= -0.2; }
        else { nxp = x; nyp = y; vx *= 0.5; vy *= 0.5; }
      }
      const r = 0.3, left = Math.max(this.wave.x, 0) + r;
      if (nxp < left) { nxp = left; vx = Math.max(vx, this.wave.vel); }
      if (nxp > nx - r) { nxp = nx - r; vx = Math.min(vx, 0); }
      if (nyp < r) { nyp = r; vy = Math.max(vy, 0); }
      if (nyp > ny - r) { nyp = ny - r; vy = Math.min(vy, 0); }
      let drained = false;
      for (const d of this.drains) if (Math.hypot(nxp - d.x, nyp - d.y) < d.r) { drained = true; break; }
      if (drained) continue;
      px[w] = nxp; py[w] = nyp; pvx[w] = vx; pvy[w] = vy;
      w++;
    }
    this.alive = w;
  }

  _splatFace(arr, warr, gx, gy, val) {
    const W = this.nx + 1, H = this.ny + 1;
    const i0 = Math.floor(gx), j0 = Math.floor(gy), tx = gx - i0, ty = gy - j0;
    for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
      const i = i0 + di, j = j0 + dj;
      if (i < 0 || j < 0 || i >= W || j >= H) continue;
      const wt = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty);
      arr[j * W + i] += wt * val;
      warr[j * W + i] += wt;
    }
  }

  _sampleFace(arr, old, gx, gy, valid) {
    const W = this.nx + 1, H = this.ny + 1;
    const i0 = Math.floor(gx), j0 = Math.floor(gy), tx = gx - i0, ty = gy - j0;
    let ws = 0, pic = 0, dl = 0;
    for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
      const i = Math.max(0, Math.min(W - 1, i0 + di)), j = Math.max(0, Math.min(H - 1, j0 + dj));
      if (!valid(i, j)) continue;
      const wt = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty);
      const k = j * W + i;
      ws += wt; pic += wt * arr[k]; dl += wt * (arr[k] - old[k]);
    }
    return [ws, pic, dl];
  }
}

// Canvas2D renderer: overlapping discs on a small offscreen canvas, scaled up smoothly so they
// merge into one body of water; darker towards the bottom.
class LiteRenderer {
  constructor(sim, canvas) {
    this.sim = sim;
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.lite = true;
    this.splatScale = 1;
    this.view = new View2D(sim, canvas);
    this.water = document.createElement('canvas');
    this.rock = document.createElement('canvas');
  }

  setSplatScale() {}

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    this.canvas.height = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
  }

  render(settings) {
    const sim = this.sim, ctx = this.ctx, W = this.canvas.width, H = this.canvas.height;
    if (!sim.nx) return;
    // Blueprint paper: fine grid every 2 cells, bold every 10.
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, '#0a1c3b');
    bg.addColorStop(1, '#12305c');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);
    const cw = W / sim.nx, ch = H / sim.ny;
    for (const [step, alpha] of [[2, 0.06], [10, 0.16]]) {
      ctx.strokeStyle = `rgba(140, 204, 255, ${alpha})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i <= sim.nx; i += step) { const x = Math.round(i * cw) + 0.5; ctx.moveTo(x, 0); ctx.lineTo(x, H); }
      for (let j = 0; j <= sim.ny; j += step) { const y = Math.round(H - j * ch) + 0.5; ctx.moveTo(0, y); ctx.lineTo(W, y); }
      ctx.stroke();
    }

    // Water at 4 px per cell, then scaled up.
    const k = 4, ww = sim.nx * k, wh = sim.ny * k;
    if (this.water.width !== ww || this.water.height !== wh) { this.water.width = ww; this.water.height = wh; }
    const wc = this.water.getContext('2d');
    wc.globalCompositeOperation = 'source-over';
    wc.clearRect(0, 0, ww, wh);
    const particles = settings.view === 'particles';
    wc.fillStyle = particles ? '#5aa9f0' : '#2b8fd8';
    wc.beginPath();
    const rad = (particles ? 0.35 : 1.25) * k;
    for (let p = 0; p < sim.alive; p++) {
      const x = sim.px[p] * k, y = wh - sim.py[p] * k;
      wc.moveTo(x + rad, y);
      wc.arc(x, y, rad, 0, Math.PI * 2);
    }
    wc.fill();
    if (!particles) {
      wc.globalCompositeOperation = 'source-atop';
      const g = wc.createLinearGradient(0, 0, 0, wh);
      g.addColorStop(0, '#3aa6ea');
      g.addColorStop(1, '#0b3a78');
      wc.fillStyle = g;
      wc.fillRect(0, 0, ww, wh);
    }
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.water, 0, 0, W, H);

    // Obstacles from the mask (1 px per cell, smoothed when scaled): hatched section, bright outline.
    if (this.rock.width !== sim.nx || this.rock.height !== sim.ny) { this.rock.width = sim.nx; this.rock.height = sim.ny; }
    const rc = this.rock.getContext('2d');
    const img = rc.createImageData(sim.nx, sim.ny);
    const solidAt = (a, b) => a < 0 || b < 0 || a >= sim.nx || b >= sim.ny || sim.mask[(b * sim.nx + a) * 4] > 127;
    for (let j = 0; j < sim.ny; j++) for (let i = 0; i < sim.nx; i++) {
      const src = (j * sim.nx + i) * 4, dst = ((sim.ny - 1 - j) * sim.nx + i) * 4;
      const m = sim.mask[src];
      const edge = m > 127 && !(solidAt(i - 1, j) && solidAt(i + 1, j) && solidAt(i, j - 1) && solidAt(i, j + 1));
      const col = edge ? [217, 242, 255] : (((i - j) % 3) + 3) % 3 === 0 ? [80, 141, 204] : [23, 59, 102];
      img.data[dst] = col[0]; img.data[dst + 1] = col[1]; img.data[dst + 2] = col[2];
      img.data[dst + 3] = m;
    }
    rc.putImageData(img, 0, 0);
    ctx.drawImage(this.rock, 0, 0, W, H);

    if (sim.wave.x > 0) {
      const wx = (sim.wave.x / sim.nx) * W;
      ctx.fillStyle = '#14335c';
      ctx.fillRect(0, 0, wx, H);
      ctx.fillStyle = '#e0f5ff';
      ctx.fillRect(wx - 2, 0, 2, H);
    }
  }
}
