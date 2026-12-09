'use strict';

// Small WebGPU helpers (shared with the WebGPU renderer).
const GPUX = {
  S: 0, // filled in on first use (GPUBufferUsage is missing without WebGPU)
  buffer(device, size, usage, label) {
    return device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage, label });
  },
  // Compute pipeline from WGSL; compile errors go to the console with the pass name.
  pipeline(device, code, label) {
    const module = device.createShaderModule({ code, label });
    if (module.getCompilationInfo) {
      module.getCompilationInfo().then(info => {
        for (const m of info.messages) if (m.type === 'error') console.error(`WGSL ${label}:${m.lineNum}:${m.linePos} ${m.message}`);
      });
    }
    return device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' }, label });
  },
  // Bind group with buffers at bindings 0, 1, 2… (null = binding the shader does not use).
  group(device, pipe, list, label) {
    const entries = [];
    list.forEach((b, i) => { if (b) entries.push({ binding: i, resource: { buffer: b } }); });
    return device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries, label });
  },
};

// WebGPU FLIP fluid: the same physics and the same interface as FluidSim (simulation.js), with
// compute shaders (sim-wgsl.js). Differences: particles stay packed (survivors are appended,
// so there are no dead slots and no row bookkeeping), P2G uses fixed-point atomics, particle
// passes are dispatched indirectly from the GPU count, obstacles keep a CPU copy (painting,
// undo snapshots). Row limit on the GPU: the highest particle (atomicMax in emit) sets how many
// rows the grid passes cover next step (indirect dispatch, `rows` pass); see _rowsPass.
class FluidSimGPU {
  static MAX_FAUCETS = 4;
  static MAX_DRAINS = 4;
  static MAX_HEATERS = 4;
  static REST_DENSITY = 4;
  static COUNT_INTERVAL = 120;
  static ZONE_INTERVAL = 200;
  static MG_MIN_ROWS = 12;
  static MAX_PARTICLES = 4 << 20;   // 4M (128 MB per particle buffer)
  static MAT = FluidSim.MAT;
  static VISC_ITERS = 8;
  static PARAM_FLOATS = 212;

  // Limits to ask the device for: as much buffer as the adapter offers.
  static limits(adapter) {
    const L = adapter.limits;
    return { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize };
  }

  constructor(device, settings) {
    this.device = device;
    this.settings = settings;
    const W = SIM_WGSL, P = (code, name) => GPUX.pipeline(device, code, name);
    this.pipe = {
      p2g: P(W.p2g, 'p2g'), gridPrep: P(W.gridPrep, 'gridPrep'), viscosity: P(W.viscosity, 'viscosity'),
      divergence: P(W.divergence, 'divergence'), smooth: P(W.mgSmooth, 'mgSmooth'),
      restrict: P(W.mgRestrict, 'mgRestrict'), prolong: P(W.mgProlong, 'mgProlong'),
      project: P(W.project, 'project'), update: P(W.update, 'update'), spawn: P(W.spawn, 'spawn'),
      finish: P(W.finish, 'finish'), rows: P(W.rows, 'rows'), fill: P(W.fill, 'fill'), solidify: P(W.solidify, 'solidify'),
      rescale: P(W.rescale, 'rescale'), diffuse: P(W.diffuse, 'diffuse'),
    };
    this.supports = { machines: true, spray: true, flow: true, gpu: true, cpu: false };
    this.used = 0;
    this.heaters = [];
    this.faucets = [];
    this.drains = [];
    this.machines = [];
    this.mouse = { active: false, x: 0, y: 0, vx: 0, vy: 0, radius: 4 };
    this.wave = { amp: 0, phase: 0, x: 0, vel: 0 };
    this.seed = 1;
    this.alive = 0;
    this.full = false;
    this.fastCount = 0;
    this.splashCount = 0;
    this.boilCount = 0;
    this.driftRate = 8;
    this.driftCap = 1;
    this.separation = 0.05;
    this.zones = null;
    this.zoneFill = null;
    this.b = null;
    this.stepCount = 0;
    const buf = new ArrayBuffer(FluidSimGPU.PARAM_FLOATS * 4);
    this.pf = new Float32Array(buf);
    this.pi = new Int32Array(buf);
    this.pu = new Uint32Array(buf);
    this.spawnTotal = 0;
    this.spawnCount = 0;
  }

  static material(name, temp) { return FluidSim.material(name, temp); }
  _use(id) { this.used |= 1 << id; }
  get hasTint() { return (this.used & ~1) !== 0; }
  get gridSize() { return this.grid; }
  get cellsPerMeter() { return this.ny / (3 * (this.settings.tankHeight || 1)); }
  get limit() {
    const m = this.settings.maxParticles;
    return m > 0 ? Math.min(this.capacity, Math.floor(m)) : this.capacity;
  }
  get rowLimit() { return this.ny; }   // CPU-side value only for the WebGL renderer (not used by WebGPU)
  get diffuseCount() { return FluidSim.DIFFUSE_SIZE * FluidSim.DIFFUSE_SIZE; }
  get diffuse() { return this.b.diff; }
  get machUniforms() { return Machines.pack(this.machines); }
  // Live particle buffer, state (count at u32 0) and args (draw args (6, count, 0, 0) at byte 16).
  get particles() { return this.b.parts[this.cur]; }
  get state() { return this.b.state; }
  get args() { return this.b.args; }

  _viscIters() { return FluidSim.prototype._viscIters.call(this); }

  // ------------------------------------------------------------ allocation

  init(nx, ny) {
    this.destroy();
    this._allocate(nx, ny);
    this.clearObstacles();
    this.clearWater();
    this.wave = { amp: 0, phase: 0, x: 0, vel: 0 };
  }

  destroy() {
    if (!this.b) return;
    this._destroyBuffers(this.b);
    this.b = null;
  }

  _destroyBuffers(b) {
    for (const k in b) {
      const v = b[k];
      if (Array.isArray(v)) v.forEach(x => x && x.destroy && x.destroy());
      else if (v && v.destroy) v.destroy();
    }
    for (const lev of b.levelsBuf || []) for (const k in lev) lev[k].destroy();
  }

  _allocate(nx, ny) {
    const d = this.device, U = GPUBufferUsage;
    const S = U.STORAGE | U.COPY_DST | U.COPY_SRC;
    const buf = (size, label, usage = S) => GPUX.buffer(d, size, usage, label);
    this.nx = nx; this.ny = ny;
    this.grid = [nx, ny];
    const FW = nx + 1, FH = ny + 1, F = FW * FH, C = nx * ny;
    this.FW = FW; this.FH = FH;
    const maxBind = d.limits.maxStorageBufferBindingSize;
    this.capacity = Math.max(4096, Math.min(FluidSimGPU.MAX_PARTICLES, Math.floor(maxBind / 32), nx * ny * 4));
    const b = this.b = {
      params: buf(FluidSimGPU.PARAM_FLOATS * 4, 'params', U.UNIFORM | U.COPY_DST),
      parts: [buf(this.capacity * 32, 'particles0'), buf(this.capacity * 32, 'particles1')],
      state: buf(128, 'state'),
      args: buf(32, 'args', S | U.INDIRECT),
      acc: buf(F * 9 * 4, 'acc'),
      obstacle: buf(C * 4, 'obstacle'),
      velOld: buf(F * 8, 'velOld'),
      visc: [buf(F * 8, 'visc0'), buf(F * 8, 'visc1')],
      cells: buf(F * 16, 'cells'),
      sums: buf(F * 16, 'sums'),
      types0: buf(C * 4, 'types0'),
      div: buf(C * 4, 'div'),
      p0: buf(C * 4, 'pressure'),
      velNew: buf(F * 16, 'velNew'),
      finishStep: buf(16, 'finishStep', U.UNIFORM | U.COPY_DST),
      finishFill: buf(16, 'finishFill', U.UNIFORM | U.COPY_DST),
      fillU: buf(64, 'fill', U.UNIFORM | U.COPY_DST),
      statStage: buf(64, 'statStage', U.MAP_READ | U.COPY_DST),
      diff: buf(this.diffuseCount * 32, 'diffuse'),
      diffU: buf(32, 'diffuseU', U.UNIFORM | U.COPY_DST),
      rowArgs: buf(48 * 4, 'rowArgs', S | U.INDIRECT),   // per level: dispatch args at l*16, rows at 128 + l*4
      rowsU: buf(112, 'rowsU', U.UNIFORM | U.COPY_DST),
    };
    this.fullSteps = 1;   // no highest-particle measurement yet
    d.queue.writeBuffer(b.finishStep, 0, new Uint32Array([this.capacity, 1, 0, 0]));
    d.queue.writeBuffer(b.finishFill, 0, new Uint32Array([this.capacity, 0, 0, 0]));
    this.cur = 0;
    this.obs = new Float32Array(C);
    this.statPending = false;
    this.zonePending = false;
    this.obsPending = false;
    this.lastCount = 0;
    this.lastZones = 0;
    this.gen = (this.gen || 0) + 1;   // readbacks of an older allocation are ignored

    // Multigrid levels: 0 = the simulation grid, then halve until small.
    const levels = this.levels = [{ w: nx, h: ny, types: b.types0, p: b.p0, rhs: b.div }];
    b.levelsBuf = [];
    let w = nx, h = ny;
    while (h > FluidSimGPU.MG_MIN_ROWS && levels.length < 6) {
      w = Math.ceil(w / 2); h = Math.ceil(h / 2);
      const lev = { types: buf(w * h * 4, 'mgTypes'), p: buf(w * h * 4, 'mgP'), rhs: buf(w * h * 4, 'mgRhs') };
      b.levelsBuf.push(lev);
      levels.push({ w, h, ...lev });
    }
    const P = this.pipe, G = (pipe, list, label) => GPUX.group(d, pipe, list, label);
    levels.forEach((lev, l) => {
      const next = levels[l + 1];
      lev.u = [0, 1].map(parity => {
        const ub = buf(48, 'level', U.UNIFORM | U.COPY_DST);
        b.levelsBuf.push({ ub });
        const a = new ArrayBuffer(48), i = new Int32Array(a), f = new Float32Array(a), u = new Uint32Array(a);
        i[0] = lev.w; i[1] = lev.h; i[2] = next ? next.w : 1; i[3] = next ? next.h : 1;
        f[4] = Math.pow(4, l); f[5] = 1; f[6] = next ? 1.0 : 1.5; u[7] = parity; u[8] = l;
        d.queue.writeBuffer(ub, 0, a);
        return { ub, data: a };
      });
      const ra = b.rowArgs;
      lev.smooth = lev.u.map(x => G(P.smooth, [x.ub, lev.types, lev.p, lev.rhs, null, null, null, ra], 'smooth'));
      if (next) {
        lev.restrict = G(P.restrict, [lev.u[0].ub, lev.types, lev.p, lev.rhs, next.rhs, next.types, next.p, ra], 'restrict');
        lev.prolong = G(P.prolong, [lev.u[0].ub, lev.types, lev.p, next.p, null, null, null, ra], 'prolong');
      }
    });

    // Bind groups (two sets where the particle buffers swap roles).
    const pa = b.params;
    this.g = {
      p2g: [0, 1].map(k => G(P.p2g, [pa, b.parts[k], b.acc, b.state], 'p2g')),
      gridPrep: G(P.gridPrep, [pa, b.acc, b.obstacle, b.velOld, b.cells, b.sums, b.types0, b.rowArgs, b.velNew], 'gridPrep'),
      rows: G(P.rows, [b.rowsU, b.state, b.rowArgs], 'rows'),
      visc: [
        G(P.viscosity, [pa, b.velOld, b.velOld, b.visc[0], b.cells, b.sums], 'visc0'),
        G(P.viscosity, [pa, b.velOld, b.visc[0], b.visc[1], b.cells, b.sums], 'visc1'),
        G(P.viscosity, [pa, b.velOld, b.visc[1], b.visc[0], b.cells, b.sums], 'visc2'),
      ],
      // Index 0: velocity from velOld, 1: from visc[0], 2: from visc[1].
      div: [b.velOld, b.visc[0], b.visc[1]].map(v => G(P.divergence, [pa, v, b.cells, b.sums, b.div], 'div')),
      project: [b.velOld, b.visc[0], b.visc[1]].map(v => G(P.project, [pa, v, b.cells, b.p0, b.velNew], 'project')),
      update: [0, 1].map(k => G(P.update, [pa, b.parts[k], b.parts[1 - k], b.state, b.velNew, b.velOld, b.sums, b.cells, b.obstacle], 'update')),
      spawn: [0, 1].map(k => G(P.spawn, [pa, null, b.parts[1 - k], b.state], 'spawn')),
      finishStep: G(P.finish, [b.state, b.finishStep, b.args], 'finishStep'),
      finishFill: G(P.finish, [b.state, b.finishFill, b.args], 'finishFill'),
      fill: [0, 1].map(k => G(P.fill, [b.fillU, b.parts[k], b.state, b.obstacle, b.sums], 'fill')),
      solidify: G(P.solidify, [pa, b.obstacle, b.sums], 'solidify'),
      diffuse: [0, 1].map(k => G(P.diffuse, [pa, b.diff, b.parts[k], b.state, b.velNew, b.sums, b.obstacle, b.diffU], 'diffuse')),
    };
  }

  // ------------------------------------------------------------ helpers

  _dispatch2(pass, pipe, group, w, h) {
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
  }

  // Grid pass over the rows that can hold water (multigrid level l; w + 1 by rows + 1 threads).
  _dispatchRows(pass, pipe, group, l) {
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(this.b.rowArgs, l * 16);
  }

  // Row limit for this step (see the WGSL rows pass). Full grid while the measurement is missing
  // (new allocation, water added from the CPU side) or the user pushes water with the mouse.
  _rowsPass(pass) {
    const L = this.levels, a = this._rowsData || (this._rowsData = new Uint32Array(28));
    a[0] = L.length; a[1] = Math.max(12, Math.round(0.4 * this.cellsPerMeter));
    a[2] = this.fullSteps > 0 || this.mouse.active ? 1 : 0; a[3] = this.ny;
    L.forEach((lev, l) => { a[4 + l * 4] = lev.w; a[5 + l * 4] = lev.h; });
    if (this.fullSteps > 0) this.fullSteps--;
    this.device.queue.writeBuffer(this.b.rowsU, 0, a);
    pass.setPipeline(this.pipe.rows);
    pass.setBindGroup(0, this.g.rows);
    pass.dispatchWorkgroups(1);
  }

  _particles(pass, pipe, group) {
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(this.b.args, 0);
  }

  _finish(pass, group) {
    pass.setPipeline(this.pipe.finish);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
  }

  _writeParams(dt) {
    const s = this.settings, f = this.pf, i = this.pi, u = this.pu;
    i[0] = this.nx; i[1] = this.ny; u[2] = this.limit; u[3] = this.seed++ >>> 0;
    f[4] = dt; f[5] = s.gravity * this.cellsPerMeter; f[6] = s.flip; f[7] = 3 / Math.max(dt, 1e-4);
    f[8] = this.wave.x; f[9] = this.wave.vel; f[10] = 0.2 * FluidSimGPU.REST_DENSITY; f[11] = FluidSimGPU.REST_DENSITY;
    f[12] = this.driftRate / FluidSimGPU.REST_DENSITY; f[13] = this.driftCap * FluidSimGPU.REST_DENSITY; f[14] = this.separation; f[15] = this.cellsPerMeter;
    f[16] = 4000 * dt * (this.ny / 120) ** 2; f[17] = 12;
    const nd = Math.min(this.drains.length, FluidSimGPU.MAX_DRAINS), nh = Math.min(this.heaters.length, FluidSimGPU.MAX_HEATERS);
    u[18] = nd; u[19] = nh;
    const m = this.mouse;
    f[20] = m.x; f[21] = m.y; f[22] = m.radius; f[23] = m.active ? 1 : 0;
    f[24] = m.vx; f[25] = m.vy;
    const mp = Machines.pack(this.machines);
    u[26] = mp.uMachCount; u[27] = mp.uPumpCount;
    f[28] = s.viscWater; f[29] = s.viscOil; f[30] = s.viscHoney; f[31] = s.viscLava;
    f[32] = 1.2 * this.cellsPerMeter; f[33] = 3 * this.cellsPerMeter; u[34] = this.spawnCount; u[35] = this.spawnTotal;
    for (let k = 0; k < nd; k++) { const d = this.drains[k]; f[36 + k * 4] = d.x; f[37 + k * 4] = d.y; f[38 + k * 4] = d.r; }
    for (let k = 0; k < nh; k++) { const h = this.heaters[k]; f.set([h.x, h.y, h.r, h.temp], 52 + k * 4); }
    f.set(mp.uMachA.subarray(0, 32), 68);
    f.set(mp.uMachB.subarray(0, 32), 100);
    f.set(mp.uPumpA.subarray(0, 16), 132);
    f.set(mp.uPumpB.subarray(0, 16), 148);
    // spawnA/B/C (164, 180, 196) are written by _spawn.
    this.device.queue.writeBuffer(this.b.params, 0, this.pf);
  }

  // ------------------------------------------------------------ step

  _updateWave(dt) { FluidSim.prototype._updateWave.call(this, dt); }

  // This step's faucet particles: spawnA = (first, n, material, 0), B = (x, y, dir), C = (width, layer, speed, T).
  _spawn(dt) {
    const s = this.settings, f32 = this.pf;
    this.spawnCount = 0;
    this.spawnTotal = 0;
    if (!s.faucetsOn || this.faucets.length === 0) return;
    const speed = s.flowSpeed * this.cellsPerMeter;
    const width = s.flowWidth * this.cellsPerMeter;
    const rate = width * speed * FluidSimGPU.REST_DENSITY;
    for (const fc of this.faucets) {
      if (this.spawnCount >= FluidSimGPU.MAX_FAUCETS) break;
      fc.carry = (fc.carry || 0) + rate * dt;
      const n = Math.floor(fc.carry);
      if (n <= 0) continue;
      fc.carry -= n;
      if (this.alive + n > this.limit) { this.full = true; continue; }
      const m = FluidSimGPU.material(fc.mat, fc.temp);
      this._use(m.id);
      const k = this.spawnCount++ * 4;
      f32.set([this.spawnTotal, n, m.id, 0], 164 + k);
      f32.set([fc.x, fc.y, Math.cos(fc.angle), Math.sin(fc.angle)], 180 + k);
      f32.set([width, speed * dt, speed, m.temp], 196 + k);
      this.spawnTotal += n;
      this.alive += n;
    }
  }

  _vcycle(pass, l) {
    const L = this.levels, lev = L[l], P = this.pipe;
    const smooth = iters => {
      for (let i = 0; i < iters; i++) for (let parity = 0; parity < 2; parity++) this._dispatchRows(pass, P.smooth, lev.smooth[parity], l);
    };
    if (l === L.length - 1) { smooth(4); return; }
    smooth(2);
    const next = L[l + 1];
    this._dispatchRows(pass, P.restrict, lev.restrict, l + 1);
    this._vcycle(pass, l + 1);
    this._dispatchRows(pass, P.prolong, lev.prolong, l);
    smooth(2);
  }

  step(dt, cycles) {
    if (!this.b || dt < 1e-4) return;
    const d = this.device, P = this.pipe, g = this.g, cur = this.cur;
    this._updateWave(dt);
    Machines.update(this.machines, dt);
    this._spawn(dt);
    this._writeParams(dt);
    // Level 0 solves for pressure / dt (independent of the step length, so warm starts hold).
    for (const x of this.levels[0].u) {
      new Float32Array(x.data)[5] = 1 / dt;
      d.queue.writeBuffer(x.ub, 0, x.data);
    }

    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    this._rowsPass(pass);
    this._particles(pass, P.p2g, g.p2g[cur]);
    this._dispatch2(pass, P.gridPrep, g.gridPrep, this.FW, this.FH);
    let velIdx = 0;
    const viscIters = this._viscIters();
    for (let i = 0; i < viscIters; i++) {
      const gi = i === 0 ? 0 : (i % 2 === 1 ? 1 : 2);
      this._dispatchRows(pass, P.viscosity, g.visc[gi], 0);
      velIdx = gi === 1 ? 2 : 1;   // visc0 -> visc[0], visc1 -> visc[1], visc2 -> visc[0]
    }
    this._dispatchRows(pass, P.divergence, g.div[velIdx], 0);
    const n = Math.max(1, cycles | 0);
    for (let c = 0; c < n; c++) this._vcycle(pass, 0);
    this._dispatchRows(pass, P.project, g.project[velIdx], 0);
    this._particles(pass, P.update, g.update[cur]);
    if (this.spawnTotal > 0) {
      pass.setPipeline(P.spawn);
      pass.setBindGroup(0, g.spawn[cur]);
      pass.dispatchWorkgroups(Math.ceil(this.spawnTotal / 64));
    }
    this._finish(pass, g.finishStep);
    if ((this.used & (1 << FluidSimGPU.MAT.lava)) && ++this.stepCount % 15 === 0) {
      this._dispatch2(pass, P.solidify, g.solidify, this.nx, this.ny);
      this._solidified = true;
    }
    pass.end();
    d.queue.submit([enc.finish()]);
    this.cur = 1 - cur;
    if (this._solidified) { this._solidified = false; this._readObstacles(); }
  }

  // Spray, foam, bubbles and steam; once per frame after the steps (as FluidSim.updateDiffuse).
  // Uses the params of the last step (grid, gravity, wall, machines) plus its own small uniform.
  updateDiffuse(dt) {
    const s = this.settings;
    if (!this.b || dt <= 0 || !s.spray) return;
    const cpm = this.cellsPerMeter, n = this.diffuseCount;
    const a = this._diffU || (this._diffU = new ArrayBuffer(32));
    const f = new Float32Array(a), u = new Uint32Array(a);
    f[0] = dt; f[1] = s.spray === 2 ? 0.012 : 0.004; f[2] = 1.2 * cpm; f[3] = 3.5 * cpm; f[4] = 0.4 * cpm;
    u[5] = this.seed++ >>> 0; u[6] = n;
    const d = this.device;
    d.queue.writeBuffer(this.b.diffU, 0, a);
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipe.diffuse);
    pass.setBindGroup(0, this.g.diffuse[this.cur]);
    pass.dispatchWorkgroups(Math.ceil(n / 64));
    pass.end();
    d.queue.submit([enc.finish()]);
  }

  clearDiffuse() {
    if (this.b) this.device.queue.writeBuffer(this.b.diff, 0, new Float32Array(this.diffuseCount * 8));
  }

  // ------------------------------------------------------------ readbacks (async)

  pollStats(now) {
    if (!this.b || this.statPending || now - this.lastCount < FluidSimGPU.COUNT_INTERVAL) return;
    this.lastCount = now;
    this.statPending = true;
    const d = this.device, stage = this.b.statStage, gen = this.gen;
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.b.state, 0, stage, 0, 64);
    d.queue.submit([enc.finish()]);
    stage.mapAsync(GPUMapMode.READ).then(() => {
      const s = new Uint32Array(stage.getMappedRange().slice(0));
      stage.unmap();
      this.statPending = false;
      if (gen !== this.gen) return;
      this.alive = s[0];
      this.fastCount = s[6];
      this.splashCount = s[7];
      this.boilCount = s[8];
      this.full = s[9] > 0 || s[0] >= this.limit;
    }, () => { this.statPending = false; });
  }

  setZones(zones) {
    this.zones = zones || null;
    this.zoneFill = null;
    this.zoneGen = (this.zoneGen || 0) + 1;
    this.lastZones = performance.now();   // the first measurement waits one interval (old field)
  }

  // Water fraction per zone: the density of the rows the zones cover is read back.
  pollZones(now) {
    if (!this.zones || !this.b || this.zonePending || now - this.lastZones < FluidSimGPU.ZONE_INTERVAL) return;
    this.lastZones = now;
    const zs = Object.values(this.zones);
    const y0 = Math.max(0, Math.floor(Math.min(...zs.map(z => z[1])) * this.ny));
    const y1 = Math.min(this.ny, Math.ceil(Math.max(...zs.map(z => z[3])) * this.ny));
    if (y1 <= y0) return;
    const d = this.device, FW = this.FW, bytes = (y1 - y0) * FW * 16;
    const stage = GPUX.buffer(d, bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'zoneStage');
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.b.sums, y0 * FW * 16, stage, 0, bytes);
    d.queue.submit([enc.finish()]);
    this.zonePending = true;
    const zg = this.zoneGen, gen = this.gen, zones = this.zones;
    stage.mapAsync(GPUMapMode.READ).then(() => {
      const buf = new Float32Array(stage.getMappedRange().slice(0));
      stage.destroy();
      this.zonePending = false;
      if (zg !== this.zoneGen || gen !== this.gen) return;
      const wet = 0.5 * FluidSimGPU.REST_DENSITY, fill = {};
      for (const [key, z] of Object.entries(zones)) {
        const i0 = Math.max(0, Math.floor(z[0] * this.nx)), i1 = Math.min(this.nx, Math.ceil(z[2] * this.nx));
        const j0 = Math.max(y0, Math.floor(z[1] * this.ny)), j1 = Math.min(y1, Math.ceil(z[3] * this.ny));
        let n = 0, total = 0;
        for (let j = j0; j < j1; j++) for (let i = i0; i < i1; i++, total++) if (buf[((j - y0) * FW + i) * 4] > wet) n++;
        fill[key] = total ? n / total : 0;
      }
      this.zoneFill = fill;
    }, () => { this.zonePending = false; stage.destroy(); });
  }

  // After solidifying: new rock joins the CPU copy of the obstacles (for undo and painting).
  _readObstacles() {
    if (this.obsPending) return;
    const d = this.device, bytes = this.nx * this.ny * 4, gen = this.gen;
    const stage = GPUX.buffer(d, bytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'obsStage');
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.b.obstacle, 0, stage, 0, bytes);
    d.queue.submit([enc.finish()]);
    this.obsPending = true;
    stage.mapAsync(GPUMapMode.READ).then(() => {
      const v = new Float32Array(stage.getMappedRange(0, bytes).slice(0));
      stage.destroy();
      this.obsPending = false;
      if (gen !== this.gen) return;
      for (let i = 0; i < v.length; i++) if (v[i] > this.obs[i]) this.obs[i] = v[i];
    }, () => { this.obsPending = false; stage.destroy(); });
  }

  // ------------------------------------------------------------ water

  clearWater() {
    this.device.queue.writeBuffer(this.b.state, 0, new Uint32Array(32));
    this.device.queue.writeBuffer(this.b.args, 0, new Uint32Array(8));
    this.alive = 0;
    this.used = 0;
    this.full = false;
    this.fullSteps = 1;
    this.clearDiffuse();
  }

  fillRect(x0, y0, x1, y1, opts = {}) {
    const cols = Math.floor((x1 - x0) * 2), rows = Math.floor((y1 - y0) * 2);
    if (cols <= 0 || rows <= 0) return;
    const m = FluidSimGPU.material(opts.mat, opts.temp);
    this._use(m.id);
    this.fullSteps = 1;   // new particles are not in the highest-particle measurement yet
    const a = new ArrayBuffer(64), f = new Float32Array(a), i = new Int32Array(a), u = new Uint32Array(a);
    f[0] = x0; f[1] = y0; f[2] = x1; f[3] = y1;
    i[4] = this.nx; i[5] = this.ny; u[6] = cols; u[7] = rows;
    f[8] = m.id; f[9] = m.temp; u[10] = opts.circle ? 1 : 0; u[11] = this.seed++ >>> 0;
    f[12] = opts.skipWater ? 0.5 * FluidSimGPU.REST_DENSITY : 0; u[13] = this.limit;
    const d = this.device;
    d.queue.writeBuffer(this.b.fillU, 0, a);
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipe.fill);
    pass.setBindGroup(0, this.g.fill[this.cur]);
    pass.dispatchWorkgroups(Math.ceil(cols * rows / 64));
    this._finish(pass, this.g.finishFill);
    pass.end();
    d.queue.submit([enc.finish()]);
    // The circle and occupied spots leave some out; the next count corrects this.
    this.alive = Math.min(this.limit, this.alive + (opts.circle ? Math.round(cols * rows * Math.PI / 4) : cols * rows));
  }

  addBlob(x, y, r, opts = {}) {
    this.fillRect(x - r, y - r, x + r, y + r, { ...opts, circle: true, skipWater: true });
  }

  // ------------------------------------------------------------ obstacles (CPU copy is leading)

  _uploadObstacles(j0 = 0, j1 = this.ny) {
    if (j1 <= j0) return;
    this.device.queue.writeBuffer(this.b.obstacle, j0 * this.nx * 4, this.obs, j0 * this.nx, (j1 - j0) * this.nx);
  }

  setObstacles(data) {
    const n = this.nx * this.ny;
    for (let i = 0; i < n; i++) this.obs[i] = data[i * 4] / 255;
    this._uploadObstacles();
  }

  getObstacles() {
    const n = this.nx * this.ny, data = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) { data[i * 4] = Math.round(this.obs[i] * 255); data[i * 4 + 3] = 255; }
    return data;
  }

  clearObstacles() {
    this.obs.fill(0);
    this._uploadObstacles();
  }

  // Same shapes and anti-aliasing as brushFS, painted on the CPU copy (only the bounding box).
  paintShape(shape, a, b, c, radius, erase) {
    const sdSeg = (px, py, ax, ay, bx, by) => {
      const pax = px - ax, pay = py - ay, bax = bx - ax, bay = by - ay;
      const h = Math.max(0, Math.min(1, (pax * bax + pay * bay) / Math.max(bax * bax + bay * bay, 1e-6)));
      return Math.hypot(pax - bax * h, pay - bay * h);
    };
    const sdBox = (px, py, hx, hy) => {
      const dx = Math.abs(px) - hx, dy = Math.abs(py) - hy;
      return Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0);
    };
    const cross = (ux, uy, vx, vy) => ux * vy - uy * vx;
    const sdTri = (px, py) => {
      const P = [[a.x, a.y], [b.x, b.y], [c.x, c.y]];
      let best = Infinity, sgnMin = Infinity;
      const s = Math.sign(cross(P[1][0] - P[0][0], P[1][1] - P[0][1], P[0][0] - P[2][0], P[0][1] - P[2][1]));
      for (let k = 0; k < 3; k++) {
        const [x0, y0] = P[k], [x1, y1] = P[(k + 1) % 3];
        best = Math.min(best, sdSeg(px, py, x0, y0, x1, y1));
        sgnMin = Math.min(sgnMin, s * cross(px - x0, py - y0, x1 - x0, y1 - y0));
      }
      return sgnMin > 0 ? -best : best;
    };
    let sd, bx0, by0, bx1, by1;
    if (shape === 'rect') {
      sd = (px, py) => sdBox(px - (a.x + b.x) / 2, py - (a.y + b.y) / 2, Math.abs(b.x - a.x) / 2, Math.abs(b.y - a.y) / 2);
      bx0 = Math.min(a.x, b.x); bx1 = Math.max(a.x, b.x); by0 = Math.min(a.y, b.y); by1 = Math.max(a.y, b.y);
    } else if (shape === 'circle') {
      sd = (px, py) => Math.hypot(px - a.x, py - a.y) - radius;
      bx0 = a.x - radius; bx1 = a.x + radius; by0 = a.y - radius; by1 = a.y + radius;
    } else if (shape === 'tri') {
      sd = sdTri;
      bx0 = Math.min(a.x, b.x, c.x); bx1 = Math.max(a.x, b.x, c.x); by0 = Math.min(a.y, b.y, c.y); by1 = Math.max(a.y, b.y, c.y);
    } else {
      sd = (px, py) => sdSeg(px, py, a.x, a.y, b.x, b.y) - radius;
      bx0 = Math.min(a.x, b.x) - radius; bx1 = Math.max(a.x, b.x) + radius;
      by0 = Math.min(a.y, b.y) - radius; by1 = Math.max(a.y, b.y) + radius;
    }
    const i0 = Math.max(0, Math.floor(bx0 - 1)), i1 = Math.min(this.nx, Math.ceil(bx1 + 1));
    const j0 = Math.max(0, Math.floor(by0 - 1)), j1 = Math.min(this.ny, Math.ceil(by1 + 1));
    const o = this.obs, nx = this.nx;
    for (let j = j0; j < j1; j++) {
      for (let i = i0; i < i1; i++) {
        const t = Math.max(0, Math.min(1, sd(i + 0.5, j + 0.5) + 0.5));
        const cov = 1 - t * t * (3 - 2 * t);   // 1 - smoothstep(-0.5, 0.5, d)
        const k = j * nx + i;
        o[k] = erase ? Math.min(o[k], 1 - cov) : Math.max(o[k], cov);
      }
    }
    this._uploadObstacles(j0, j1);
  }

  paint(ax, ay, bx, by, radius, erase) {
    this.paintShape('line', { x: ax, y: ay }, { x: bx, y: by }, { x: 0, y: 0 }, radius, erase);
  }

  // ------------------------------------------------------------ rescale

  rescale(nx, ny) {
    const d = this.device, old = this.b, oldPart = old.parts[this.cur];
    const oldNx = this.nx, oldNy = this.ny, oldObs = this.obs;
    const k = ny / oldNy, keep = k * k;
    this._allocate(nx, ny);
    const ub = GPUX.buffer(d, 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'rescaleU');
    const a = new ArrayBuffer(16);
    new Float32Array(a, 0, 2).set([keep, k]);
    new Uint32Array(a, 8, 1)[0] = this.capacity;
    d.queue.writeBuffer(ub, 0, a);
    d.queue.writeBuffer(this.b.state, 0, new Uint32Array(32));
    const group = GPUX.group(d, this.pipe.rescale, [ub, oldPart, old.state, this.b.parts[0], this.b.state], 'rescale');
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipe.rescale);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(Math.min(this.capacity, Math.ceil(old.parts[0].size / 32 * keep)) / 64));
    this._finish(pass, this.g.finishFill);
    pass.end();
    d.queue.submit([enc.finish()]);
    this._destroyBuffers(old);
    ub.destroy();

    // Obstacles: bilinear resample of the CPU copy.
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const x = Math.max(0, Math.min(oldNx - 1, (i + 0.5) / k - 0.5)), y = Math.max(0, Math.min(oldNy - 1, (j + 0.5) / k - 0.5));
        const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(oldNx - 1, x0 + 1), y1 = Math.min(oldNy - 1, y0 + 1);
        const tx = x - x0, ty = y - y0;
        const v0 = oldObs[y0 * oldNx + x0] * (1 - tx) + oldObs[y0 * oldNx + x1] * tx;
        const v1 = oldObs[y1 * oldNx + x0] * (1 - tx) + oldObs[y1 * oldNx + x1] * tx;
        this.obs[j * nx + i] = v0 * (1 - ty) + v1 * ty;
      }
    }
    this._uploadObstacles();
    this.alive = Math.round(this.alive * keep);
    for (const f of this.faucets) { f.x *= k; f.y *= k; }
    for (const dr of this.drains) { dr.x *= k; dr.y *= k; dr.r *= k; }
    for (const h of this.heaters) { h.x *= k; h.y *= k; h.r *= k; }
    for (const m of this.machines) Machines.scale(m, k);
    this.wave.amp *= k;
    this.wave.x *= k;
  }
}
