'use strict';

// GPU FLIP fluid: particles carry the water, a staggered grid enforces incompressibility
// (pressure projection of the incompressible Navier-Stokes equations), free surface at p = 0.
// The pressure is solved with a multigrid V-cycle (red-black Gauss-Seidel smoothing).
//
// Particle slots live in a texture. Only the first `activeRows` rows are ever alive; all
// particle passes and draws are limited to that region. The GPU counts live particles per
// row and measures the highest particle; both are read back asynchronously (PBO + fence).
// The water height limits all grid passes to the rows that can hold water (`rowLimit`).
//
// Extras: moving machines (SDF uniforms), pumps, spray/foam/bubble secondary particles,
// obstacle shapes, water blobs, a user limit on the number of particles, and rescaling the
// whole scene to another grid resolution.
//
// Materials: every particle also carries a material (water, oil, honey, lava, sand) and a
// temperature. Different densities give buoyancy, viscous fluids get an implicit viscosity
// pass (only while one is present), heaters warm or cool, lava solidifies into rock.
//
// Uniform objects and arrays are created once and reused, so a frame allocates (almost)
// nothing for the garbage collector.
class FluidSim {
  static DIFFUSE_SIZE = 128;   // secondary particle texture is 128 x 128
  static MAX_FAUCETS = 4;
  static MAX_DRAINS = 4;
  static REST_DENSITY = 4;     // particles per cell for a full cell (2x2 lattice)
  static TEX_WIDTH = 512;      // particle texture width
  static MIN_ROWS = 4;
  static ZONE_INTERVAL = 200;  // ms between zone water measurements (challenges)
  static COUNT_INTERVAL = 120; // ms between live-particle counts / height measurements
  static MG_MIN_ROWS = 12;     // stop coarsening below this many rows
  static MAX_HEATERS = 4;
  static BOUNDS_W = 64;        // width of the highest-particle target (see boundsVS)
  static MAT = { water: 0, oil: 1, honey: 2, lava: 3, sand: 4 };
  static LAVA_TEMP = 1150;     // °C
  static VISC_ITERS = 8;       // Jacobi iterations of the viscosity solve (at most)

  constructor(gl, caps, settings) {
    this.gl = gl;
    this.caps = caps;
    this.settings = settings;
    this.fmt = GLU.formats(gl);

    const S = SHADERS;
    const P = (vs, fs, name) => GLU.program(gl, vs, fs, name);
    this.prog = {
      p2g: P(S.p2gVS, S.p2gFS, 'p2g'),
      gridPrep: P(S.fullscreenVS, S.gridPrepFS, 'gridPrep'),
      viscosity: P(S.fullscreenVS, S.viscosityFS, 'viscosity'),
      divergence: P(S.fullscreenVS, S.divergenceFS, 'divergence'),
      mgSmooth: P(S.fullscreenVS, S.mgSmoothFS, 'mgSmooth'),
      mgRestrict: P(S.fullscreenVS, S.mgRestrictFS, 'mgRestrict'),
      mgProlong: P(S.fullscreenVS, S.mgProlongFS, 'mgProlong'),
      project: P(S.fullscreenVS, S.projectFS, 'project'),
      update: P(S.fullscreenVS, S.particleUpdateFS, 'particleUpdate'),
      fill: P(S.fullscreenVS, S.fillFS, 'fill'),
      brush: P(S.fullscreenVS, S.brushFS, 'brush'),
      solidify: P(S.fullscreenVS, S.solidifyFS, 'solidify'),
      count: P(S.countVS, S.countFS, 'count'),
      bounds: P(S.boundsVS, S.boundsFS, 'bounds'),
      diffuse: P(S.fullscreenVS, S.diffuseUpdateFS, 'diffuseUpdate'),
      rescale: P(S.fullscreenVS, S.rescaleParticlesFS, 'rescale'),
      blit: P(S.fullscreenVS, S.blitFS, 'blit'),
    };
    this.supports = { machines: true, spray: true, flow: true, gpu: true, cpu: false };
    this.used = 0;       // bit per material present since the last clear
    this.heaters = [];   // { x, y, r, temp }
    this.fastCount = 0;  // from the particle count: fast, very fast, boiling (for the sound)
    this.splashCount = 0;
    this.boilCount = 0;

    this.faucets = [];   // { x, y, angle, carry }
    this.drains = [];    // { x, y, r }
    this.machines = [];  // see Machines
    this.mouse = { active: false, x: 0, y: 0, vx: 0, vy: 0, radius: 4 };
    this.wave = { amp: 0, phase: 0, x: 0, vel: 0 };
    this.seed = 1;
    this.alive = 0;
    this.t = null;
    this.levels = [];
    // Volume correction: excess density relaxes at driftRate per second, capped at driftCap x rest density.
    this.driftRate = 8;
    this.driftCap = 1;
    this.separation = 0.05;

    // Reused uniform objects and small arrays (no per-frame allocations).
    this.U = {};
    this.vMouse = new Float32Array(4);
    this.vMouseVel = new Float32Array(2);
    this.vDrains = new Float32Array(FluidSim.MAX_DRAINS * 3);
    this.vRect = new Float32Array(4);
    this.vA = new Float32Array(2);
    this.vB = new Float32Array(2);
    this.vC = new Float32Array(2);
    this.vSize = new Float32Array(2);
    this.vOffset = new Float32Array([0.5, 0.5]);
    this.vTarget = new Float32Array(2);
    this.vVisc = new Float32Array(4);
    this.vHeaters = new Float32Array(FluidSim.MAX_HEATERS * 4);
    // Faucet spawns of this step, done inside the particle update (no pass of their own):
    // A = (head, slots, ring size, material), B = (x, y, dirX, dirY), C = (width, layer, speed, T).
    this.vSpawnA = new Float32Array(FluidSim.MAX_FAUCETS * 4);
    this.vSpawnB = new Float32Array(FluidSim.MAX_FAUCETS * 4);
    this.vSpawnC = new Float32Array(FluidSim.MAX_FAUCETS * 4);
    this.spawnCount = 0;
  }

  // Material id and start temperature for a material name (lava always comes out hot).
  static material(name, temp) {
    const id = FluidSim.MAT[name] || 0;
    return { id, temp: id === FluidSim.MAT.lava ? FluidSim.LAVA_TEMP : (temp ?? 20) };
  }

  _use(id) { this.used |= 1 << id; }
  // Anything besides water present: the renderer then splats material colours.
  get hasTint() { return (this.used & ~1) !== 0; }
  // Jacobi iterations needed this step: 0 without viscous fluid, few for thin ones (oil),
  // the full count for thick ones and for lava (which thickens as it cools).
  _viscIters() {
    const s = this.settings, u = this.used;
    if (u & (1 << FluidSim.MAT.lava)) return FluidSim.VISC_ITERS;
    const v = [s.viscWater, s.viscOil, s.viscHoney];
    let max = 0;
    for (let i = 0; i < 3; i++) if (u & (1 << i)) max = Math.max(max, v[i] * v[i]);   // as in viscEff
    if (max < 1e-4) return 0;
    return Math.min(FluidSim.VISC_ITERS, Math.ceil(2 + 10 * max));
  }
  _materialUniforms(U) {
    const s = this.settings, v = this.vVisc;
    v[0] = s.viscWater; v[1] = s.viscOil; v[2] = s.viscHoney; v[3] = s.viscLava;
    U.uVisc = v;
    return U;
  }

  _u(name) { return this.U[name] || (this.U[name] = {}); }

  // ------------------------------------------------------------ allocation

  init(nx, ny) {
    this.destroy();
    this._allocate(nx, ny);
    const gl = this.gl;
    GLU.clear(gl, this.t.pressure.read);
    GLU.clear(gl, this.t.pressure.write);
    this.clearObstacles();
    this.clearWater();
    this.wave = { amp: 0, phase: 0, x: 0, vel: 0 };
  }

  _allocate(nx, ny) {
    const gl = this.gl;
    this.nx = nx;
    this.ny = ny;
    this.grid = [nx, ny];
    this.rowLimit = ny;
    this.lastRows = ny;

    this.texW = FluidSim.TEX_WIDTH;
    this.texH = Math.min(1024, Math.max(64, Math.ceil((nx * ny * 3) / this.texW)));   // high/wide tanks: up to 512k
    this.capacity = this.texW * this.texH;

    const f = this.fmt;
    const ACC = this.caps.floatBlend ? f.F32 : f.F16;
    const ACC_R = this.caps.floatBlend ? f.R32F : f.R16F;
    const N = gl.NEAREST, L = gl.LINEAR;
    const FW = nx + 1, FH = ny + 1;
    this.t = {
      particles: GLU.doubleMrtTarget(gl, this.texW, this.texH, [f.F32, f.F32], N, 2),   // pos/vel, material/T
      p2g: GLU.mrtTarget(gl, FW, FH, [ACC, ACC, ACC_R], N),   // face accum, cell sums, resting density
      prep: GLU.mrtTarget(gl, FW, FH, [f.RG32F, f.F16], N),   // velOld, cells
      velNew: GLU.target(gl, FW, FH, f.F32, N),
      visc: GLU.doubleTarget(gl, FW, FH, f.RG32F, N),
      div: GLU.target(gl, nx, ny, f.R32F, N),
      pressure: GLU.doubleTarget(gl, nx, ny, f.R32F, N),
      obstacle: GLU.doubleTarget(gl, nx, ny, f.R8, L),
      count: GLU.target(gl, 4, this.texH, f.U8, N),
      bounds: GLU.target(gl, FluidSim.BOUNDS_W, 1, f.U8, N),
      diffuse: GLU.doubleMrtTarget(gl, FluidSim.DIFFUSE_SIZE, FluidSim.DIFFUSE_SIZE, f.F32, N, 2),
    };

    // P2G without the resting-density attachment (used while there is no sand or lava): the
    // same textures, but the shader's third output goes nowhere.
    if (this.p2gLite) gl.deleteFramebuffer(this.p2gLite.fbo);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.t.p2g.texs[0], 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.t.p2g.texs[1], 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.p2gLite = { fbo, w: FW, h: FH };

    // Multigrid levels: level 0 is the simulation grid, then halve until small.
    this.levels = [{ w: nx, h: ny, size: [nx, ny] }];
    let w = nx, h = ny;
    while (h > FluidSim.MG_MIN_ROWS && this.levels.length < 6) {
      w = Math.ceil(w / 2);
      h = Math.ceil(h / 2);
      this.levels.push({
        w, h, size: [w, h],
        restrict: GLU.mrtTarget(gl, w, h, [f.R32F, f.R16F], N),   // rhs, types
        p: GLU.doubleTarget(gl, w, h, f.R32F, N),
      });
    }

    // One pack buffer for the per-row counts and the highest particle (after the counts).
    // Chrome only reads a pack buffer back without stalling if it is the only one behind its
    // fence and is re-specified (bufferData) before every write; otherwise getBufferSubData
    // waits for the GPU (~10 ms hitches, measured).
    this.pbo = gl.createBuffer();
    this.packBuf = new Uint8Array(this.texH * 16 + FluidSim.BOUNDS_W * 4);
    this.countBuf = this.packBuf.subarray(0, this.texH * 16);
    this.boundsBuf = this.packBuf.subarray(this.texH * 16);
    this.fenceDone = false;
    this.rowAlive = new Float32Array(this.texH);   // live particles per row (estimate)
    this.full = false;
    this.fence = null;
    this.lastCount = 0;
    // The region only shrinks once a readback has produced a real count; until then (or if
    // counting fails) it only grows, so a broken count can never throw water away.
    this.countVerified = false;
    this.countBroken = false;
    // Water height bookkeeping: valid only if no water was added after the measurement.
    this.waterTop = ny;
    this.dirtyGen = 1;
    this.issueGen = 0;
    this.topGen = 0;
    this.U = {};
  }

  _destroyTargets(t, levels) {
    const gl = this.gl;
    for (const k in t) {
      const x = t[k];
      if (x.destroy) x.destroy(); else GLU.destroyTarget(gl, x);
    }
    for (const lev of levels) {
      if (lev.restrict) GLU.destroyTarget(gl, lev.restrict);
      if (lev.p) lev.p.destroy();
    }
  }

  destroy() {
    if (!this.t) return;
    const gl = this.gl;
    this._destroyTargets(this.t, this.levels);
    if (this.fence) gl.deleteSync(this.fence);
    gl.deleteBuffer(this.pbo);
    this.fence = null;
    this.t = null;
    this.levels = [];
  }

  // ------------------------------------------------------------ helpers

  get gridSize() { return this.grid; }
  // The tank is 3 m high per height step (tankHeight 1/2/3 = 3/6/9 m, same cells per metre).
  get cellsPerMeter() { return this.ny / (3 * (this.settings.tankHeight || 1)); }
  get activeSlots() { return this.activeRows * this.texW; }
  // Number of particle slots to process/draw.
  get drawCount() { return this.activeSlots; }
  // Particle limit: the texture capacity, or lower if the user set a maximum.
  get limit() {
    const m = this.settings.maxParticles;
    return m > 0 ? Math.min(this.capacity, Math.floor(m)) : this.capacity;
  }
  get diffuseCount() { return FluidSim.DIFFUSE_SIZE * FluidSim.DIFFUSE_SIZE; }
  get machUniforms() { return Machines.pack(this.machines); }
  get densityTex() { return this.t.p2g.texs[1]; }   // cell sums, density in .r
  get restTex() { return this.t.p2g.texs[2]; }
  get posTex() { return this.t.particles.read.texs[0]; }
  get attrTex() { return this.t.particles.read.texs[1]; }
  get velOldTex() { return this.t.prep.texs[0]; }
  get cellsTex() { return this.t.prep.texs[1]; }

  // Copies the packed machine uniforms into a uniform object (no allocation).
  _mach(U) {
    const m = Machines.pack(this.machines);
    U.uMachA = m.uMachA; U.uMachB = m.uMachB; U.uMachCount = m.uMachCount;
    U.uPumpA = m.uPumpA; U.uPumpB = m.uPumpB; U.uPumpCount = m.uPumpCount;
    return U;
  }

  // Full-screen pass. `rows` limits the pass to the bottom rows of the target.
  _run(prog, target, uniforms, rows = target.h) {
    const gl = this.gl;
    gl.useProgram(prog.program);
    GLU.setUniforms(gl, prog, uniforms);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
    gl.viewport(0, 0, target.w, Math.min(rows, target.h));
    GLU.draw(gl, gl.TRIANGLES, 3);
  }

  // Points for every particle slot in the active region, additively blended.
  _points(prog, target, U, count, clear = true) {
    const gl = this.gl;
    if (clear) GLU.clear(gl, target);
    else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
      gl.viewport(0, 0, target.w, target.h);
    }
    gl.enable(gl.BLEND);
    gl.useProgram(prog.program);
    GLU.setUniforms(gl, prog, U);
    GLU.draw(gl, gl.POINTS, count);
    gl.disable(gl.BLEND);
  }

  // Marks rows [from, to) dead in both particle buffers.
  _killRows(from, to) {
    if (to <= from) return;
    const gl = this.gl, p = this.t.particles, U = this._u('kill');
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, from, this.texW, to - from);
    this.vRect.fill(0);
    for (let k = 0; k < 2; k++) {
      U.uParticles = p.read.texs[0]; U.uAttr = p.read.texs[1]; U.uObstacle = this.t.obstacle.read.tex; U.uGrid = this.grid;
      U.uTexWidth = this.texW; U.uTotal = this.capacity; U.uHead = 0; U.uClear = 1; U.uSeed = 0; U.uMat = 0; U.uTemp = 0;
      U.uRect = this.vRect; U.uCircle = 0; U.uDensity = this.densityTex; U.uDensityLimit = 0;
      this._run(this.prog.fill, p.write, U);
      p.swap();
    }
    gl.disable(gl.SCISSOR_TEST);
  }

  // Records the highest slot index (exclusive) written since the last count snapshot.
  _written(end) {
    this.writtenSince = Math.max(this.writtenSince, end);
  }

  // ------------------------------------------------------------ live-particle bookkeeping

  // Call once per frame. Issues a GPU count and picks up finished ones without stalling.
  pollStats(now) {
    const gl = this.gl;
    if (!this.t) return;
    if (this.fence) {
      // Signalled: read on the next frame (a later task), which is cheaper in Chrome.
      if (!this.fenceDone) {
        const status = gl.clientWaitSync(this.fence, 0, 0);
        if (status === gl.TIMEOUT_EXPIRED) return;
        this.fenceDone = status === gl.WAIT_FAILED ? 'failed' : true;
        return;
      }
      gl.deleteSync(this.fence);
      this.fence = null;
      if (this.fenceDone === true) {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
        gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.packBuf);
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
        this._applyCount();
      }
      this.fenceDone = false;
      // The next readback starts an interval after this one finished.
      this.lastCount = now;
      return;
    }
    if (!this.fence && !this.countBroken && now - this.lastCount > FluidSim.COUNT_INTERVAL) {
      this.lastCount = now;
      this._issueCount();
    }
  }

  // ------------------------------------------------------------ zone measurements

  // Water fraction per zone (challenges). Zones are tank fractions [x0, y0, x1, y1], so they
  // survive a resolution change. The cell sums inside their bounding box are read back
  // asynchronously a few times per second; zoneFill holds the latest result (null until then).
  setZones(zones) {
    this.zones = zones || null;
    this.zoneFill = null;
    this.zoneStale = !!this.zoneFence;   // a readback in flight belongs to the old zones
    this.lastZones = performance.now();   // first reading after some steps (the field still holds the old scene)
  }

  pollZones(now) {
    const gl = this.gl;
    if (!this.t) return;
    if (this.zoneFence) {
      if (!this.zoneDone) {   // as in pollStats: read on the frame after the signal
        const status = gl.clientWaitSync(this.zoneFence, 0, 0);
        if (status === gl.TIMEOUT_EXPIRED) return;
        this.zoneDone = status;
        return;
      }
      const status = this.zoneDone;
      this.zoneDone = 0;
      gl.deleteSync(this.zoneFence);
      this.zoneFence = null;
      this.lastZones = now;
      const stale = this.zoneStale;
      this.zoneStale = false;
      if (status === gl.WAIT_FAILED || stale || !this.zones || this.zoneBox.nx !== this.nx) return;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.zonePbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.zoneBuf);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      this._applyZones();
      return;
    }
    if (!this.zones || now - this.lastZones < FluidSim.ZONE_INTERVAL) return;
    // Bounding box of all zones in cells.
    const cells = Object.values(this.zones).map(z => [
      Math.floor(z[0] * this.nx), Math.floor(z[1] * this.ny), Math.ceil(z[2] * this.nx), Math.ceil(z[3] * this.ny)]);
    const x0 = Math.max(0, Math.min(...cells.map(c => c[0]))), y0 = Math.max(0, Math.min(...cells.map(c => c[1])));
    const x1 = Math.min(this.nx, Math.max(...cells.map(c => c[2]))), y1 = Math.min(this.ny, Math.max(...cells.map(c => c[3])));
    const w = x1 - x0, h = y1 - y0;
    if (w <= 0 || h <= 0) return;
    if (!this.zoneBuf || this.zoneBuf.length !== w * h * 4) this.zoneBuf = new Float32Array(w * h * 4);
    if (!this.zonePbo) this.zonePbo = gl.createBuffer();
    // The cell sums sit on the second MRT attachment: read them through an fbo of their own.
    const tex = this.densityTex;
    if (this.zoneTex !== tex) {
      if (this.zoneFbo) gl.deleteFramebuffer(this.zoneFbo);
      this.zoneFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.zoneFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      this.zoneTex = tex;
    }
    this.zoneBox = { x0, y0, w, h, nx: this.nx };
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.zoneFbo);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.zonePbo);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, this.zoneBuf.byteLength, gl.STREAM_READ);   // see pbo
    gl.readPixels(x0, y0, w, h, gl.RGBA, gl.FLOAT, 0);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.zoneFence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
  }

  _applyZones() {
    const b = this.zoneBox, buf = this.zoneBuf, wet = 0.5 * FluidSim.REST_DENSITY, fill = {};
    for (const [key, z] of Object.entries(this.zones)) {
      const i0 = Math.max(b.x0, Math.floor(z[0] * this.nx)), i1 = Math.min(b.x0 + b.w, Math.ceil(z[2] * this.nx));
      const j0 = Math.max(b.y0, Math.floor(z[1] * this.ny)), j1 = Math.min(b.y0 + b.h, Math.ceil(z[3] * this.ny));
      let n = 0, total = 0;
      for (let j = j0; j < j1; j++) {
        for (let i = i0; i < i1; i++, total++) if (buf[((j - b.y0) * b.w + (i - b.x0)) * 4] > wet) n++;
      }
      fill[key] = total ? n / total : 0;
    }
    this.zoneFill = fill;
  }

  _issueCount() {
    const gl = this.gl;
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);
    const U = this._u('count');
    U.uParticles = this.posTex; U.uAttr = this.attrTex; U.uTexWidth = this.texW; U.uRows = this.texH;
    U.uFast = 1.2 * this.cellsPerMeter; U.uSplash = 3 * this.cellsPerMeter;
    this._points(this.prog.count, this.t.count, U, this.drawCount);

    // Highest particle: MAX blending.
    gl.blendEquation(gl.MAX);
    const B = this._u('bounds');
    B.uParticles = this.posTex; B.uTexWidth = this.texW; B.uGridSize = this.grid;
    this._points(this.prog.bounds, this.t.bounds, B, this.drawCount);
    gl.blendEquation(gl.FUNC_ADD);

    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
    gl.bufferData(gl.PIXEL_PACK_BUFFER, this.packBuf.byteLength, gl.STREAM_READ);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.t.count.fbo);
    gl.readPixels(0, 0, 4, this.texH, gl.RGBA, gl.UNSIGNED_BYTE, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.t.bounds.fbo);
    gl.readPixels(0, 0, FluidSim.BOUNDS_W, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.texH * 16);
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    if (!this.countVerified) {
      // One-off sync check until the first good count.
      const err = gl.getError();
      if (err !== gl.NO_ERROR) {
        console.warn(`Deeltjestelling werkt niet (GL-fout 0x${err.toString(16)}); actief gebied krimpt niet meer.`);
        this.countBroken = true;
        return;
      }
    }
    this.fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    this.writtenSince = 0;   // slots written by spawns/fills after this snapshot
    this.issueGen = this.dirtyGen;
  }

  _applyCount() {
    const b = this.countBuf;
    let alive = 0, maxRow = -1, fast = 0, splash = 0, boil = 0;
    for (let r = 0; r < this.texH; r++) {
      const k = r * 16;
      const c = b[k] + b[k + 4] + b[k + 8] + b[k + 12];
      alive += c;
      fast += b[k + 1] + b[k + 5] + b[k + 9] + b[k + 13];
      splash += b[k + 2] + b[k + 6] + b[k + 10] + b[k + 14];
      boil += b[k + 3] + b[k + 7] + b[k + 11] + b[k + 15];
      if (c > 0) maxRow = r;
    }
    if (!this.countVerified) {
      if (alive === 0) return;   // not trusted yet: change nothing
      this.countVerified = true;
    }
    this.alive = alive;
    this.fastCount = fast;
    this.splashCount = splash;
    this.boilCount = boil;
    // Highest particle (1/255 of the tank height precision, plus one cell for rounding).
    let top = 0;
    for (let i = 1; i < this.boundsBuf.length; i += 4) top = Math.max(top, this.boundsBuf[i]);
    this.waterTop = alive > 0 ? (top / 255) * this.ny + (this.ny / 255) + 1 : 0;
    this.topGen = this.issueGen;
    // Rows written after the snapshot keep their (higher) estimate.
    const writtenRow = Math.ceil(this.writtenSince / this.texW) - 1;
    for (let r = 0; r < this.texH; r++) {
      const k = r * 16;
      const c = b[k] + b[k + 4] + b[k + 8] + b[k + 12];
      this.rowAlive[r] = r <= writtenRow ? Math.max(c, this.rowAlive[r]) : c;
    }
    // Everything above the last live row (and above what was written since) is dead:
    // lower the spawn frontier to there and shrink the region.
    this.frontier = Math.min(this.frontier, Math.max((maxRow + 1) * this.texW, this.writtenSince));
    const rows = Math.min(this.texH, Math.max(FluidSim.MIN_ROWS, Math.ceil(this.frontier / this.texW) + 2));
    if (rows < this.activeRows) this._killRows(rows, this.activeRows);
    this.activeRows = rows;
  }

  // Highest grid row that can hold water this step (exclusive). Falls back to the full grid
  // whenever the measurement is missing or outdated (water added since, user pushing water).
  _computeRowLimit() {
    const ny = this.ny;
    if (!this.countVerified || this.countBroken || this.mouse.active || this.topGen !== this.dirtyGen) return ny;
    const margin = Math.max(12, Math.round(0.4 * this.cellsPerMeter));
    let lim = this.waterTop + margin;
    if (this.settings.faucetsOn) for (const f of this.faucets) lim = Math.max(lim, f.y + 4);
    for (const m of this.machines) {
      if (m.type === 'pump') lim = Math.max(lim, m.y + m.len + margin);
      else if (m.type === 'wheel') lim = Math.max(lim, m.y + m.r + margin);
    }
    return Math.max(8, Math.min(ny, Math.ceil(lim)));
  }

  // ------------------------------------------------------------ water

  clearWater() {
    this._killRows(0, this.texH);
    this.rowAlive.fill(0);
    this.frontier = 0;    // all slots from here up are dead
    this.wrapHead = 0;    // ring position once the frontier hits the top of the texture
    this.alive = 0;
    this.activeRows = FluidSim.MIN_ROWS;
    this.writtenSince = 0;
    this.dirtyGen++;
    this.used = 0;
    this.clearDiffuse();
  }

  clearDiffuse() {
    if (!this.t) return;   // Zuinig at startup runs before the grid exists
    GLU.clear(this.gl, this.t.diffuse.read);
    GLU.clear(this.gl, this.t.diffuse.write);
  }

  // Fills a block on a half-cell lattice, written at the spawn frontier (always dead slots).
  // opts.circle: only the inscribed circle; opts.skipWater: leave spots that hold water alone;
  // opts.mat / opts.temp: material name and temperature (°C), default water at 20 °C.
  fillRect(x0, y0, x1, y1, opts = {}) {
    const cols = Math.floor((x1 - x0) * 2), rows = Math.floor((y1 - y0) * 2);
    const start = this.frontier;
    const count = Math.min(cols * rows, this.limit - start);
    if (count <= 0) return;
    const end = start + count;
    this.activeRows = Math.min(this.texH, Math.max(this.activeRows, Math.ceil(end / this.texW) + 2));
    const p = this.t.particles, U = this._u('fill');
    const m = FluidSim.material(opts.mat, opts.temp);
    this._use(m.id);
    this.vRect[0] = x0; this.vRect[1] = y0; this.vRect[2] = x1; this.vRect[3] = y1;
    U.uParticles = p.read.texs[0]; U.uAttr = p.read.texs[1]; U.uMat = m.id; U.uTemp = m.temp;
    U.uObstacle = this.t.obstacle.read.tex; U.uGrid = this.grid;
    U.uTexWidth = this.texW; U.uTotal = this.capacity; U.uHead = start; U.uClear = 0; U.uSeed = this.seed++;
    U.uRect = this.vRect; U.uCircle = opts.circle ? 1 : 0;
    U.uDensity = this.densityTex; U.uDensityLimit = opts.skipWater ? 0.5 * FluidSim.REST_DENSITY : 0;
    this._run(this.prog.fill, p.write, U, this.activeRows);
    p.swap();
    for (let i = start; i < end; ) {
      const row = Math.floor(i / this.texW);
      const next = Math.min(end, (row + 1) * this.texW);
      this.rowAlive[row] += next - i;
      i = next;
    }
    this.frontier = end;
    this._written(end);
    this.dirtyGen++;
    // The circle and occupied spots leave some slots dead; the next count corrects this.
    this.alive += opts.circle ? Math.round(count * Math.PI / 4) : count;
  }

  // A round blob of water (skips spots that already hold water).
  addBlob(x, y, r, opts = {}) {
    this.fillRect(x - r, y - r, x + r, y + r, { ...opts, circle: true, skipWater: true });
  }

  // ------------------------------------------------------------ obstacles

  // The obstacle texture is single-channel (R8); masks are exchanged as RGBA bytes.
  setObstacles(data) {
    const gl = this.gl, n = this.nx * this.ny;
    if (!this.maskR || this.maskR.length !== n) this.maskR = new Uint8Array(n);
    for (let i = 0; i < n; i++) this.maskR[i] = data[i * 4];
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    GLU.invalidate();
    for (const t of [this.t.obstacle.read, this.t.obstacle.write]) {
      gl.bindTexture(gl.TEXTURE_2D, t.tex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.nx, this.ny, gl.RED, gl.UNSIGNED_BYTE, this.maskR);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  }

  // Obstacle mask as RGBA bytes (for undo); same layout as setObstacles expects.
  getObstacles() {
    const gl = this.gl;
    const data = new Uint8Array(this.nx * this.ny * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.t.obstacle.read.fbo);
    gl.readPixels(0, 0, this.nx, this.ny, gl.RGBA, gl.UNSIGNED_BYTE, data);
    return data;
  }

  clearObstacles() {
    GLU.clear(this.gl, this.t.obstacle.read);
    GLU.clear(this.gl, this.t.obstacle.write);
  }

  // shape: 'line' (capsule a-b, radius), 'rect' (corners a/b), 'circle' (centre a, radius),
  // 'tri' (triangle a/b/c).
  paintShape(shape, a, b, c, radius, erase) {
    const ids = { line: 0, rect: 1, circle: 2, tri: 3 };
    const o = this.t.obstacle, U = this._u('brush');
    this.vA[0] = a.x; this.vA[1] = a.y; this.vB[0] = b.x; this.vB[1] = b.y; this.vC[0] = c.x; this.vC[1] = c.y;
    U.uObstacle = o.read.tex; U.uShape = ids[shape]; U.uA = this.vA; U.uB = this.vB; U.uC = this.vC;
    U.uRadius = radius; U.uMode = erase ? 0 : 1;
    this._run(this.prog.brush, o.write, U);
    o.swap();
  }

  paint(ax, ay, bx, by, radius, erase) {
    this.paintShape('line', { x: ax, y: ay }, { x: bx, y: by }, { x: 0, y: 0 }, radius, erase);
  }

  // ------------------------------------------------------------ rescale

  // Moves the whole scene to a new grid size, keeping the water: particles are subsampled
  // to the new particle density and scaled, obstacles resampled, objects scaled.
  rescale(nx, ny) {
    const gl = this.gl;
    const oldT = this.t, oldLevels = this.levels, oldTexW = this.texW;
    const oldFrontier = this.frontier, oldAlive = this.alive, oldNy = this.ny;
    if (this.fence) { gl.deleteSync(this.fence); this.fence = null; }
    gl.deleteBuffer(this.pbo);
    gl.deleteBuffer(this.pboBounds);
    const k = ny / oldNy, keep = k * k;

    this._allocate(nx, ny);
    GLU.clear(gl, this.t.pressure.read);
    GLU.clear(gl, this.t.pressure.write);
    this.clearDiffuse();

    const R = this._u('rescale');
    R.uOld = oldT.particles.read.texs[0]; R.uOldAttr = oldT.particles.read.texs[1];
    R.uOldTexWidth = oldTexW; R.uOldCount = oldFrontier;
    R.uTexWidth = this.texW; R.uKeep = keep; R.uScale = k;
    for (let i = 0; i < 2; i++) {   // both buffers, so rows outside the active region are dead too
      this._run(this.prog.rescale, this.t.particles.write, R);
      this.t.particles.swap();
    }
    const B = this._u('blit');
    this.vSize[0] = nx; this.vSize[1] = ny;
    B.uSrc = oldT.obstacle.read.tex; B.uSize = this.vSize;
    this._run(this.prog.blit, this.t.obstacle.read, B);
    this._run(this.prog.blit, this.t.obstacle.write, B);
    this._destroyTargets(oldT, oldLevels);

    this.frontier = Math.min(this.capacity, Math.ceil(oldFrontier * keep));
    this.wrapHead = 0;
    this.activeRows = Math.min(this.texH, Math.max(FluidSim.MIN_ROWS, Math.ceil(this.frontier / this.texW) + 2));
    for (let r = 0; r < this.texH; r++) {
      this.rowAlive[r] = Math.max(0, Math.min(this.texW, this.frontier - r * this.texW));
    }
    this.alive = Math.round(oldAlive * keep);
    this.writtenSince = this.frontier;
    this.countVerified = true;   // counting worked before; the next count corrects the estimates
    this.dirtyGen++;

    for (const f of this.faucets) { f.x *= k; f.y *= k; }
    for (const d of this.drains) { d.x *= k; d.y *= k; d.r *= k; }
    for (const h of this.heaters) { h.x *= k; h.y *= k; h.r *= k; }
    for (const m of this.machines) Machines.scale(m, k);
    this.wave.amp *= k;
    this.wave.x *= k;
  }

  // ------------------------------------------------------------ step

  // Wave paddle (left wall), shared by all backends. Regular: one sine. Groups: three nearby
  // frequencies beat into sets, with calm spells and now and then a high wave (peaks 1.5x the
  // stroke). Big wave (wave.big = 0 starts it): one fast push forward and a slow return, a single
  // steep, solitary-like wave that runs up the slope and breaks on the quay.
  _updateWave(dt) {
    const s = this.settings, w = this.wave, cpm = this.cellsPerMeter;
    const target = s.waveOn ? s.waveStroke * cpm : 0;
    w.amp += (target - w.amp) * Math.min(1, dt * 1.5);
    const om = 2 * Math.PI / s.wavePeriod, TAU = 2 * Math.PI;
    w.phase = (w.phase + om * dt) % TAU;
    w.p2 = ((w.p2 || 0) + om * 1.13 * dt) % TAU;
    w.p3 = ((w.p3 || 0) + om * 0.88 * dt) % TAU;
    w.mix = (w.mix || 0) + ((s.waveMode === 'groups' ? 1 : 0) - (w.mix || 0)) * Math.min(1, dt * 0.5);
    const reg = 0.5 - 0.5 * Math.cos(w.phase);
    const grp = 1.5 * (0.5 - 0.5 * (0.5 * Math.cos(w.phase) + 0.3 * Math.cos(w.p2) + 0.2 * Math.cos(w.p3)));
    let big = 0;
    if (w.big >= 0) {
      const k = s.sceneHeight || this.ny / cpm / 3, rk = Math.sqrt(k);   // tank height / 3 m: bigger scene, bigger wave
      const S = 0.7 * k * cpm, tf = 0.9 * rk, th = 0.4 * rk, tb = 5 * rk, t = (w.big += dt);
      if (t < tf) big = S * (0.5 - 0.5 * Math.cos(Math.PI * t / tf));
      else if (t < tf + th) big = S;
      else if (t < tf + th + tb) big = S * (0.5 + 0.5 * Math.cos(Math.PI * (t - tf - th) / tb));
      else w.big = -1;
    }
    const x = w.amp * (reg + (grp - reg) * w.mix) + big;
    w.vel = (x - w.x) / dt;
    w.x = x;
  }

  // Reserves slots for this step's faucet water; the particle update fills them.
  _spawn(dt) {
    const s = this.settings;
    this.full = false;
    this.spawnCount = 0;
    if (!s.faucetsOn || this.faucets.length === 0) return;
    const speed = s.flowSpeed * this.cellsPerMeter;
    const width = s.flowWidth * this.cellsPerMeter;
    const rate = width * speed * FluidSim.REST_DENSITY;   // particles per second
    const W = this.texW;

    for (const f of this.faucets) {
      if (this.spawnCount >= FluidSim.MAX_FAUCETS) break;
      f.carry = (f.carry || 0) + rate * dt;
      const n = Math.floor(f.carry);
      if (n <= 0) continue;
      f.carry -= n;

      let head, slots, spawned;
      if (this.frontier + n <= this.limit) {
        // Normal case: slots from the frontier up are guaranteed dead, so exactly n spawn.
        head = this.frontier;
        slots = spawned = n;
        this.frontier += n;
        this.activeRows = Math.max(this.activeRows, Math.min(this.texH, Math.ceil(this.frontier / W) + 2));
        this._written(this.frontier);
      } else {
        // Frontier at the limit: reuse dead slots (drained water) with a ring over the allowed
        // slots, using the per-row live counts to size the range.
        const total = this.limit;
        this.activeRows = Math.max(this.activeRows, Math.ceil(total / W));
        let idx = this.wrapHead % total, found = 0;
        head = idx;
        slots = 0;
        while (found < n && slots < total) {
          const row = Math.floor(idx / W);
          const span = Math.min((row + 1) * W - idx, total - slots);
          const free = Math.max(0, 1 - this.rowAlive[row] / W);
          const take = free > 0 ? Math.min(span, Math.ceil((n - found) / free)) : span;
          found += take * free;
          this.rowAlive[row] += take * free;
          slots += take;
          idx = (idx + take) % total;
        }
        this.wrapHead = idx;
        spawned = Math.round(found);
        if (found < n * 0.5) this.full = true;
        if (found < 1) continue;
        this._written(total);
      }

      const m = FluidSim.material(f.mat, f.temp);
      this._use(m.id);
      const k = this.spawnCount++ * 4;
      const A = this.vSpawnA, B = this.vSpawnB, C = this.vSpawnC;
      A[k] = head; A[k + 1] = slots; A[k + 2] = this.limit; A[k + 3] = m.id;
      B[k] = f.x; B[k + 1] = f.y; B[k + 2] = Math.cos(f.angle); B[k + 3] = Math.sin(f.angle);
      C[k] = width; C[k + 1] = speed * dt; C[k + 2] = speed; C[k + 3] = m.temp;
      this.alive += spawned;
    }
  }

  // ---- multigrid

  _smooth(l, rows, iters, omega, dt) {
    const lev = this.levels[l], P = l ? lev.p : this.t.pressure, U = this._u('smooth' + l);
    U.uSize = lev.size; U.uRowLimit = rows;
    U.uTypes = l ? lev.restrict.texs[1] : this.cellsTex;
    U.uRhs = l ? lev.restrict.texs[0] : this.t.div.tex;
    U.uRhsScale = l ? 1 : 1 / dt;
    U.uH2 = Math.pow(4, l);
    U.uOmega = omega;
    for (let i = 0; i < iters; i++) {
      for (let parity = 0; parity < 2; parity++) {
        U.uP = P.read.tex;
        U.uParity = parity;
        this._run(this.prog.mgSmooth, P.write, U, rows);
        P.swap();
      }
    }
  }

  _vcycle(l, rows, dt) {
    const L = this.levels;
    if (l === L.length - 1) {
      this._smooth(l, rows, 4, 1.5, dt);   // coarsest: a few SOR sweeps are enough on a tiny grid
      return;
    }
    this._smooth(l, rows, 2, 1.0, dt);

    const lev = L[l], next = L[l + 1], P = l ? lev.p : this.t.pressure;
    const cRows = Math.min(next.h, Math.ceil(rows / 2) + 1);
    const R = this._u('restrict' + l);
    R.uSize = lev.size; R.uRowLimit = rows;
    R.uTypes = l ? lev.restrict.texs[1] : this.cellsTex;
    R.uP = P.read.tex;
    R.uRhs = l ? lev.restrict.texs[0] : this.t.div.tex;
    R.uRhsScale = l ? 1 : 1 / dt;
    R.uH2 = Math.pow(4, l);
    this._run(this.prog.mgRestrict, next.restrict, R, cRows);

    GLU.clear(this.gl, next.p.read);
    GLU.clear(this.gl, next.p.write);
    this._vcycle(l + 1, cRows, dt);

    const G = this._u('prolong' + l);
    G.uSize = lev.size; G.uRowLimit = rows;
    G.uTypes = l ? lev.restrict.texs[1] : this.cellsTex;
    G.uP = P.read.tex; G.uCoarse = next.p.read.tex; G.uCoarseSize = next.size;
    G.uRhs = l ? lev.restrict.texs[0] : this.t.div.tex;
    this._run(this.prog.mgProlong, P.write, G, rows);
    P.swap();

    this._smooth(l, rows, 2, 1.0, dt);
  }

  step(dt, cycles) {
    if (!this.t || dt < 1e-4) return;
    const gl = this.gl, s = this.settings, t = this.t, pr = this.prog;
    const grid = this.grid;
    const rho0 = FluidSim.REST_DENSITY;

    this._updateWave(dt);
    Machines.update(this.machines, dt);
    this._spawn(dt);
    const rows = this.rowLimit = this._computeRowLimit();
    // Rows that join the computed region hold pressure from long ago: start them from zero.
    if (rows > this.lastRows) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, this.lastRows, this.nx, rows - this.lastRows);
      GLU.clear(gl, t.pressure.read);
      GLU.clear(gl, t.pressure.write);
      gl.disable(gl.SCISSOR_TEST);
    }
    this.lastRows = rows;

    // Particles -> grid (faces + density in one splat).
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);
    const S = this._u('p2g');
    this.vTarget[0] = this.nx + 1; this.vTarget[1] = this.ny + 1;
    S.uParticles = this.posTex; S.uAttr = this.attrTex; S.uTexWidth = this.texW; S.uTarget = this.vTarget;
    // Point centred at the particle + 0.5 cell: 3 pixels cover every face and cell centre
    // within one cell of it (the tent kernels), 4 would only add zero-weight fragments.
    S.uOffset = this.vOffset; S.uPointSize = 3;
    this._materialUniforms(S);
    const resting = this.used & ((1 << FluidSim.MAT.sand) | (1 << FluidSim.MAT.lava));
    this._points(pr.p2g, resting ? t.p2g : this.p2gLite, S, this.drawCount);

    // Normalise + classify (one pass), divergence, multigrid pressure, projection.
    const G = this._mach(this._u('prep'));
    G.uAccum = t.p2g.texs[0]; G.uDensity = this.densityTex; G.uObstacle = t.obstacle.read.tex;
    G.uGrid = grid; G.uWallX = this.wave.x; G.uWallVel = this.wave.vel; G.uFluidThreshold = 0.2 * rho0;
    this._run(pr.gridPrep, t.prep, G, rows + 1);

    // Viscosity (implicit, Jacobi) only while a viscous fluid is present.
    let vel = this.velOldTex;
    const viscIters = this._viscIters();
    if (viscIters > 0) {
      const V = this._u('visc'), vt = t.visc;
      V.uVel0 = this.velOldTex; V.uCells = this.cellsTex; V.uAcc = this.densityTex;
      V.uGrid = grid; V.uRowLimit = rows;
      V.uA = 4000 * dt * (this.ny / 120) ** 2;
      for (let i = 0; i < viscIters; i++) {
        V.uVelK = i === 0 ? this.velOldTex : vt.read.tex;
        this._run(pr.viscosity, vt.write, V, rows + 1);
        vt.swap();
      }
      vel = vt.read.tex;
    }

    const D = this._u('div');
    D.uGrid = grid; D.uRowLimit = rows; D.uCells = this.cellsTex; D.uVel = vel;
    D.uRestDensity = rho0; D.uDriftK = this.driftRate / rho0; D.uDriftCap = this.driftCap * rho0;
    this._run(pr.divergence, t.div, D, rows);

    const n = Math.max(1, cycles | 0);
    for (let c = 0; c < n; c++) this._vcycle(0, rows, dt);

    const J = this._u('project');
    J.uGrid = grid; J.uRowLimit = rows; J.uCells = this.cellsTex; J.uVel = vel;
    J.uP = t.pressure.read.tex; J.uDt = dt;
    this._run(pr.project, t.velNew, J, rows + 1);

    // Grid -> particles, then move them.
    const nd = Math.min(this.drains.length, FluidSim.MAX_DRAINS);
    for (let i = 0; i < nd; i++) {
      const d = this.drains[i];
      this.vDrains[i * 3] = d.x; this.vDrains[i * 3 + 1] = d.y; this.vDrains[i * 3 + 2] = d.r;
    }
    const m = this.mouse;
    this.vMouse[0] = m.x; this.vMouse[1] = m.y; this.vMouse[2] = m.radius; this.vMouse[3] = m.active ? 1 : 0;
    this.vMouseVel[0] = m.vx; this.vMouseVel[1] = m.vy;
    const nh = Math.min(this.heaters.length, FluidSim.MAX_HEATERS);
    for (let i = 0; i < nh; i++) {
      const h = this.heaters[i];
      const v = this.vHeaters, k = i * 4;
      v[k] = h.x; v[k + 1] = h.y; v[k + 2] = h.r; v[k + 3] = h.temp;
    }
    const p = t.particles;
    const Up = this._materialUniforms(this._mach(this._u('update')));
    Up.uParticles = p.read.texs[0]; Up.uAttr = p.read.texs[1]; Up.uVel = t.velNew.tex; Up.uVelOld = this.velOldTex; Up.uObstacle = t.obstacle.read.tex;
    Up.uGrid = grid; Up.uRowLimit = rows; Up.uDt = dt; Up.uGravity = s.gravity * this.cellsPerMeter; Up.uFlip = s.flip;
    Up.uMaxSpeed = 3 / dt; Up.uWallX = this.wave.x; Up.uWallVel = this.wave.vel;
    Up.uMouse = this.vMouse; Up.uMouseVel = this.vMouseVel; Up.uMouseRate = 12;
    Up.uDrains = this.vDrains; Up.uDrainCount = nd;
    Up.uDensity = this.densityTex; Up.uRest = this.restTex; Up.uRestDensity = rho0; Up.uSeparation = this.separation;
    Up.uHeaters = this.vHeaters; Up.uHeaterCount = nh; Up.uCellsPerMeter = this.cellsPerMeter; Up.uSeed = this.seed++;
    Up.uTexWidth = this.texW; Up.uSpawnA = this.vSpawnA; Up.uSpawnB = this.vSpawnB; Up.uSpawnC = this.vSpawnC;
    Up.uSpawnCount = this.spawnCount;
    this._run(pr.update, p.write, Up, this.activeRows);
    p.swap();

    // With lava around, now and then turn solidified lava into obstacle rock (frees particles).
    if ((this.used & (1 << FluidSim.MAT.lava)) && (this.stepCount = (this.stepCount || 0) + 1) % 15 === 0) {
      const o = t.obstacle, L = this._u('solidify');
      L.uObstacle = o.read.tex; L.uDensity = this.densityTex; L.uMinDensity = 0.6 * rho0;
      this._run(pr.solidify, o.write, L);   // whole grid, so the other buffer stays a full copy
      o.swap();
    }
  }

  // Spray, foam and bubbles; once per frame after the simulation steps.
  updateDiffuse(dt) {
    const s = this.settings;
    if (!this.t || dt <= 0 || !s.spray) return;
    const t = this.t, d = t.diffuse, rho0 = FluidSim.REST_DENSITY, cpm = this.cellsPerMeter;
    const U = this._mach(this._u('diffuse'));
    U.uDiffA = d.read.texs[0]; U.uDiffB = d.read.texs[1];
    U.uParticles = this.posTex; U.uAttr = this.attrTex; U.uFluidTexWidth = this.texW; U.uFluidCount = this.drawCount;
    U.uDiffTexWidth = FluidSim.DIFFUSE_SIZE;
    U.uVel = t.velNew.tex; U.uDensity = this.densityTex; U.uObstacle = t.obstacle.read.tex;
    U.uGrid = this.grid; U.uDt = dt; U.uGravity = s.gravity * cpm; U.uRestDensity = rho0;
    U.uEmit = s.spray === 2 ? 0.012 : 0.004; U.uSpeedMin = 1.2 * cpm; U.uSpeedMax = 3.5 * cpm;
    U.uBuoyancy = 0.4 * cpm; U.uWallX = this.wave.x; U.uSeed = this.seed++;
    this._run(this.prog.diffuse, d.write, U);
    d.swap();
  }
}
