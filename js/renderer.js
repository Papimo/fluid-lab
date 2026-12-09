'use strict';

// Draws the simulation: particles are splatted into a soft density field at reduced
// resolution (RG16F: density, density * speed), blurred, then a composite shader turns that
// into a shaded water surface. Spray/foam and flow arrows are drawn on top.
// Two views: the flat side view, and the aquarium (same field ray-marched through a glass
// tank with depth, orbit camera).
// While other materials than water are present, a second field (RGBA16F) carries their
// colour; the colour map overlay (speed / pressure / temperature) is drawn in the same pass.
// Uniform objects are reused between frames (no per-frame allocations).
class Renderer {
  static SPLAT_RADIUS = 1.5;   // in cells; large enough that the kernels merge into one body

  constructor(gl, caps, sim, canvas) {
    this.gl = gl;
    this.caps = caps;
    this.sim = sim;
    this.canvas = canvas;
    this.fmt = GLU.formats(gl);
    const S = SHADERS;
    this.prog = {
      splat: GLU.program(gl, S.pointsVS, S.splatFS, 'splat'),
      splatTint: GLU.program(gl, S.splatTintVS, S.splatTintFS, 'splatTint'),
      gridSplat: GLU.program(gl, S.fullscreenVS, S.gridSplatFS, 'gridSplat'),
      blur: GLU.program(gl, S.fullscreenVS, S.blurFS, 'blur'),
      depth: GLU.program(gl, S.fullscreenVS, S.depthFS, 'depth'),
      particles: GLU.program(gl, S.particleShowVS, S.particleViewFS, 'particleView'),
      composite: GLU.program(gl, S.fullscreenVS, S.compositeFS, 'composite'),
      aquarium: GLU.program(gl, S.fullscreenVS, S.aquariumFS, 'aquarium'),
      diffuse: GLU.program(gl, S.diffuseVS, S.diffuseFS, 'diffuse'),
      arrows: GLU.program(gl, S.arrowsVS, S.arrowsFS, 'arrows'),
    };
    this.splat = null;
    this.splatScale = 0.35;   // splat buffer resolution relative to the canvas (in CSS pixels)
    this.pixelScale = 1;      // auto quality: fewer canvas pixels on high-DPI screens (never below 1 per CSS px)
    this.forceGrid = false;   // set by auto quality as an emergency step
    this.U = { splat: {}, splatTint: {}, gridSplat: {}, blurX: {}, blurY: {}, tintX: {}, tintY: {}, depth: {}, composite: {}, aquarium: {}, particles: {}, diffuse: {}, arrows: {} };
    this.view2D = new View2D(sim, canvas);
    this.aquarium = null;   // created with the settings on the first render
    this.settings = null;
    this.vSplatRes = new Float32Array(2);
    this.vZero = new Float32Array(2);
    this.vRes = new Float32Array(2);
    this.vAqRes = new Float32Array(2);
    this.vDirX = new Float32Array(2);
    this.vDirY = new Float32Array(2);
  }

  // Colour map uniforms (shared by the composite and the aquarium).
  _overlayUniforms(U, settings) {
    const sim = this.sim, mode = { speed: 1, pressure: 2, temp: 3 }[settings.heatmap] || 0;
    U.uHeatMode = mode;
    U.uHVel = sim.t.velNew.tex; U.uHP = sim.t.pressure.read.tex; U.uHAcc = sim.densityTex; U.uHGrid = sim.gridSize;
    // Speed: 0..4 m/s. Pressure: 0..the hydrostatic pressure at the bottom of a full tank.
    U.uHScale = mode === 1 ? 1 / (4 * sim.cellsPerMeter)
      : mode === 2 ? 1 / (Math.max(settings.gravity, 1) * sim.cellsPerMeter * sim.ny) : 1;
    U.uTint = this.tint.tex; U.uTintOn = sim.hasTint ? 1 : 0;
    return U;
  }

  // Current view (used by the UI for pointer and overlay mapping).
  get view() {
    const s = this.settings;
    if (s && s.view3d === 'aquarium') {
      if (!this.aquarium) this.aquarium = new AquariumView(this.sim, this.canvas, s);
      return this.aquarium;
    }
    return this.view2D;
  }

  setSplatScale(scale, pixelScale = 1) {
    if (scale === this.splatScale && pixelScale === this.pixelScale) return;
    this.splatScale = scale;
    this.pixelScale = pixelScale;
    this.resize(true);
  }

  resize(force = false) {
    const gl = this.gl;
    // High-DPI: the composite costs per pixel (4x at DPR 2); auto quality may trade some of
    // that sharpness away. The soft splat field gains little from extra pixels: it grows with
    // the square root of the DPR only.
    const sys = Math.min(window.devicePixelRatio || 1, 2);
    const dpr = sys > 1 ? Math.max(1, sys * this.pixelScale) : sys;
    const cw = this.canvas.clientWidth * Math.sqrt(sys), ch = this.canvas.clientHeight * Math.sqrt(sys);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    // The splat covers the whole tank: zoomed in, it gets more texels (at most 2x) so the
    // water stays sharp in the window.
    const r = this.view2D.rect, z = this.settings && this.settings.view3d === 'aquarium' ? null : this.view2D.win;
    const zx = z ? Math.min(2, this.sim.nx / r.w) : 1, zy = z ? Math.min(2, this.sim.ny / r.h) : 1;
    const sw = Math.max(1, Math.round(cw * this.splatScale * zx));
    const sh = Math.max(1, Math.round(ch * this.splatScale * zy));
    if (this.canvas.width === w && this.canvas.height === h && this.splat && this.splat.w === sw && this.splat.h === sh && !force) return;
    this.canvas.width = w;
    this.canvas.height = h;
    if (this.splat) {
      for (const t of [this.splat, this.blurTmp, this.tint, this.tintTmp, this.depth, this.aqTarget]) GLU.destroyTarget(gl, t);
      gl.deleteFramebuffer(this.splatMrt);
    }
    this.splat = GLU.target(gl, sw, sh, this.fmt.RG16F, gl.LINEAR);
    this.blurTmp = GLU.target(gl, sw, sh, this.fmt.RG16F, gl.LINEAR);
    this.tint = GLU.target(gl, sw, sh, this.fmt.F16, gl.LINEAR);
    this.tintTmp = GLU.target(gl, sw, sh, this.fmt.F16, gl.LINEAR);
    this.depth = GLU.target(gl, sw, sh, this.fmt.R16F, gl.LINEAR);
    this.aqTarget = GLU.target(gl, Math.max(1, Math.ceil(w / 2)), Math.max(1, Math.ceil(h / 2)), this.fmt.U8, gl.LINEAR);
    // Splat and material colour in one draw.
    this.splatMrt = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.splatMrt);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.splat.tex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.tint.tex, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.vDirX[0] = 1 / sw;
    this.vDirY[1] = 1 / sh;
    this.vSplatRes[0] = sw;
    this.vSplatRes[1] = sh;
  }

  _particleUniforms(U, pointSize) {
    const sim = this.sim;
    U.uParticles = sim.posTex;
    U.uAttr = sim.attrTex;
    U.uTexWidth = sim.texW;
    U.uTarget = sim.gridSize;
    U.uOffset = this.vZero;
    U.uPointSize = Math.min(pointSize, this.caps.maxPointSize);
    return U;
  }

  _copyMach(U) {
    const m = this.sim.machUniforms;
    U.uMachA = m.uMachA; U.uMachB = m.uMachB; U.uMachCount = m.uMachCount;
    return U;
  }

  render(settings) {
    const gl = this.gl, sim = this.sim;
    if (!sim.t) return;
    this.settings = settings;
    const view = this.view;
    view.update();
    const R = Renderer.SPLAT_RADIUS;
    const threshold = 0.3 * Math.PI * R * R;
    const showWater = settings.view === 'water';

    // The grid field has no material colours: with other materials, always splat particles.
    if (showWater && (settings.waterRender === 'grid' || this.forceGrid) && !sim.hasTint) {
      // Field from the grid density: one full-screen pass at splat resolution, no blur needed.
      const U = this.U.gridSplat;
      U.uDensity = sim.densityTex; U.uVel = sim.t.velNew.tex; U.uGrid = sim.gridSize;
      U.uRes = this.vSplatRes; U.uScale = Math.PI * R * R / 4;   // same interior level as the splats
      gl.useProgram(this.prog.gridSplat.program);
      GLU.setUniforms(gl, this.prog.gridSplat, U);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.splat.fbo);
      gl.viewport(0, 0, this.splat.w, this.splat.h);
      GLU.draw(gl, gl.TRIANGLES, 3);
    } else if (showWater) {
      const tinted = sim.hasTint;
      const prog = tinted ? this.prog.splatTint : this.prog.splat;
      if (tinted) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.splatMrt);
        gl.viewport(0, 0, this.splat.w, this.splat.h);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      } else {
        GLU.clear(gl, this.splat);
      }
      gl.enable(gl.BLEND);
      gl.blendEquation(gl.FUNC_ADD);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(prog.program);
      GLU.setUniforms(gl, prog, this._particleUniforms(tinted ? this.U.splatTint : this.U.splat, 2 * R * this.splat.h / sim.ny));
      GLU.draw(gl, gl.POINTS, sim.drawCount);
      gl.disable(gl.BLEND);

      // Blur splat -> tmp (x) -> splat (y): interior noise disappears, the surface stays crisp
      // enough because the threshold sits on a steep part of the field.
      const sw = this.splat.w, sh = this.splat.h;
      gl.useProgram(this.prog.blur.program);
      const bx = this.U.blurX, by = this.U.blurY;
      bx.uSrc = this.splat.tex; bx.uDir = this.vDirX;
      GLU.setUniforms(gl, this.prog.blur, bx);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.blurTmp.fbo);
      gl.viewport(0, 0, sw, sh);
      GLU.draw(gl, gl.TRIANGLES, 3);
      by.uSrc = this.blurTmp.tex; by.uDir = this.vDirY;
      GLU.setUniforms(gl, this.prog.blur, by);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.splat.fbo);
      GLU.draw(gl, gl.TRIANGLES, 3);
      if (tinted) {
        const tx = this.U.tintX, ty = this.U.tintY;
        tx.uSrc = this.tint.tex; tx.uDir = this.vDirX;
        GLU.setUniforms(gl, this.prog.blur, tx);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.tintTmp.fbo);
        GLU.draw(gl, gl.TRIANGLES, 3);
        ty.uSrc = this.tintTmp.tex; ty.uDir = this.vDirY;
        GLU.setUniforms(gl, this.prog.blur, ty);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.tint.fbo);
        GLU.draw(gl, gl.TRIANGLES, 3);
      }
    }

    // 2D: depth below the surface at splat resolution (the composite only looks it up).
    if (showWater && !view.is3D) {
      const D = this.U.depth;
      D.uSplat = this.splat.tex; D.uGridSize = sim.gridSize; D.uThreshold = threshold;
      gl.useProgram(this.prog.depth.program);
      GLU.setUniforms(gl, this.prog.depth, D);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.depth.fbo);
      gl.viewport(0, 0, this.depth.w, this.depth.h);
      GLU.draw(gl, gl.TRIANGLES, 3);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    this.vRes[0] = this.canvas.width; this.vRes[1] = this.canvas.height;
    if (view.is3D) {
      // The ray march is expensive per pixel: render it at half resolution, upscaled below.
      const aq = this.aqTarget;
      gl.bindFramebuffer(gl.FRAMEBUFFER, aq.fbo);
      gl.viewport(0, 0, aq.w, aq.h);
      this.vAqRes[0] = aq.w; this.vAqRes[1] = aq.h;
      const A = this._copyMach(this.U.aquarium);
      A.uSplat = this.splat.tex; A.uObstacle = sim.t.obstacle.read.tex; A.uInvVP = view.invVP;
      A.uRes = this.vAqRes; A.uGridSize = sim.gridSize; A.uDepth = view.depth; A.uThreshold = threshold;
      A.uFoamSpeed = 2.5 * sim.cellsPerMeter; A.uWallX = sim.wave.x; A.uShowWater = showWater ? 1 : 0;
      this._overlayUniforms(A, settings);
      gl.useProgram(this.prog.aquarium.program);
      GLU.setUniforms(gl, this.prog.aquarium, A);
    } else {
      const C = this._copyMach(this.U.composite);
      C.uSplat = this.splat.tex;
      C.uDepth = this.depth.tex;
      C.uObstacle = sim.t.obstacle.read.tex;
      C.uRes = this.vRes;
      C.uGridSize = sim.gridSize;
      const r = view.rect, V = this.vView || (this.vView = new Float32Array(4));
      V[0] = r.x / sim.nx; V[1] = r.y / sim.ny; V[2] = r.w / sim.nx; V[3] = r.h / sim.ny;
      C.uView = V;
      C.uThreshold = threshold;
      C.uFoamSpeed = 2.5 * sim.cellsPerMeter;
      C.uWallX = sim.wave.x;
      C.uShowWater = showWater ? 1 : 0;
      C.uKernel = R;
      this._overlayUniforms(C, settings);
      gl.useProgram(this.prog.composite.program);
      GLU.setUniforms(gl, this.prog.composite, C);
    }
    GLU.draw(gl, gl.TRIANGLES, 3);
    if (view.is3D) {
      const aq = this.aqTarget;
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, aq.fbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      gl.blitFramebuffer(0, 0, aq.w, aq.h, 0, 0, this.canvas.width, this.canvas.height, gl.COLOR_BUFFER_BIT, gl.LINEAR);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    }

    // Matrix and depth for things drawn in cell space (3D: spread through the tank).
    const W = this.canvas.width, H = this.canvas.height;
    const pointMatrix = view.is3D ? view.vp : view.cellToClip;
    const depth = view.is3D ? view.depth : 0;
    const pxPerCell = view.scale(sim.nx / 2, sim.ny / 2, W, H);
    const wCenter = view.is3D ? Mat4.transform(view.vp, sim.nx / 2, sim.ny / 2, depth / 2)[3] : 1;

    if (!showWater) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.prog.particles.program);
      const P = this.U.particles;
      P.uParticles = sim.posTex; P.uAttr = sim.attrTex; P.uTexWidth = sim.texW;
      P.uCellToClip = pointMatrix; P.uDepth = depth;
      P.uPointSize = Math.min(Math.max(2, 0.8 * pxPerCell), this.caps.maxPointSize) * wCenter;
      P.uSpeedScale = 1 / (4 * sim.cellsPerMeter);
      GLU.setUniforms(gl, this.prog.particles, P);
      GLU.draw(gl, gl.POINTS, sim.drawCount);
      gl.disable(gl.BLEND);
    }

    if (settings.spray) this._drawDiffuse(pointMatrix, depth, pxPerCell);
    if (settings.flow) this._drawArrows(view.is3D ? view.frontToClip : view.cellToClip, pxPerCell);
  }

  _drawDiffuse(matrix, depth, pxPerCell) {
    const gl = this.gl, sim = this.sim, d = sim.t.diffuse.read, U = this.U.diffuse;
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.prog.diffuse.program);
    U.uDiffA = d.texs[0]; U.uDiffB = d.texs[1]; U.uTexWidth = FluidSim.DIFFUSE_SIZE;
    U.uCellToClip = matrix; U.uDepth = depth; U.uPxPerCell = pxPerCell;
    GLU.setUniforms(gl, this.prog.diffuse, U);
    GLU.draw(gl, gl.POINTS, sim.diffuseCount);
    gl.disable(gl.BLEND);
  }

  // One arrow per block of `step` cells, about 40 px apart on screen (on the front glass in 3D).
  _drawArrows(matrix, pxPerCell) {
    const gl = this.gl, sim = this.sim, U = this.U.arrows;
    const step = Math.max(3, Math.round((40 * Math.min(window.devicePixelRatio || 1, 2)) / pxPerCell));
    const cols = Math.floor(sim.nx / step), rows = Math.floor(sim.ny / step);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.prog.arrows.program);
    U.uVel = sim.t.velNew.tex; U.uCells = sim.cellsTex; U.uGrid = sim.gridSize; U.uRowLimit = sim.rowLimit;
    U.uStep = step; U.uCols = cols; U.uScale = step / (2 * sim.cellsPerMeter); U.uCurlScale = 0.25;
    U.uCellToClip = matrix; U.uZ = 0;
    GLU.setUniforms(gl, this.prog.arrows, U);
    GLU.draw(gl, gl.LINES, cols * rows * 6);
    gl.disable(gl.BLEND);
  }
}
