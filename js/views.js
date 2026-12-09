'use strict';

// Views map between simulation cells and the screen, for the GL renderer (cellToClip) and
// for the UI (pointer -> cell, cell -> overlay pixel). Overlay pixels are device pixels of the
// overlay canvas (same size as the GL canvas).

// Flat side view: the tank (or the zoomed window `win` on it, in cells) fills the canvas.
class View2D {
  constructor(sim, canvas) {
    this.sim = sim;
    this.canvas = canvas;
    this.is3D = false;
    this.win = null;   // { x, y, w, h } in cells; null = the whole tank
    this.cellToClip = Mat4.create();
  }

  get rect() { return this.win || { x: 0, y: 0, w: this.sim.nx, h: this.sim.ny }; }

  update() {
    const r = this.rect, m = this.cellToClip;
    m.fill(0);
    m[0] = 2 / r.w; m[5] = 2 / r.h; m[12] = -1 - 2 * r.x / r.w; m[13] = -1 - 2 * r.y / r.h; m[15] = 1;   // z is dropped
  }

  toCell(clientX, clientY) {
    const b = this.canvas.getBoundingClientRect(), r = this.rect;
    return {
      x: r.x + ((clientX - b.left) / b.width) * r.w,
      y: r.y + (1 - (clientY - b.top) / b.height) * r.h,
    };
  }

  toScreen(x, y, W, H) { const r = this.rect; return [((x - r.x) / r.w) * W, H - ((y - r.y) / r.h) * H]; }
  scale(x, y, W) { return W / this.rect.w; }
  angle(x, y, a) { return -a; }   // canvas y points down
}

// Aquarium: the 2D simulation shown as a glass tank with depth, seen by an orbit camera.
// Cell space: x in [0, nx], y in [0, ny], z in [0, depth] (z = depth is the front glass).
class AquariumView {
  constructor(sim, canvas, settings) {
    this.sim = sim;
    this.canvas = canvas;
    this.settings = settings;
    this.is3D = true;
    this.model = Mat4.create();
    this.viewM = Mat4.create();
    this.proj = Mat4.create();
    this.vp = Mat4.create();          // cell space -> clip
    this.invVP = Mat4.create();       // clip -> cell space
    this.cellToClip = Mat4.create();  // vp at the middle plane (for 2D overlays drawn in GL)
    this.frontToClip = Mat4.create(); // vp at the front glass
    this.tmp = Mat4.create();
  }

  get depth() { return this.settings.aqDepth * this.sim.ny; }

  update() {
    const s = this.settings, nx = this.sim.nx, ny = this.sim.ny, D = this.depth;
    const W = this.canvas.width || 1, H = this.canvas.height || 1, aspect = W / H;
    // Model: cells -> world units (tank height 1), centred on the origin.
    Mat4.scaleTranslate(this.model, 1 / ny, 1 / ny, 1 / ny, -nx / ny / 2, -0.5, -D / ny / 2);
    const yaw = (s.aqYaw * Math.PI) / 180, pitch = (s.aqPitch * Math.PI) / 180;
    const fov = (32 * Math.PI) / 180;
    // Distance that fits the tank on screen, then the user zoom.
    const halfW = nx / ny / 2 + D / ny / 2, halfH = 0.5 + D / ny / 2;
    const fit = Math.max(halfH, halfW / aspect) / Math.tan(fov / 2);
    const dist = (fit * 1.15 + D / ny) / s.aqZoom;
    const eye = [Math.sin(yaw) * Math.cos(pitch) * dist, Math.sin(pitch) * dist, Math.cos(yaw) * Math.cos(pitch) * dist];
    Mat4.lookAt(this.viewM, eye, [0, -0.04, 0], [0, 1, 0]);
    Mat4.perspective(this.proj, fov, aspect, 0.02, 50);
    Mat4.multiply(this.vp, this.proj, this.viewM);
    Mat4.multiply(this.vp, this.vp, this.model);
    Mat4.invert(this.invVP, this.vp);
    Mat4.scaleTranslate(this.tmp, 1, 1, 0, 0, 0, D / 2);
    Mat4.multiply(this.cellToClip, this.vp, this.tmp);
    Mat4.scaleTranslate(this.tmp, 1, 1, 0, 0, 0, D);
    Mat4.multiply(this.frontToClip, this.vp, this.tmp);
  }

  // Pointer -> cell on the tank's middle plane (z = depth / 2).
  toCell(clientX, clientY) {
    const r = this.canvas.getBoundingClientRect();
    const nxd = ((clientX - r.left) / r.width) * 2 - 1, nyd = 1 - ((clientY - r.top) / r.height) * 2;
    const a = this._unproject(nxd, nyd, -1), b = this._unproject(nxd, nyd, 1);
    const zc = this.depth / 2, dz = b[2] - a[2];
    const t = Math.abs(dz) > 1e-9 ? (zc - a[2]) / dz : 0;
    return { x: a[0] + (b[0] - a[0]) * t, y: a[1] + (b[1] - a[1]) * t };
  }

  _unproject(x, y, z) {
    const m = this.invVP;
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    return [
      (m[0] * x + m[4] * y + m[8] * z + m[12]) / w,
      (m[1] * x + m[5] * y + m[9] * z + m[13]) / w,
      (m[2] * x + m[6] * y + m[10] * z + m[14]) / w,
    ];
  }

  toScreen(x, y, W, H) {
    const p = Mat4.transform(this.vp, x, y, this.depth / 2);
    return [((p[0] / p[3] + 1) / 2) * W, ((1 - p[1] / p[3]) / 2) * H];
  }

  scale(x, y, W, H) {
    const a = this.toScreen(x, y, W, H), b = this.toScreen(x + 1, y, W, H);
    return Math.hypot(b[0] - a[0], b[1] - a[1]);
  }

  angle(x, y, a, W = 1, H = 1) {
    const p = this.toScreen(x, y, W, H), q = this.toScreen(x + Math.cos(a), y + Math.sin(a), W, H);
    return Math.atan2(q[1] - p[1], q[0] - p[0]);
  }
}
