'use strict';

// WGSL for the WebGPU FLIP solver (same physics as shaders.js, as compute shaders).
//
// Units: cells, cells/s, y up. Grid arrays with stride FW = NX + 1 ("face layout", index fi):
//   acc      9 x atomic<i32> per face/cell, fixed point (P2G sums, cleared by gridPrep)
//   velOld   vec2 (u at the left face, v at the bottom face)
//   velNew   vec4 (u, v, valid u, valid v)
//   cells    vec4 (type 0 air / 1 fluid / 2 solid, solid u, resting density, solid v)
//   sums     vec4 (density, density*T/100, density*rho, density*viscosity)
// Arrays with stride NX (index ci): obstacle (f32 0..1), div, pressure, types0.
// Particles: one array of Particle {pv = (x, y, vx, vy), at = (material, T, frozen, 0)}, always
// packed: the live ones are [0, count). The update writes survivors into the other buffer with
// an atomic counter (no dead slots, no per-row bookkeeping), faucets append after them.
// State buffer (u32): 0 count, 1 next, 2..5 fast/splash/boil/full (this step), 6..9 the same
// of the last step (read back). Args buffer: 0..2 dispatch args, 4..7 draw args (6, count, 0, 0)
// (separate, since a buffer may not be both indirect source and writable in one dispatch).

const SIM_WGSL = (() => {
  // Variable-density pressure solve: fluid cells carry their density in the type code
  // (1 + 0.1 (rho - 1), stays inside the 0.5..1.5 "fluid" band), faces use 1 / rho.
  // ?rho=0 = the old constant-density solve with full buoyancy force (for comparison).
  const RHO_SOLVE = typeof location === 'undefined' || !/[?&]rho=0\b/.test(location.search);
  const rhoCode = /* wgsl */`
fn fluidCode(rho: f32) -> f32 { return ${RHO_SOLVE ? '1.0 + 0.1 * (clamp(rho, 0.5, 3.0) - 1.0)' : '1.0'}; }
fn codeRho(t: f32) -> f32 { return 1.0 + 10.0 * (t - 1.0); }
`;
  const BUOY_SUB = RHO_SOLVE ? '0.3' : '1.0';   // remaining sub-cell buoyancy (mixed cells)
  const params = /* wgsl */`
struct Params {
  grid: vec2i, cap: u32, seed: u32,
  dt: f32, gravity: f32, flip: f32, maxSpeed: f32,
  wallX: f32, wallVel: f32, fluidThr: f32, rest: f32,
  driftK: f32, driftCap: f32, separation: f32, cpm: f32,
  viscA: f32, mouseRate: f32, drainCount: u32, heaterCount: u32,
  mouse: vec4f,
  mouseVel: vec2f, machCount: u32, pumpCount: u32,
  visc: vec4f,
  fast: f32, splash: f32, spawnCount: u32, spawnTotal: u32,
  drains: array<vec4f, 4>,
  heaters: array<vec4f, 4>,
  machA: array<vec4f, 8>, machB: array<vec4f, 8>,
  pumpA: array<vec4f, 4>, pumpB: array<vec4f, 4>,
  spawnA: array<vec4f, 4>, spawnB: array<vec4f, 4>, spawnC: array<vec4f, 4>,
}
struct Particle { pv: vec4f, at: vec4f }
@group(0) @binding(0) var<uniform> P: Params;
fn fi(c: vec2i) -> i32 { return c.y * (P.grid.x + 1) + c.x; }
fn ci(c: vec2i) -> i32 { return c.y * P.grid.x + c.x; }
fn inGrid(c: vec2i) -> bool { return c.x >= 0 && c.y >= 0 && c.x < P.grid.x && c.y < P.grid.y; }
const SC = 32768.0;   // fixed-point scale of the P2G sums
`;

  const hash = /* wgsl */`
fn hashU(x0: u32) -> u32 {
  var x = x0;
  x ^= x >> 16u; x *= 0x7feb352du;
  x ^= x >> 15u; x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
fn rand(x: u32) -> f32 { return f32(hashU(x)) * (1.0 / 4294967296.0); }
`;

  const materials = /* wgsl */`
fn matRho(m: i32) -> f32 {
  if (m == 1) { return 0.8; }
  if (m == 2) { return 1.4; }
  if (m == 3) { return 2.4; }
  if (m == 4) { return 1.9; }
  return 1.0;
}
fn rhoEff(m: i32, T: f32) -> f32 { return matRho(m) * (1.0 - clamp(0.0012 * (T - 20.0), -0.03, 0.25)); }
fn viscEff(m: i32, T: f32, frozen: f32) -> f32 {
  if (frozen > 0.5) { return 2.0; }
  if (m == 4) { return 0.0; }
  var v = P.visc[min(m, 3)];
  v = v * v;
  if (m == 3) { v = mix(v, 1.0, 1.0 - smoothstep(550.0, 950.0, T)); }
  return v;
}
`;

  const machines = /* wgsl */`
fn sdBox(p: vec2f, b: vec2f) -> f32 { let d = abs(p) - b; return length(max(d, vec2f(0.0))) + min(max(d.x, d.y), 0.0); }
fn sdSeg(p: vec2f, a: vec2f, b: vec2f) -> f32 {
  let pa = p - a; let ba = b - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  return length(pa - ba * h);
}
struct Sdf { d: f32, vel: vec2f }
// Distance to the nearest machine (negative inside) and its surface velocity there.
fn machineSDF(p: vec2f) -> Sdf {
  var best = 1e9;
  var vel = vec2f(0.0);
  for (var i = 0u; i < min(P.machCount, 8u); i++) {
    let A = P.machA[i]; let B = P.machB[i];
    let q = p - A.yz;
    var d: f32; var v: vec2f;
    if (A.x < 1.5) {
      let R = A.w; let lq = length(q);
      if (lq > R + 1.0) { d = lq - R; v = vec2f(0.0); }
      else {
        d = lq - R * 0.22;
        let n = u32(B.z);
        for (var k = 0u; k < min(n, 8u); k++) {
          let a = B.x + 6.2831853 * f32(k) / f32(n);
          d = min(d, sdSeg(q, vec2f(0.0), vec2f(cos(a), sin(a)) * R) - B.w);
        }
        v = B.y * vec2f(-q.y, q.x);
      }
    } else {
      d = sdBox(q, vec2f(A.w, B.x));
      v = B.yz;
    }
    if (d < best) { best = d; vel = v; }
  }
  return Sdf(best, vel);
}
fn pumpForce(p: vec2f, vel0: vec2f, dt: f32) -> vec2f {
  var vel = vel0;
  for (var i = 0u; i < min(P.pumpCount, 4u); i++) {
    let A = P.pumpA[i]; let B = P.pumpB[i];
    if (B.z < 0.5) { continue; }
    let spd = length(A.zw);
    if (spd < 1e-4) { continue; }
    let dir = A.zw / spd; let q = p - A.xy;
    if (abs(dot(q, dir)) < B.x && abs(dot(q, vec2f(-dir.y, dir.x))) < B.y) {
      vel = mix(vel, A.zw, 1.0 - exp(-6.0 * dt));
    }
  }
  return vel;
}
`;

  // Appending a particle to the output buffer (+ statistics for the sound).
  const state = /* wgsl */`
struct State {
  count: atomic<u32>, next: atomic<u32>,
  fast: atomic<u32>, splash: atomic<u32>, boil: atomic<u32>, full: atomic<u32>,
  outs: array<u32, 4>,
  top: atomic<u32>,   // highest particle row + 1 since the last row pass (see rowsCode)
}
fn emit(p: Particle) {
  let i = atomicAdd(&st.next, 1u);
  if (i >= P.cap) { atomicStore(&st.full, 1u); return; }
  dst[i] = p;
  let r = u32(clamp(p.pv.y, 0.0, 65535.0)) + 1u;
  if (r > atomicLoad(&st.top)) { atomicMax(&st.top, r); }   // load first: few atomics on one address
  let sp = length(p.pv.zw);
  if (sp > P.fast) { atomicAdd(&st.fast, 1u); }
  if (sp > P.splash) { atomicAdd(&st.splash, 1u); }
  if (p.at.x < 0.5 && p.at.y > 95.0) { atomicAdd(&st.boil, 1u); }
}
`;

  // ------------------------------------------------------------ particles -> grid

  const p2g = params + materials + /* wgsl */`
@group(0) @binding(1) var<storage, read> parts: array<Particle>;
@group(0) @binding(2) var<storage, read_write> acc: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read> st: array<u32>;
fn add(i: i32, v: f32) { if (v != 0.0) { atomicAdd(&acc[i], i32(round(v * SC))); } }
fn w2(t: vec2f, dx: i32, dy: i32) -> f32 {
  return select(1.0 - t.x, t.x, dx == 1) * select(1.0 - t.y, t.y, dy == 1);
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= st[0]) { return; }
  let p = parts[g.x];
  let pos = p.pv.xy;
  let m = i32(p.at.x + 0.5);
  let T = p.at.y; let frozen = p.at.z;
  let vals = vec4f(T * 0.01, rhoEff(m, T), viscEff(m, T, frozen), select(0.0, 1.0, m == 4 || frozen > 0.5));
  let FW = P.grid.x + 1; let FH = P.grid.y + 1;
  // u faces sit at (i, j + 0.5), v faces at (i + 0.5, j), cell centres at (i + 0.5, j + 0.5).
  let gu = pos - vec2f(0.0, 0.5); let bu = vec2i(floor(gu)); let tu = gu - floor(gu);
  let gv = pos - vec2f(0.5, 0.0); let bv = vec2i(floor(gv)); let tv = gv - floor(gv);
  let gc = pos - vec2f(0.5); let bc = vec2i(floor(gc)); let tc = gc - floor(gc);
  for (var dy = 0; dy < 2; dy++) {
    for (var dx = 0; dx < 2; dx++) {
      let o = vec2i(dx, dy);
      var c = bu + o;
      if (c.x >= 0 && c.y >= 0 && c.x < FW && c.y < FH) {
        let w = w2(tu, dx, dy); let k = fi(c) * 9;
        add(k, p.pv.z * w); add(k + 2, w);
      }
      c = bv + o;
      if (c.x >= 0 && c.y >= 0 && c.x < FW && c.y < FH) {
        let w = w2(tv, dx, dy); let k = fi(c) * 9;
        add(k + 1, p.pv.w * w); add(k + 3, w);
      }
      c = bc + o;
      if (c.x >= 0 && c.y >= 0 && c.x < FW && c.y < FH) {
        let w = w2(tc, dx, dy); let k = fi(c) * 9;
        add(k + 4, w); add(k + 5, w * vals.x); add(k + 6, w * vals.y); add(k + 7, w * vals.z); add(k + 8, w * vals.w);
      }
    }
  }
}`;

  // ------------------------------------------------------------ grid passes

  // Normalise the face velocities, classify the cells, keep the cell sums; clears the
  // accumulators for the next step on the way.
  const gridPrep = params + machines + rhoCode + /* wgsl */`
@group(0) @binding(1) var<storage, read_write> acc: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read> obstacle: array<f32>;
@group(0) @binding(3) var<storage, read_write> velOld: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> cells: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> sums: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> types0: array<f32>;
@group(0) @binding(7) var<storage, read> RW: array<u32>;
@group(0) @binding(8) var<storage, read_write> velNew: array<vec4f>;
fn take(k: i32, live: bool) -> f32 { if (!live) { return 0.0; } return f32(atomicExchange(&acc[k], 0)) / SC; }
// Runs on the whole grid (cells/types/sums stay valid everywhere); above the row limit there are
// no particles, so the accumulators are already zero and the velocity is cleared (spray, render).
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (c.x > P.grid.x || c.y > P.grid.y) { return; }
  let i = fi(c); let k = i * 9;
  let rows = i32(RW[32]);
  let live = c.y <= rows + 2;
  if (c.y > rows) { velNew[i] = vec4f(0.0); }
  let a0 = take(k, live); let a1 = take(k + 1, live); let a2 = take(k + 2, live); let a3 = take(k + 3, live);
  let dens = take(k + 4, live); let sT = take(k + 5, live); let sR = take(k + 6, live); let sV = take(k + 7, live); let rest = take(k + 8, live);
  velOld[i] = vec2f(select(0.0, a0 / a2, a2 > 1e-3), select(0.0, a1 / a3, a3 > 1e-3));
  sums[i] = vec4f(dens, sT, sR, sV);
  if (!inGrid(c)) { cells[i] = vec4f(2.0, 0.0, rest, 0.0); return; }
  let cf = vec2f(c) + 0.5;
  var type_ = 0.0;
  var sv = vec2f(0.0);
  if (cf.x < P.wallX) { type_ = 2.0; sv.x = P.wallVel; }
  else if (obstacle[ci(c)] > 0.5) { type_ = 2.0; }
  else {
    let m = machineSDF(cf);
    if (m.d < 0.0) { type_ = 2.0; sv = m.vel; }
    else if (dens > P.fluidThr && sV > 1.2 * dens) { type_ = 2.0; }   // solidified lava
    else if (dens > P.fluidThr) { type_ = fluidCode(sR / dens); }
  }
  cells[i] = vec4f(type_, sv.x, rest, sv.y);
  types0[ci(c)] = type_;
}`;

  const gridCommon = /* wgsl */`
fn cellAt(c: vec2i) -> vec4f {
  if (!inGrid(c)) { return vec4f(2.0, 0.0, 0.0, 0.0); }
  return cells[fi(c)];
}
fn isSolid(C: vec4f) -> bool { return C.x > 1.5; }
fn isFluid(C: vec4f) -> bool { return C.x > 0.5 && C.x < 1.5; }
`;

  // One Jacobi iteration of the implicit viscosity (see viscosityFS).
  const viscosity = params + /* wgsl */`
@group(0) @binding(1) var<storage, read> vel0: array<vec2f>;
@group(0) @binding(2) var<storage, read> velK: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> outV: array<vec2f>;
@group(0) @binding(4) var<storage, read> cells: array<vec4f>;
@group(0) @binding(5) var<storage, read> sums: array<vec4f>;
fn typeAt(c: vec2i) -> f32 { if (!inGrid(c)) { return 2.0; } return cells[fi(c)].x; }
fn viscAt(c: vec2i) -> f32 {
  if (!inGrid(c)) { return 0.0; }
  let a = sums[fi(c)];
  return select(0.0, min(a.w / a.x, 1.0), a.x > 1e-3);
}
fn fluidT(t: f32) -> bool { return t > 0.5 && t < 1.5; }
fn comp(v: vec2f, k: i32) -> f32 { return select(v.y, v.x, k == 0); }
fn solve(c: vec2i, k: i32) -> f32 {
  let dn = select(vec2i(0, 1), vec2i(1, 0), k == 0);
  let u0 = comp(vel0[fi(c)], k);
  let tA = typeAt(c - dn); let tB = typeAt(c);
  if (tA > 1.5 || tB > 1.5 || !(fluidT(tA) || fluidT(tB))) { return u0; }
  let a = P.viscA * 0.5 * (viscAt(c - dn) + viscAt(c));
  if (a < 1e-4) { return u0; }
  let self_ = comp(velK[fi(c)], k);
  var sum = 0.0;
  var d = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
  for (var j = 0; j < 4; j++) {
    let n = c + d[j];
    let ta = typeAt(n - dn); let tb = typeAt(n);
    if (ta > 1.5 || tb > 1.5) { continue; }
    sum += select(self_, comp(velK[fi(n)], k), fluidT(ta) || fluidT(tb));
  }
  return (u0 + a * sum) / (1.0 + 4.0 * a);
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (c.x > P.grid.x || c.y > P.grid.y) { return; }
  outV[fi(c)] = vec2f(solve(c, 0), solve(c, 1));
}`;

  const divergence = params + /* wgsl */`
@group(0) @binding(1) var<storage, read> vel: array<vec2f>;
@group(0) @binding(2) var<storage, read> cells: array<vec4f>;
@group(0) @binding(3) var<storage, read> sums: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> div: array<f32>;
${gridCommon}
fn faceU(c: vec2i) -> f32 {
  let L = cellAt(c - vec2i(1, 0)); let R = cellAt(c);
  if (isSolid(L)) { return L.y; }
  if (isSolid(R)) { return R.y; }
  return vel[fi(c)].x;
}
fn faceV(c: vec2i) -> f32 {
  let B = cellAt(c - vec2i(0, 1)); let T = cellAt(c);
  if (isSolid(B)) { return B.w; }
  if (isSolid(T)) { return T.w; }
  return vel[fi(c)].y;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (!inGrid(c)) { return; }
  let C = cellAt(c);
  if (!isFluid(C)) { div[ci(c)] = 0.0; return; }
  var d = faceU(c + vec2i(1, 0)) - faceU(c) + faceV(c + vec2i(0, 1)) - faceV(c);
  // Gently push overly dense regions apart so volume does not drift away over time.
  let dens = sums[fi(c)].x;
  if (dens > P.rest) { d -= P.driftK * min(dens - P.rest, P.driftCap); }
  div[ci(c)] = d;
}`;

  // ------------------------------------------------------------ multigrid pressure
  // As in shaders.js; red-black Gauss-Seidel runs in place (each colour only reads the other).
  const mgCommon = /* wgsl */`
struct Lv { size: vec2i, cSize: vec2i, h2: f32, rhsScale: f32, omega: f32, parity: u32, level: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> L: Lv;
@group(0) @binding(1) var<storage, read> types: array<f32>;
@group(0) @binding(7) var<storage, read> RW: array<u32>;   // rows of this level at 32 + level
fn idx(c: vec2i) -> i32 { return c.y * L.size.x + c.x; }
fn typeAt(c: vec2i) -> f32 {
  if (c.x < 0 || c.y < 0 || c.x >= L.size.x || c.y >= L.size.y) { return 2.0; }
  if (c.y >= i32(RW[32u + L.level])) { return 0.0; }   // above the water: air (not computed)
  return types[idx(c)];
}
fn fluidT(t: f32) -> bool { return t > 0.5 && t < 1.5; }
// (sum of beta * neighbour p, sum of beta) with beta = 1 / face density: fluid-fluid faces
// average both densities, air faces (p = 0) use the cell's own, solid faces drop out.
fn neighbours(c: vec2i, tc: f32) -> vec2f {
  var a = vec2f(0.0);
  let rc = codeRho(tc);
  var d = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
  for (var k = 0; k < 4; k++) {
    let t = typeAt(c + d[k]);
    if (t > 1.5) { continue; }
    if (t > 0.5) {
      let b = 2.0 / (rc + codeRho(t));
      a += vec2f(b * p[idx(c + d[k])], b);
    } else { a.y += 1.0 / rc; }
  }
  return a;
}
`;

  const mgSmooth = /* wgsl */`
@group(0) @binding(2) var<storage, read_write> p: array<f32>;
@group(0) @binding(3) var<storage, read> rhs: array<f32>;
${rhoCode}${mgCommon}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (c.x >= L.size.x || c.y >= L.size.y) { return; }
  let i = idx(c);
  let tc = typeAt(c);
  if (!fluidT(tc)) { p[i] = 0.0; return; }
  if (u32((c.x + c.y) & 1) != L.parity) { return; }
  let nb = neighbours(c, tc);
  if (nb.y == 0.0) { p[i] = 0.0; return; }
  let pGS = (nb.x - L.h2 * L.rhsScale * rhs[i]) / nb.y;
  p[i] = mix(p[i], pGS, L.omega);
}`;

  // Fine residual averaged onto the coarse level + coarse types; clears the coarse pressure.
  const mgRestrict = /* wgsl */`
@group(0) @binding(2) var<storage, read> p: array<f32>;
@group(0) @binding(3) var<storage, read> rhs: array<f32>;
@group(0) @binding(4) var<storage, read_write> cRhs: array<f32>;
@group(0) @binding(5) var<storage, read_write> cTypes: array<f32>;
@group(0) @binding(6) var<storage, read_write> cP: array<f32>;
${rhoCode}${mgCommon}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (c.x >= L.cSize.x || c.y >= L.cSize.y) { return; }
  var r = 0.0;
  var air = 0; var fluid = 0; var code = 0.0;
  for (var k = 0; k < 4; k++) {
    let f = c * 2 + vec2i(k & 1, k >> 1u);
    let t = typeAt(f);
    if (t < 0.5) { air++; } else if (t < 1.5) { fluid++; code += t; }
    if (fluidT(t)) {
      let nb = neighbours(f, t);
      r += L.rhsScale * rhs[idx(f)] - (nb.x - nb.y * p[idx(f)]) / L.h2;
    }
  }
  let ci = c.y * L.cSize.x + c.x;
  cRhs[ci] = 0.25 * r;
  cTypes[ci] = select(select(2.0, code / f32(max(fluid, 1)), fluid > 0), 0.0, air > 0);
  cP[ci] = 0.0;
}`;

  const mgProlong = /* wgsl */`
@group(0) @binding(2) var<storage, read_write> p: array<f32>;
@group(0) @binding(3) var<storage, read> cP: array<f32>;
${mgCommon.replace(/fn neighbours[\s\S]*$/, '')}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (c.x >= L.size.x || c.y >= L.size.y || !fluidT(typeAt(c))) { return; }
  let gg = (vec2f(c) + 0.5) * 0.5 - 0.5;
  let f = floor(gg); let t = gg - f; let i0 = vec2i(f);
  var e = 0.0;
  for (var dy = 0; dy < 2; dy++) {
    for (var dx = 0; dx < 2; dx++) {
      let ii = clamp(i0 + vec2i(dx, dy), vec2i(0), L.cSize - 1);
      e += select(1.0 - t.x, t.x, dx == 1) * select(1.0 - t.y, t.y, dy == 1) * cP[ii.y * L.cSize.x + ii.x];
    }
  }
  p[idx(c)] += e;
}`;

  // Subtract the pressure gradient; solid velocities; valid faces.
  const project = params + /* wgsl */`
@group(0) @binding(1) var<storage, read> vel: array<vec2f>;
@group(0) @binding(2) var<storage, read> cells: array<vec4f>;
@group(0) @binding(3) var<storage, read> pr: array<f32>;
@group(0) @binding(4) var<storage, read_write> velNew: array<vec4f>;
${gridCommon}
${rhoCode}
fn pAt(c: vec2i) -> f32 { if (!inGrid(c)) { return 0.0; } return pr[ci(c)]; }
// 1 / density at the face between two non-solid cells (air side counts as the fluid's).
fn faceBeta(A: vec4f, B: vec4f) -> f32 {
  let ra = select(codeRho(B.x), codeRho(A.x), isFluid(A));
  let rb = select(ra, codeRho(B.x), isFluid(B));
  return 2.0 / (ra + rb);
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (c.x > P.grid.x || c.y > P.grid.y) { return; }
  let gv = vel[fi(c)];
  let Lc = cellAt(c - vec2i(1, 0)); let Bc = cellAt(c - vec2i(0, 1)); let C = cellAt(c);
  var u = gv.x; var validU = 0.0;
  if (isSolid(Lc) || isSolid(C)) {
    u = select(C.y, Lc.y, isSolid(Lc));
    validU = select(0.0, 1.0, isFluid(Lc) || isFluid(C));
  } else if (isFluid(Lc) || isFluid(C)) {
    u -= P.dt * faceBeta(Lc, C) * (pAt(c) - pAt(c - vec2i(1, 0)));
    validU = 1.0;
  }
  var v = gv.y; var validV = 0.0;
  if (isSolid(Bc) || isSolid(C)) {
    v = select(C.w, Bc.w, isSolid(Bc));
    validV = select(0.0, 1.0, isFluid(Bc) || isFluid(C));
  } else if (isFluid(Bc) || isFluid(C)) {
    v -= P.dt * faceBeta(Bc, C) * (pAt(c) - pAt(c - vec2i(0, 1)));
    validV = 1.0;
  }
  velNew[fi(c)] = vec4f(u, v, validU, validV);
}`;

  // ------------------------------------------------------------ particles

  const particleBindings = /* wgsl */`
@group(0) @binding(1) var<storage, read> src: array<Particle>;
@group(0) @binding(2) var<storage, read_write> dst: array<Particle>;
@group(0) @binding(3) var<storage, read_write> st: State;
`;

  // Grid -> particle, heat, gravity, buoyancy, forces, advection, collisions, drains (see
  // particleUpdateFS). Survivors are appended to dst.
  const update = params + hash + materials + machines + particleBindings + state + /* wgsl */`
@group(0) @binding(4) var<storage, read> velNew: array<vec4f>;
@group(0) @binding(5) var<storage, read> velOld: array<vec2f>;
@group(0) @binding(6) var<storage, read> sums: array<vec4f>;
@group(0) @binding(7) var<storage, read> cells: array<vec4f>;
@group(0) @binding(8) var<storage, read> obstacle: array<f32>;
fn bw(t: vec2f, dx: i32, dy: i32) -> f32 { return select(1.0 - t.x, t.x, dx == 1) * select(1.0 - t.y, t.y, dy == 1); }
fn cellC(c: vec2i) -> vec2i { return clamp(c, vec2i(0), P.grid - 1); }
fn accAt(p: vec2f) -> vec4f {
  let g = p - 0.5; let f = floor(g); let t = g - f; let i0 = vec2i(f);
  var a = vec4f(0.0);
  for (var dy = 0; dy < 2; dy++) { for (var dx = 0; dx < 2; dx++) {
    a += bw(t, dx, dy) * sums[fi(cellC(i0 + vec2i(dx, dy)))];
  } }
  return a;
}
fn restAt(p: vec2f) -> f32 {
  let g = p - 0.5; let f = floor(g); let t = g - f; let i0 = vec2i(f);
  var a = 0.0;
  for (var dy = 0; dy < 2; dy++) { for (var dx = 0; dx < 2; dx++) {
    a += bw(t, dx, dy) * cells[fi(cellC(i0 + vec2i(dx, dy)))].z;
  } }
  return a;
}
fn obsAt(p: vec2f) -> f32 {   // bilinear, clamped (as the linear-filtered texture)
  let g = p - 0.5; let f = floor(g); let t = g - f; let i0 = vec2i(f);
  var a = 0.0;
  for (var dy = 0; dy < 2; dy++) { for (var dx = 0; dx < 2; dx++) {
    a += bw(t, dx, dy) * obstacle[ci(cellC(i0 + vec2i(dx, dy)))];
  } }
  return a;
}
fn exBil(e0: array<f32, 9>, g: vec2f) -> f32 {
  var e = e0;   // runtime indexing needs a variable
  let f = floor(g); let t = g - f;
  let i = i32(f.x); let j = i32(f.y);
  return mix(mix(e[j * 3 + i], e[j * 3 + i + 1], t.x), mix(e[j * 3 + i + 3], e[j * 3 + i + 4], t.x), t.y);
}
fn excessGrad(p: vec2f) -> vec2f {
  let b = vec2i(floor(p)) - 1;
  var e: array<f32, 9>;
  for (var j = 0; j < 3; j++) { for (var i = 0; i < 3; i++) {
    e[j * 3 + i] = max(sums[fi(cellC(b + vec2i(i, j)))].x - P.rest, 0.0);
  } }
  let g = p - 0.5 - vec2f(b);
  return vec2f(exBil(e, g + vec2f(0.5, 0.0)) - exBil(e, g - vec2f(0.5, 0.0)),
               exBil(e, g + vec2f(0.0, 0.5)) - exBil(e, g - vec2f(0.0, 0.5)));
}
// Validity-weighted bilinear face sample: (weight sum, sum of new, sum of new - old).
fn sampleFace(gp: vec2f, k: i32) -> vec3f {
  let size = P.grid + 1;
  let f = floor(gp); let t = gp - f; let i0 = vec2i(f);
  var a = vec3f(0.0);
  for (var dy = 0; dy < 2; dy++) { for (var dx = 0; dx < 2; dx++) {
    let ii = clamp(i0 + vec2i(dx, dy), vec2i(0), size - 1);
    let n = velNew[fi(ii)]; let ov = velOld[fi(ii)];
    let nv = select(n.y, n.x, k == 0); let oldv = select(ov.y, ov.x, k == 0);
    let w = bw(t, dx, dy) * select(n.w, n.z, k == 0);
    a += vec3f(w, w * nv, w * (nv - oldv));
  } }
  return a;
}
fn supported(q: vec2f) -> bool { return q.y < 0.6 || obsAt(q) > 0.5 || restAt(q) > 0.6 * P.rest; }
fn drained(p: vec2f) -> bool {
  for (var i = 0u; i < min(P.drainCount, 4u); i++) {
    if (length(p - P.drains[i].xy) < P.drains[i].z) { return true; }
  }
  return false;
}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= atomicLoad(&st.count)) { return; }
  let Pt = src[g.x];
  let pos = Pt.pv.xy;
  var vel = Pt.pv.zw;
  let A = Pt.at;
  let mat = i32(A.x + 0.5);
  var T = A.y;
  var frozen = A.z;
  let dt = P.dt;

  // Heat: towards the local mix, to the air at the surface, from heaters.
  let acc = accAt(pos);
  let dens = acc.x;
  if (dens > 0.05) {
    let rate = select(select(2.5, 1.0, mat == 4), 0.5, mat == 3);
    T += (acc.y * 100.0 / dens - T) * (1.0 - exp(-rate * dt));
  }
  let air = 1.0 - smoothstep(0.3 * P.rest, 0.8 * P.rest, dens);
  T += (20.0 - T) * (1.0 - exp(-select(0.03, 0.25, mat == 3) * air * dt));
  for (var i = 0u; i < min(P.heaterCount, 4u); i++) {
    let H = P.heaters[i];
    let d = length(pos - H.xy);
    if (d < H.z) { T += (H.w - T) * (1.0 - exp(-3.0 * dt * (1.0 - d / H.z))); }
  }
  if (mat == 0) {
    T = min(T, 130.0);
    let h = g.x * 2654435761u + P.seed * 2246822519u;
    if (T > 100.0 && rand(h) < (T - 100.0) * 0.08 * dt) { return; }   // boiled away (steam)
  }
  if (mat == 3) {
    if (frozen < 0.5 && T < 500.0) { frozen = 1.0; }
    else if (frozen > 0.5 && T > 750.0) { frozen = 0.0; }
  }
  if (frozen > 0.5) {
    // Gone once its cell has become rock in the obstacle mask (see solidify).
    if (drained(pos) || obsAt(pos) > 0.5) { return; }
    emit(Particle(vec4f(pos, 0.0, 0.0), vec4f(A.x, T, 1.0, 0.0)));
    return;
  }

  var flip = P.flip * (1.0 - 0.9 * min(viscEff(mat, T, 0.0), 1.0));
  if (mat == 4) { flip = min(flip, 0.6); }
  let su = sampleFace(pos - vec2f(0.0, 0.5), 0);
  let sv = sampleFace(pos - vec2f(0.5, 0.0), 1);
  if (su.x > 1e-4) { vel.x = mix(su.y / su.x, vel.x + su.z / su.x, flip); }
  if (sv.x > 1e-4) { vel.y = mix(sv.y / sv.x, vel.y + sv.z / sv.x, flip); }

  var resting = false;
  if (mat == 4 && supported(pos + vec2f(0.0, -0.8)) && supported(pos + vec2f(-1.3, -0.9)) && supported(pos + vec2f(1.3, -0.9))) {
    let stick = 0.5 * P.cpm; let sp = length(vel);
    resting = sp < stick;
    vel = select(vel * (1.0 - stick / max(sp, 1e-6)), vec2f(0.0), resting);
  }
  if (!resting) {
    vel.y -= P.gravity * dt;
    if (dens > 0.5 * P.rest) {
      let rp = rhoEff(mat, T);
      vel.y += ${BUOY_SUB} * clamp(P.gravity * (acc.z / dens - rp) / rp, -P.gravity, P.gravity) * dt;
    }
  }
  vel = pumpForce(pos, vel, dt);

  if (P.mouse.w > 0.5) {
    let d = length(pos - P.mouse.xy);
    if (d < P.mouse.z) {
      let f = 1.0 - d / P.mouse.z;
      vel = mix(vel, P.mouseVel, 1.0 - exp(-P.mouseRate * dt * f * f));
    }
  }
  let sp = length(vel);
  if (sp > P.maxSpeed) { vel *= P.maxSpeed / sp; }

  var np = pos + vel * dt;
  var shift = -excessGrad(np) * P.separation;
  let sl = length(shift);
  if (sl > 0.2) { shift *= 0.2 / sl; }
  np += shift;

  // Impact speed (cells/s) taken away by walls and obstacles this step; kept in at.w so the
  // spray pass can throw up a splash where water slams into a quay or dam.
  var hit = 0.0;
  // Obstacles: step out along the gradient of the smooth obstacle field.
  if (obsAt(np) > 0.5) {
    var freed = false;
    for (var k = 0; k < 6; k++) {
      let gr = vec2f(obsAt(np + vec2f(0.5, 0.0)) - obsAt(np - vec2f(0.5, 0.0)),
                     obsAt(np + vec2f(0.0, 0.5)) - obsAt(np - vec2f(0.0, 0.5)));
      if (length(gr) < 1e-4) { break; }
      let n = -normalize(gr);
      np += n * 0.25;
      let vn = dot(vel, n);
      if (vn < 0.0) { vel -= vn * n; hit = max(hit, -vn); }
      if (obsAt(np) <= 0.5) { vel *= 0.98; freed = true; break; }
    }
    if (!freed) {
      if (obsAt(pos) <= 0.5) { np = pos; vel *= 0.5; }
      else {
        for (var ring = 1; ring <= 10 && !freed; ring++) {
          for (var a = 0; a < 8; a++) {
            let ang = f32(a) * 0.7853982;
            let q = np + vec2f(cos(ang), sin(ang)) * f32(ring) * 0.75;
            if (obsAt(q) <= 0.4) { np = q; vel = vec2f(0.0); freed = true; break; }
          }
        }
      }
    }
  }

  // Machines: push out along the SDF normal, take on the machine's velocity component.
  let ms = machineSDF(np);
  if (ms.d < 0.3) {
    let e = 0.25;
    var n = vec2f(machineSDF(np + vec2f(e, 0.0)).d - machineSDF(np - vec2f(e, 0.0)).d,
                  machineSDF(np + vec2f(0.0, e)).d - machineSDF(np - vec2f(0.0, e)).d);
    n = select(vec2f(0.0, 1.0), normalize(n), length(n) > 1e-5);
    np += n * (0.3 - ms.d);
    let vn = dot(vel - ms.vel, n);
    if (vn < 0.0) { vel -= vn * n; }
  }

  // Domain walls; the left wall doubles as the wave paddle.
  let r = 0.3;
  let G = vec2f(P.grid);
  let left = max(P.wallX, 0.0) + r;
  if (np.x < left) { np.x = left; vel.x = max(vel.x, P.wallVel); }
  if (np.x > G.x - r) { np.x = G.x - r; hit = max(hit, vel.x); vel.x = min(vel.x, 0.0); }
  if (np.y < r) { np.y = r; hit = max(hit, -vel.y); vel.y = max(vel.y, 0.0); }
  if (np.y > G.y - r) { np.y = G.y - r; vel.y = min(vel.y, 0.0); }

  if (drained(np)) { return; }
  emit(Particle(vec4f(np, vel), vec4f(A.x, T, 0.0, hit)));
}`;

  // Faucets: thread k makes particle k of this step's spawns.
  // spawnA = (first, n, material, 0), B = (x, y, dirX, dirY), C = (width, layer, speed, T).
  const spawn = params + hash + particleBindings + state + /* wgsl */`
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= P.spawnTotal) { return; }
  let k = f32(g.x);
  for (var i = 0u; i < min(P.spawnCount, 4u); i++) {
    let SA = P.spawnA[i]; let SB = P.spawnB[i]; let SC_ = P.spawnC[i];
    if (k < SA.x || k >= SA.x + SA.y) { continue; }
    let h = g.x * 3u + P.seed * 2654435761u + i * 40503u;
    let perp = vec2f(-SB.w, SB.z);
    let sp = SB.xy + perp * (rand(h) - 0.5) * SC_.x + SB.zw * rand(h + 1u) * SC_.y;
    emit(Particle(vec4f(sp, SB.zw * SC_.z), vec4f(SA.z, SC_.w, 0.0, 0.0)));
    return;
  }
}`;

  // After update + spawn: the appended count becomes the live count; dispatch/draw args.
  const finish = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> s: array<u32>;
@group(0) @binding(1) var<uniform> cap: vec4u;   // x = capacity, y = 1: take 'next' (after an update), 0: clamp 'count' (after a fill)
@group(0) @binding(2) var<storage, read_write> a: array<u32>;   // dispatch args (0..2), draw args (4..7)
@compute @workgroup_size(1) fn main() {
  var n = s[0];
  if (cap.y == 1u) {
    n = s[1];
    s[6] = s[2]; s[7] = s[3]; s[8] = s[4]; s[9] = s[5];
    s[1] = 0u; s[2] = 0u; s[3] = 0u; s[4] = 0u; s[5] = 0u;
  }
  if (n > cap.x) { n = cap.x; s[9] = 1u; }
  s[0] = n;
  a[0] = (n + 63u) / 64u; a[1] = 1u; a[2] = 1u;
  a[4] = 6u; a[5] = n; a[6] = 0u; a[7] = 0u;
}`;

  // Row limit (as WebGL rowLimit, but on the GPU): rows that can hold water this step = highest
  // particle + margin (particles move at most 3 cells per step). Writes the indirect dispatch
  // args per multigrid level (x, y, 1 at level * 4, covering (w + 1) x (rows + 1)) and the rows
  // (32 + level); resets the highest-particle counter for this step's update.
  const rows = /* wgsl */`
struct RowsU { levels: u32, margin: u32, force: u32, ny: u32, size: array<vec4u, 6> }
@group(0) @binding(0) var<uniform> R: RowsU;
@group(0) @binding(1) var<storage, read_write> s: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<u32>;
@compute @workgroup_size(1) fn main() {
  var rows = R.ny;
  if (R.force == 0u) { rows = clamp(s[10] + R.margin, min(8u, R.ny), R.ny); }
  s[10] = 0u;
  for (var l = 0u; l < R.levels; l++) {
    if (l > 0u) { rows = min(R.size[l].y, (rows + 1u) / 2u + 1u); }
    o[32u + l] = rows;
    o[l * 4u] = (R.size[l].x + 8u) / 8u; o[l * 4u + 1u] = (rows + 8u) / 8u; o[l * 4u + 2u] = 1u;
  }
}`;

  // Block of particles on a half-cell lattice, appended to the live buffer.
  const fill = /* wgsl */`
struct Fill { rect: vec4f, grid: vec2i, cols: u32, rows: u32, mat: f32, temp: f32, circle: u32, seed: u32, densLimit: f32, cap: u32, pad: vec2u }
struct Particle { pv: vec4f, at: vec4f }
@group(0) @binding(0) var<uniform> F: Fill;
@group(0) @binding(1) var<storage, read_write> parts: array<Particle>;
@group(0) @binding(2) var<storage, read_write> st: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> obstacle: array<f32>;
@group(0) @binding(4) var<storage, read> sums: array<vec4f>;
${hash}
fn obsAt(p: vec2f) -> f32 {
  let g = p - 0.5; let f = floor(g); let t = g - f; let i0 = vec2i(f);
  var a = 0.0;
  for (var dy = 0; dy < 2; dy++) { for (var dx = 0; dx < 2; dx++) {
    let c = clamp(i0 + vec2i(dx, dy), vec2i(0), F.grid - 1);
    a += select(1.0 - t.x, t.x, dx == 1) * select(1.0 - t.y, t.y, dy == 1) * obstacle[c.y * F.grid.x + c.x];
  } }
  return a;
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= F.cols * F.rows) { return; }
  let col = g.x % F.cols; let row = g.x / F.cols;
  let h = g.x * 2u + F.seed * 7919u;
  let jit = (vec2f(rand(h), rand(h + 1u)) - 0.5) * 0.2;
  let pos = F.rect.xy + (vec2f(f32(col), f32(row)) + 0.5) * 0.5 + jit;
  var ok = obsAt(pos) < 0.3;
  if (F.circle == 1u) { ok = ok && length(pos - (F.rect.xy + F.rect.zw) * 0.5) < (F.rect.z - F.rect.x) * 0.5; }
  if (F.densLimit > 0.0) {
    let c = clamp(vec2i(pos), vec2i(0), F.grid - 1);
    ok = ok && sums[c.y * (F.grid.x + 1) + c.x].x < F.densLimit;
  }
  if (!ok) { return; }
  let i = atomicAdd(&st[0], 1u);
  if (i < F.cap) { parts[i] = Particle(vec4f(pos, 0.0, 0.0), vec4f(F.mat, F.temp, 0.0, 0.0)); }
}`;

  // Cells mostly holding solidified lava join the obstacle mask (in place).
  const solidify = params + /* wgsl */`
@group(0) @binding(1) var<storage, read_write> obstacle: array<f32>;
@group(0) @binding(2) var<storage, read> sums: array<vec4f>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (!inGrid(c)) { return; }
  let a = sums[fi(c)];
  if (a.x > 0.6 * P.rest && a.w > 1.2 * a.x) { obstacle[ci(c)] = 1.0; }
}`;

  // Move the water to another grid size: new slot n takes old slot n / keep, scaled.
  const rescale = /* wgsl */`
struct R { keep: f32, scale: f32, cap: u32, pad: u32 }
struct Particle { pv: vec4f, at: vec4f }
@group(0) @binding(0) var<uniform> U: R;
@group(0) @binding(1) var<storage, read> old: array<Particle>;
@group(0) @binding(2) var<storage, read> oldState: array<u32>;
@group(0) @binding(3) var<storage, read_write> parts: array<Particle>;
@group(0) @binding(4) var<storage, read_write> st: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = min(u32(f32(oldState[0]) * U.keep), U.cap);
  if (g.x == 0u) { st[0] = n; }
  if (g.x >= n) { return; }
  let s = min(u32(f32(g.x) / U.keep), oldState[0] - 1u);
  let p = old[s];
  parts[g.x] = Particle(vec4f(p.pv.xy * U.scale, p.pv.zw * U.scale), p.at);
}`;

  // Spray, foam, bubbles and steam (port of diffuseUpdateFS), once per frame after the steps.
  // diff: two vec4 per slot, A = (x, y, vx, vy), B = (life, type 0 spray / 1 foam / 2 bubble / 3 steam, 0, 0).
  // Free slots (life <= 0) sample a random fluid particle and may emit from it.
  const diffuse = params + hash + machines + /* wgsl */`
struct D { dt: f32, emit: f32, speedMin: f32, speedMax: f32, buoyancy: f32, seed: u32, count: u32, pad: u32 }
@group(0) @binding(1) var<storage, read_write> diff: array<vec4f>;
@group(0) @binding(2) var<storage, read> parts: array<Particle>;
@group(0) @binding(3) var<storage, read> st: array<u32>;
@group(0) @binding(4) var<storage, read> velNew: array<vec4f>;
@group(0) @binding(5) var<storage, read> sums: array<vec4f>;
@group(0) @binding(6) var<storage, read> obstacle: array<f32>;
@group(0) @binding(7) var<uniform> D_: D;
fn bw(t: vec2f, dx: i32, dy: i32) -> f32 { return select(1.0 - t.x, t.x, dx == 1) * select(1.0 - t.y, t.y, dy == 1); }
fn densAt(p: vec2f) -> f32 {
  let g = p - 0.5; let f = floor(g); let t = g - f; let i0 = vec2i(f);
  var a = 0.0;
  for (var dy = 0; dy < 2; dy++) { for (var dx = 0; dx < 2; dx++) {
    a += bw(t, dx, dy) * sums[fi(clamp(i0 + vec2i(dx, dy), vec2i(0), P.grid - 1))].x;
  } }
  return a;
}
fn obsAt(p: vec2f) -> f32 {
  let g = p - 0.5; let f = floor(g); let t = g - f; let i0 = vec2i(f);
  var a = 0.0;
  for (var dy = 0; dy < 2; dy++) { for (var dx = 0; dx < 2; dx++) {
    a += bw(t, dx, dy) * obstacle[ci(clamp(i0 + vec2i(dx, dy), vec2i(0), P.grid - 1))];
  } }
  return a;
}
fn faceAt(gp: vec2f, k: i32) -> f32 {
  let f = floor(gp); let t = gp - f; let i0 = vec2i(f);
  var a = 0.0;
  for (var dy = 0; dy < 2; dy++) { for (var dx = 0; dx < 2; dx++) {
    let n = velNew[fi(clamp(i0 + vec2i(dx, dy), vec2i(0), P.grid))];
    a += bw(t, dx, dy) * select(n.y, n.x, k == 0);
  } }
  return a;
}
fn velAt(p: vec2f) -> vec2f { return vec2f(faceAt(p - vec2f(0.0, 0.5), 0), faceAt(p - vec2f(0.5, 0.0), 1)); }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let s = g.x;
  if (s >= D_.count) { return; }
  let A = diff[2u * s];
  var life = diff[2u * s + 1u].x;
  let Btype = diff[2u * s + 1u].y;
  let dt = D_.dt; let rest = P.rest; let buoy = D_.buoyancy;

  if (life <= 0.0) {
    let n = st[0];
    if (n == 0u || D_.emit <= 0.0) { return; }
    let h = hashU(s * 747796405u + D_.seed * 2891336453u);
    let Pt = parts[h % n];
    if (Pt.at.x > 0.5) { return; }   // water only
    let jit = vec2f(rand(h + 2u), rand(h + 3u)) - 0.5;
    if (Pt.at.y > 92.0 && (s & 7u) == 0u && rand(h + 5u) < 0.25) {   // steam from near-boiling water
      diff[2u * s] = vec4f(Pt.pv.xy + jit, jit.x * buoy, buoy);
      diff[2u * s + 1u] = vec4f(0.8 + 1.2 * rand(h + 4u), 3.0, 0.0, 0.0);
      return;
    }
    let sp = length(Pt.pv.zw);
    let kin = smoothstep(D_.speedMin, D_.speedMax, sp);
    let surf = 1.0 - smoothstep(0.4 * rest, 0.9 * rest, densAt(Pt.pv.xy));
    // Splash: water that just slammed into a wall or obstacle shoots up along it.
    let hit = Pt.at.w;
    let imp = smoothstep(0.8 * D_.speedMin, 0.9 * D_.speedMax, hit) * (0.3 + 0.7 * surf);
    if (imp > 0.0 && rand(h + 6u) < min(1.0, 25.0 * D_.emit) * imp) {
      let p = Pt.pv.xy;
      let gr = vec2f(obsAt(p + vec2f(1.0, 0.0)) - obsAt(p - vec2f(1.0, 0.0)),
                     obsAt(p + vec2f(0.0, 1.0)) - obsAt(p - vec2f(0.0, 1.0)));
      var n = select(vec2f(-1.0, 0.0), -normalize(gr), length(gr) > 1e-3);
      if (p.x < f32(P.grid.x) - 2.0 && length(gr) <= 1e-3) { n = vec2f(0.0, 1.0); }
      let up = vec2f(0.0, 1.0);
      let v = Pt.pv.zw + n * hit * (0.25 + 0.3 * rand(h + 7u)) + up * hit * (0.5 + 0.6 * rand(h + 8u)) + jit * hit * 0.35;
      diff[2u * s] = vec4f(p + n * 0.8 + jit * 0.6, v);
      diff[2u * s + 1u] = vec4f(0.8 + 1.6 * rand(h + 4u), 0.0, 0.0, 0.0);
      return;
    }
    if (rand(h + 1u) < D_.emit * kin * (0.2 + 0.8 * surf)) {
      diff[2u * s] = vec4f(Pt.pv.xy + jit * 0.6, Pt.pv.zw + jit * sp * 0.25);
      diff[2u * s + 1u] = vec4f(1.0 + 2.0 * rand(h + 4u), 0.0, 0.0, 0.0);
    }
    return;
  }

  var pos = A.xy; var vel = A.zw;
  let dens = densAt(pos);
  var type_: f32;
  if (Btype > 2.5) {
    type_ = 3.0;
    vel = mix(vel, vec2f(vel.x * 0.5, 1.5 * buoy), 1.0 - exp(-2.0 * dt));
    life -= dt;
  } else if (dens < 0.25 * rest) {
    type_ = 0.0;
    vel.y -= P.gravity * dt;
    vel *= 1.0 - 0.4 * dt;
    life -= dt;
  } else if (dens > 0.9 * rest && densAt(pos + vec2f(0.0, 1.5)) > 0.6 * rest) {
    type_ = 2.0;
    vel = mix(vel, velAt(pos) + vec2f(0.0, buoy), 1.0 - exp(-6.0 * dt));
    life -= dt * 0.5;
  } else {
    type_ = 1.0;
    vel = velAt(pos);
    life -= dt * 0.6;
  }
  pos += vel * dt;
  let G = vec2f(P.grid);
  if (pos.x < P.wallX || pos.x > G.x || pos.y < 0.0 || pos.y > G.y || obsAt(pos) > 0.5 || machineSDF(pos).d < 0.0) { life = 0.0; }
  diff[2u * s] = vec4f(pos, vel);
  diff[2u * s + 1u] = vec4f(max(life, 0.0), type_, 0.0, 0.0);
}`;

  return { p2g, gridPrep, viscosity, divergence, mgSmooth, mgRestrict, mgProlong, project, update, spawn, finish, rows, fill, solidify, rescale, diffuse };
})();
