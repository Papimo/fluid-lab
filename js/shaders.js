'use strict';

// GLSL for the GPU FLIP/PIC solver.
//
// Units: positions in grid cells, velocities in cells/s, y points up.
// Staggered (MAC) grid: face textures are (NX+1)x(NY+1); texel (i,j) holds
//   .x = u at (i, j+0.5)   (left face of cell i,j)
//   .y = v at (i+0.5, j)   (bottom face of cell i,j)
//   velNew also .z/.w = validity of u/v (face touches fluid); velOld is RG only.
// Cell data uses the same (NX+1)x(NY+1) size so passes can share MRT targets (the extra
// row/column is unused): cells .x = type (0 air, 1 fluid, 2 solid), .y/.w = solid u/v velocity,
// .z = particle density. Pressure and divergence are single-channel.
// Particle textures (MRT pair): (x, y, vx, vy), x < 0 marks a dead slot; attributes
// (material, temperature in °C, frozen, 0). Materials: 0 water, 1 oil, 2 honey, 3 lava, 4 sand.
// P2G also writes per-cell sums: (density, density * T / 100, density * rho, density * viscosity)
// and the density of resting material (sand, solidified lava) that sand can lie on.
//
// Rows at or above uRowLimit hold no water (only air), so grid passes stop there.

const SHADERS = (() => {
  // Variable-density pressure solve (as sim-wgsl.js): fluid cells carry their density in the
  // type code 1 + 0.1 (rho - 1); faces use 1 / rho. ?rho=0 = old constant-density solve.
  const RHO_SOLVE = typeof location === 'undefined' || !/[?&]rho=0\b/.test(location.search);
  const rhoCode = `
float fluidCode(float rho) { return ${RHO_SOLVE ? '1.0 + 0.1 * (clamp(rho, 0.5, 3.0) - 1.0)' : '1.0'}; }
float codeRho(float t) { return 1.0 + 10.0 * (t - 1.0); }
`;
  const BUOY_SUB = RHO_SOLVE ? '0.3' : '1.0';   // remaining sub-cell buoyancy (mixed cells)
  const header = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;

  const hash = `
uint hashU(uint x) {
  x ^= x >> 16u; x *= 0x7feb352du;
  x ^= x >> 15u; x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
float rand(uint x) { return float(hashU(x)) * (1.0 / 4294967296.0); }
`;

  const gridCommon = `
uniform ivec2 uGrid;
uniform int uRowLimit;
uniform sampler2D uCells;
vec4 cellAt(ivec2 c) {
  if (c.x < 0 || c.y < 0 || c.x >= uGrid.x || c.y >= uGrid.y) return vec4(2.0, 0.0, 0.0, 0.0);
  if (c.y >= uRowLimit) return vec4(0.0);
  return texelFetch(uCells, c, 0);
}
bool isSolid(vec4 C) { return C.x > 1.5; }
bool isFluid(vec4 C) { return C.x > 0.5 && C.x < 1.5; }
`;

  // Moving machines (paddle wheels, gates, sliders) as signed distance fields in cells.
  // A = (type, cx, cy, p0), B = (p1, p2, p3, p4):
  //   wheel  (1): p0 = radius, B = (angle, angular velocity, blades, blade half-thickness)
  //   box    (2): p0 = half width, B = (half height, vx, vy, 0)   (gates and sliders)
  const machines = `
uniform vec4 uMachA[8];
uniform vec4 uMachB[8];
uniform int uMachCount;
float sdBox(vec2 p, vec2 b) { vec2 d = abs(p) - b; return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0); }
float sdSeg(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  return length(pa - ba * h);
}
// Distance to the nearest machine (negative inside) and the machine's surface velocity there.
float machineSDF(vec2 p, out vec2 vel) {
  float best = 1e9;
  vel = vec2(0.0);
  for (int i = 0; i < 8; i++) {
    if (i >= uMachCount) break;
    vec4 A = uMachA[i], B = uMachB[i];
    vec2 q = p - A.yz;
    float d;
    vec2 v;
    if (A.x < 1.5) {
      float R = A.w;
      float lq = length(q);
      if (lq > R + 1.0) {
        d = lq - R;
        v = vec2(0.0);
      } else {
        d = lq - R * 0.22;
        int n = int(B.z);
        for (int k = 0; k < 8; k++) {
          if (k >= n) break;
          float a = B.x + 6.2831853 * float(k) / float(n);
          d = min(d, sdSeg(q, vec2(0.0), vec2(cos(a), sin(a)) * R) - B.w);
        }
        v = B.y * vec2(-q.y, q.x);
      }
    } else {
      d = sdBox(q, vec2(A.w, B.x));
      v = B.yz;
    }
    if (d < best) { best = d; vel = v; }
  }
  return best;
}
`;

  // Pumps: rectangles that drive water along their axis.
  // A = (cx, cy, dirX * speed, dirY * speed), B = (half length, half width, on, 0)
  const pumps = `
uniform vec4 uPumpA[4];
uniform vec4 uPumpB[4];
uniform int uPumpCount;
vec2 pumpForce(vec2 p, vec2 vel, float dt) {
  for (int i = 0; i < 4; i++) {
    if (i >= uPumpCount) break;
    vec4 A = uPumpA[i], B = uPumpB[i];
    if (B.z < 0.5) continue;
    float spd = length(A.zw);
    if (spd < 1e-4) continue;
    vec2 dir = A.zw / spd;
    vec2 q = p - A.xy;
    if (abs(dot(q, dir)) < B.x && abs(dot(q, vec2(-dir.y, dir.x))) < B.y) {
      vel = mix(vel, A.zw, 1.0 - exp(-6.0 * dt));
    }
  }
  return vel;
}
`;

  // Material properties. uVisc = viscosity setting per fluid (water, oil, honey, lava), 0..1.
  const materials = `
uniform vec4 uVisc;
float matRho(int m) { return m == 1 ? 0.8 : m == 2 ? 1.4 : m == 3 ? 2.4 : m == 4 ? 1.9 : 1.0; }
// Density with (exaggerated) thermal expansion: warm water rises, cold water sinks.
float rhoEff(int m, float T) { return matRho(m) * (1.0 - clamp(0.0012 * (T - 20.0), -0.03, 0.25)); }
// Effective viscosity 0..1; lava thickens as it cools; solidified lava = 2 (solid).
float viscEff(int m, float T, float frozen) {
  if (frozen > 0.5) return 2.0;
  if (m == 4) return 0.0;
  float v = uVisc[min(m, 3)];
  v *= v;
  if (m == 3) v = mix(v, 1.0, smoothstep(950.0, 550.0, T));
  return v;
}
// Display colour (rgb) and coverage (a = 0 for water, which gets the water shading).
vec4 matColor(int m, float T, float frozen) {
  if (m == 0) return vec4(0.0);
  if (m == 1) return vec4(0.86, 0.72, 0.20, 1.0);
  if (m == 2) return vec4(0.80, 0.44, 0.05, 1.0);
  if (m == 4) return vec4(0.82, 0.70, 0.46, 1.0);
  float h = frozen > 0.5 ? 0.0 : smoothstep(450.0, 1150.0, T);
  vec3 glow = mix(vec3(0.70, 0.10, 0.02), vec3(1.7, 0.80, 0.18), h);
  return vec4(mix(vec3(0.17, 0.15, 0.14), glow, smoothstep(0.0, 0.2, h)), 1.0);
}
`;

  // ---------------------------------------------------------------- vertex

  const fullscreenVS = header + `
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

  // One point per particle slot, read straight from the particle texture.
  const pointsVS = header + `
uniform sampler2D uParticles;
uniform int uTexWidth;
uniform vec2 uTarget;     // target size in the same units as particle positions (+offset)
uniform vec2 uOffset;
uniform float uPointSize;
flat out vec4 vP;
void main() {
  ivec2 c = ivec2(gl_VertexID % uTexWidth, gl_VertexID / uTexWidth);
  vec4 p = texelFetch(uParticles, c, 0);
  vP = p;
  gl_PointSize = uPointSize;
  if (p.x < 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  gl_Position = vec4((p.xy + uOffset) / uTarget * 2.0 - 1.0, 0.0, 1.0);
}`;

  // Live-particle count per row of the particle texture, into an RGBA8 target of 4 x texH
  // (byte readback works everywhere). Each row is spread over 4 pixels so a pixel never
  // exceeds 128 (< 255); every particle adds exactly 1/255.
  // The other channels count, in the same pass, fast particles (g), very fast ones (b) and
  // boiling water (a): statistics for the sound, at no extra cost.
  const countVS = header + `
uniform sampler2D uParticles;
uniform sampler2D uAttr;
uniform int uTexWidth;
uniform float uRows;
uniform float uFast;
uniform float uSplash;
flat out vec4 vF;
void main() {
  ivec2 c = ivec2(gl_VertexID % uTexWidth, gl_VertexID / uTexWidth);
  vec4 p = texelFetch(uParticles, c, 0);
  gl_PointSize = 1.0;
  if (p.x < 0.0) { vF = vec4(0.0); gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec4 a = texelFetch(uAttr, c, 0);
  float sp = length(p.zw);
  vF = vec4(1.0, sp > uFast ? 1.0 : 0.0, sp > uSplash ? 1.0 : 0.0, a.x < 0.5 && a.y > 95.0 ? 1.0 : 0.0);
  gl_Position = vec4((float(c.x & 3) + 0.5) / 4.0 * 2.0 - 1.0, (float(c.y) + 0.5) / uRows * 2.0 - 1.0, 0.0, 1.0);
}`;

  const countFS = header + `
flat in vec4 vF;
out vec4 o;
void main() { o = vF * (1.0 / 255.0); }`;

  // Highest (and lowest) particle position via MAX blending into a BOUNDS_W x 1 RGBA8 target:
  // (x, y, 1 - x, 1 - y) normalised, so max gives max x/y and 1 - min x/y. Spread over
  // BOUNDS_W pixels (the CPU takes the max of those): one pixel for all particles serialises
  // the blending (~2 ms per count on an iGPU, measured).
  const boundsVS = header + `
uniform sampler2D uParticles;
uniform int uTexWidth;
uniform vec2 uGridSize;
flat out vec2 vPos;
void main() {
  ivec2 c = ivec2(gl_VertexID % uTexWidth, gl_VertexID / uTexWidth);
  vec4 p = texelFetch(uParticles, c, 0);
  gl_PointSize = 1.0;
  vPos = clamp(p.xy / uGridSize, 0.0, 1.0);
  gl_Position = p.x < 0.0 ? vec4(2.0, 2.0, 2.0, 1.0) : vec4((float(c.x & 63) + 0.5) / 32.0 - 1.0, 0.0, 0.0, 1.0);
}`;

  const boundsFS = header + `
flat in vec2 vPos;
out vec4 o;
void main() { o = vec4(vPos, 1.0 - vPos); }`;

  // Move the water to a coarser/finer grid: new slot n takes old slot n / keep (an even
  // subsample when keep < 1), with positions and velocities scaled to the new cell size.
  const rescaleParticlesFS = header + `
uniform sampler2D uOld;
uniform sampler2D uOldAttr;
uniform int uOldTexWidth;
uniform int uOldCount;
uniform int uTexWidth;
uniform float uKeep;
uniform float uScale;
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 oA;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  int n = c.y * uTexWidth + c.x;
  int src = int(float(n) / uKeep);
  o = vec4(-1.0, -1.0, 0.0, 0.0);
  oA = vec4(0.0);
  if (src >= uOldCount) return;
  ivec2 s = ivec2(src % uOldTexWidth, src / uOldTexWidth);
  vec4 P = texelFetch(uOld, s, 0);
  if (P.x >= 0.0) { o = P * uScale; oA = texelFetch(uOldAttr, s, 0); }
}`;

  // Copy a texture with linear filtering (obstacles to a new grid size).
  const blitFS = header + `
uniform sampler2D uSrc;
uniform vec2 uSize;
out vec4 o;
void main() { o = texture(uSrc, gl_FragCoord.xy / uSize); }`;

  // ---------------------------------------------------------------- particle -> grid

  const tent = `
float tent(vec2 d) { d = abs(d); return max(0.0, 1.0 - d.x) * max(0.0, 1.0 - d.y); }
`;

  // P2G points also carry the material values the cell sums need.
  const p2gVS = header + materials + `
uniform sampler2D uParticles;
uniform sampler2D uAttr;
uniform int uTexWidth;
uniform vec2 uTarget;
uniform vec2 uOffset;
uniform float uPointSize;
flat out vec4 vP;
flat out vec4 vA;   // T / 100, rho, viscosity, resting (sand or solidified lava)
void main() {
  ivec2 c = ivec2(gl_VertexID % uTexWidth, gl_VertexID / uTexWidth);
  vec4 p = texelFetch(uParticles, c, 0);
  vec4 a = texelFetch(uAttr, c, 0);
  int m = int(a.x + 0.5);
  vP = p;
  vA = vec4(a.y * 0.01, rhoEff(m, a.y), viscEff(m, a.y, a.z), m == 4 || a.z > 0.5 ? 1.0 : 0.0);
  gl_PointSize = uPointSize;
  if (p.x < 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  gl_Position = vec4((p.xy + uOffset) / uTarget * 2.0 - 1.0, 0.0, 1.0);
}`;

  // One splat for all: velocity*weight and weight onto the staggered faces (attachment 0),
  // particle density and material sums at cell centres (1), resting density (2).
  // Point size 3 (centre offset by half a cell) covers both stencils.
  const p2gFS = header + tent + `
flat in vec4 vP;
flat in vec4 vA;
layout(location = 0) out vec4 oFace;
layout(location = 1) out vec4 oCell;
layout(location = 2) out vec4 oRest;
void main() {
  vec2 f = gl_FragCoord.xy;
  float wu = tent(vP.xy - (f - vec2(0.5, 0.0)));
  float wv = tent(vP.xy - (f - vec2(0.0, 0.5)));
  float wc = tent(vP.xy - f);
  if (wu + wv + wc <= 0.0) discard;
  oFace = vec4(vP.z * wu, vP.w * wv, wu, wv);
  oCell = vec4(wc, wc * vA.x, wc * vA.y, wc * vA.z);
  oRest = vec4(wc * vA.w, 0.0, 0.0, 0.0);
}`;

  // ---------------------------------------------------------------- grid passes

  // Normalise the face velocities (attachment 0 = velOld) and classify the cells
  // (attachment 1 = cells) in one pass.
  const gridPrepFS = header + machines + rhoCode + `
uniform sampler2D uAccum;
uniform sampler2D uDensity;
uniform sampler2D uObstacle;
uniform ivec2 uGrid;
uniform float uWallX;
uniform float uWallVel;
uniform float uFluidThreshold;
layout(location = 0) out vec4 oVel;
layout(location = 1) out vec4 oCell;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 a = texelFetch(uAccum, c, 0);
  oVel = vec4(a.z > 1e-3 ? a.x / a.z : 0.0, a.w > 1e-3 ? a.y / a.w : 0.0, 0.0, 0.0);

  if (c.x >= uGrid.x || c.y >= uGrid.y) { oCell = vec4(2.0, 0.0, 0.0, 0.0); return; }
  vec4 acc = texelFetch(uDensity, c, 0);
  float dens = acc.r;
  float type = 0.0;
  vec2 sv = vec2(0.0);
  vec2 mv;
  if (gl_FragCoord.x < uWallX) { type = 2.0; sv.x = uWallVel; }
  else if (texelFetch(uObstacle, c, 0).r > 0.5) type = 2.0;
  else if (machineSDF(gl_FragCoord.xy, mv) < 0.0) { type = 2.0; sv = mv; }
  else if (dens > uFluidThreshold && acc.a > 1.2 * dens) type = 2.0;   // solidified lava
  else if (dens > uFluidThreshold) type = fluidCode(acc.b / dens);
  oCell = vec4(type, sv.x, dens, sv.y);
}`;

  // Viscosity: one Jacobi iteration of the implicit diffusion (1 + 4a) u - a sum(nb) = u0 on
  // both face components. a follows the viscosity of the two cells next to the face. Walls are
  // no-slip (neighbour 0), air neighbours mirror the face itself (free surface).
  const viscosityFS = header + `
uniform sampler2D uVel0;
uniform sampler2D uVelK;
uniform sampler2D uCells;
uniform sampler2D uAcc;
uniform ivec2 uGrid;
uniform int uRowLimit;
uniform float uA;
out vec4 o;
float typeAt(ivec2 c) {
  if (c.x < 0 || c.y < 0 || c.x >= uGrid.x || c.y >= uGrid.y) return 2.0;
  if (c.y >= uRowLimit) return 0.0;
  return texelFetch(uCells, c, 0).x;
}
float viscAt(ivec2 c) {
  if (c.x < 0 || c.y < 0 || c.x >= uGrid.x || c.y >= uGrid.y) return 0.0;
  vec4 a = texelFetch(uAcc, c, 0);
  return a.r > 1e-3 ? min(a.a / a.r, 1.0) : 0.0;
}
bool fluidT(float t) { return t > 0.5 && t < 1.5; }
float solve(ivec2 c, int comp) {
  ivec2 dn = comp == 0 ? ivec2(1, 0) : ivec2(0, 1);
  float u0 = texelFetch(uVel0, c, 0)[comp];
  float tA = typeAt(c - dn), tB = typeAt(c);
  if (tA > 1.5 || tB > 1.5 || !(fluidT(tA) || fluidT(tB))) return u0;
  float a = uA * 0.5 * (viscAt(c - dn) + viscAt(c));
  if (a < 1e-4) return u0;
  float self = texelFetch(uVelK, c, 0)[comp];
  float sum = 0.0;
  ivec2 d[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int k = 0; k < 4; k++) {
    ivec2 n = c + d[k];
    float ta = typeAt(n - dn), tb = typeAt(n);
    if (ta > 1.5 || tb > 1.5) continue;
    sum += (fluidT(ta) || fluidT(tb)) ? texelFetch(uVelK, n, 0)[comp] : self;
  }
  return (u0 + a * sum) / (1.0 + 4.0 * a);
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  o = vec4(solve(c, 0), solve(c, 1), 0.0, 0.0);
}`;

  const divergenceFS = header + gridCommon + `
uniform sampler2D uVel;
uniform float uRestDensity;
uniform float uDriftK;
uniform float uDriftCap;
out vec4 o;
float faceU(ivec2 c) {
  vec4 L = cellAt(c - ivec2(1, 0)), R = cellAt(c);
  if (isSolid(L)) return L.y;
  if (isSolid(R)) return R.y;
  return texelFetch(uVel, c, 0).x;
}
float faceV(ivec2 c) {
  vec4 B = cellAt(c - ivec2(0, 1)), T = cellAt(c);
  if (isSolid(B)) return B.w;
  if (isSolid(T)) return T.w;
  return texelFetch(uVel, c, 0).y;
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 C = cellAt(c);
  if (!isFluid(C)) { o = vec4(0.0); return; }
  float div = faceU(c + ivec2(1, 0)) - faceU(c) + faceV(c + ivec2(0, 1)) - faceV(c);
  // Gently push overly dense regions apart so volume does not drift away over time.
  if (C.z > uRestDensity) div -= uDriftK * min(C.z - uRestDensity, uDriftCap);
  o = vec4(div, 0.0, 0.0, 0.0);
}`;

  // ---------------------------------------------------------------- multigrid pressure
  //
  // Solves (sum of non-solid neighbours p - n p) / h^2 = rhs on every level; air cells have
  // p = 0 (free surface), solid neighbours are left out (no flow through walls).
  // Level 0 rhs = divergence / dt, so pressure is stored independent of the time step and
  // warm starting survives dt changes. Coarse levels solve for the error of the level above.
  // Types: level 0 uses the cell texture (.x), coarser levels their own type texture.
  const mgCommon = rhoCode + `
uniform ivec2 uSize;
uniform int uRowLimit;
uniform sampler2D uTypes;
uniform sampler2D uP;
uniform sampler2D uRhs;
uniform float uRhsScale;
uniform float uH2;
float typeAt(ivec2 c) {
  if (c.x < 0 || c.y < 0 || c.x >= uSize.x || c.y >= uSize.y) return 2.0;
  if (c.y >= uRowLimit) return 0.0;
  return texelFetch(uTypes, c, 0).x;
}
bool fluidT(float t) { return t > 0.5 && t < 1.5; }
// (sum of beta * neighbour p, sum of beta), beta = 1 / face density: fluid-fluid faces average
// both densities, air faces (p = 0) use the cell's own, solid faces drop out.
vec2 neighbours(ivec2 c, float tc) {
  vec2 acc = vec2(0.0);
  float rc = codeRho(tc);
  ivec2 d[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int k = 0; k < 4; k++) {
    float t = typeAt(c + d[k]);
    if (t > 1.5) continue;
    if (t > 0.5) {
      float b = 2.0 / (rc + codeRho(t));
      acc += vec2(b * texelFetch(uP, c + d[k], 0).r, b);
    } else acc.y += 1.0 / rc;
  }
  return acc;
}
`;

  // Red-black Gauss-Seidel smoothing step (one colour per pass).
  const mgSmoothFS = header + mgCommon + `
uniform int uParity;
uniform float uOmega;
out vec4 o;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  float pOld = texelFetch(uP, c, 0).r;
  float tc = typeAt(c);
  if (!fluidT(tc)) { o = vec4(0.0); return; }
  if (((c.x + c.y) & 1) != uParity) { o = vec4(pOld, 0.0, 0.0, 0.0); return; }
  vec2 nb = neighbours(c, tc);
  if (nb.y == 0.0) { o = vec4(0.0); return; }
  float pGS = (nb.x - uH2 * uRhsScale * texelFetch(uRhs, c, 0).r) / nb.y;
  o = vec4(mix(pOld, pGS, uOmega), 0.0, 0.0, 0.0);
}`;

  // Residual of the fine level, averaged onto the coarse level (attachment 0 = coarse rhs),
  // plus the coarse cell types (attachment 1): any air child -> air, else any fluid -> fluid,
  // else solid. The residual is computed here directly, so no separate residual pass.
  const mgRestrictFS = header + mgCommon + `
layout(location = 0) out vec4 oRhs;
layout(location = 1) out vec4 oType;
float residual(ivec2 c, float t) {
  if (!fluidT(t)) return 0.0;
  vec2 nb = neighbours(c, t);
  float p = texelFetch(uP, c, 0).r;
  return uRhsScale * texelFetch(uRhs, c, 0).r - (nb.x - nb.y * p) / uH2;
}
void main() {
  ivec2 f0 = ivec2(gl_FragCoord.xy) * 2;
  float r = 0.0;
  int air = 0, fluid = 0;
  float code = 0.0;
  for (int k = 0; k < 4; k++) {
    ivec2 f = f0 + ivec2(k & 1, k >> 1);
    float t = typeAt(f);
    if (t < 0.5) air++;
    else if (t < 1.5) { fluid++; code += t; }
    r += residual(f, t);
  }
  oRhs = vec4(0.25 * r, 0.0, 0.0, 0.0);
  oType = vec4(air > 0 ? 0.0 : (fluid > 0 ? code / float(fluid) : 2.0), 0.0, 0.0, 0.0);
}`;

  // Add the coarse-level correction (bilinear) to the fine pressure in fluid cells.
  const mgProlongFS = header + mgCommon + `
uniform sampler2D uCoarse;
uniform ivec2 uCoarseSize;
out vec4 o;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  float p = texelFetch(uP, c, 0).r;
  if (fluidT(typeAt(c))) {
    vec2 g = (vec2(c) + 0.5) * 0.5 - 0.5;
    vec2 f = floor(g), t = g - f;
    ivec2 i0 = ivec2(f);
    float e = 0.0;
    for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
      ivec2 ii = clamp(i0 + ivec2(dx, dy), ivec2(0), uCoarseSize - 1);
      e += (dx == 0 ? 1.0 - t.x : t.x) * (dy == 0 ? 1.0 - t.y : t.y) * texelFetch(uCoarse, ii, 0).r;
    }
    p += e;
  }
  o = vec4(p, 0.0, 0.0, 0.0);
}`;

  // Subtract the pressure gradient; enforce solid velocities; mark valid faces.
  const projectFS = header + gridCommon + rhoCode + `
uniform sampler2D uVel;
uniform sampler2D uP;
uniform float uDt;
out vec4 o;
float pAt(ivec2 c) {
  if (c.x < 0 || c.y < 0 || c.x >= uGrid.x || c.y >= uGrid.y || c.y >= uRowLimit) return 0.0;
  return texelFetch(uP, c, 0).r;
}
// 1 / density at the face between two non-solid cells (air side counts as the fluid's).
float faceBeta(vec4 A, vec4 B) {
  float ra = isFluid(A) ? codeRho(A.x) : codeRho(B.x);
  float rb = isFluid(B) ? codeRho(B.x) : ra;
  return 2.0 / (ra + rb);
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 g = texelFetch(uVel, c, 0);
  vec4 L = cellAt(c - ivec2(1, 0));
  vec4 B = cellAt(c - ivec2(0, 1));
  vec4 C = cellAt(c);

  float u = g.x, validU = 0.0;
  if (isSolid(L) || isSolid(C)) {
    u = isSolid(L) ? L.y : C.y;
    validU = (isFluid(L) || isFluid(C)) ? 1.0 : 0.0;
  } else if (isFluid(L) || isFluid(C)) {
    u -= uDt * faceBeta(L, C) * (pAt(c) - pAt(c - ivec2(1, 0)));
    validU = 1.0;
  }

  float v = g.y, validV = 0.0;
  if (isSolid(B) || isSolid(C)) {
    v = isSolid(B) ? B.w : C.w;
    validV = (isFluid(B) || isFluid(C)) ? 1.0 : 0.0;
  } else if (isFluid(B) || isFluid(C)) {
    v -= uDt * faceBeta(B, C) * (pAt(c) - pAt(c - ivec2(0, 1)));
    validV = 1.0;
  }
  o = vec4(u, v, validU, validV);
}`;

  // ---------------------------------------------------------------- particle passes

  // Grid -> particle (FLIP/PIC blend), heat, gravity and buoyancy, user forces, advection,
  // collisions, drains. Also: sand resting on support, lava solidifying, water boiling away.
  const particleUpdateFS = header + hash + machines + pumps + materials + `
uniform sampler2D uParticles;
uniform sampler2D uAttr;
uniform sampler2D uVel;
uniform sampler2D uVelOld;
uniform sampler2D uObstacle;   // linear filtered
uniform ivec2 uGrid;
uniform int uRowLimit;
uniform float uDt;
uniform float uGravity;
uniform float uFlip;
uniform float uMaxSpeed;
uniform float uWallX;
uniform float uWallVel;
uniform vec4 uMouse;           // x, y, radius, active
uniform vec2 uMouseVel;
uniform float uMouseRate;      // 1/s, how fast water takes on the hand velocity
uniform vec3 uDrains[4];       // x, y, radius
uniform int uDrainCount;
uniform sampler2D uDensity;    // cell sums from this step's P2G (density, T, rho, viscosity)
uniform sampler2D uRest;       // density of resting material (sand, solidified lava)
uniform float uRestDensity;
uniform float uSeparation;     // position shift per unit of excess-density gradient
uniform vec4 uHeaters[4];      // x, y, radius, temperature
uniform int uHeaterCount;
uniform float uCellsPerMeter;
uniform int uSeed;
uniform int uTexWidth;
// Faucets: dead slots in the ring range [head, head + slots) become new particles.
// A = (head, slots, ring size, material), B = (x, y, dirX, dirY), C = (width, layer, speed, T).
uniform vec4 uSpawnA[4];
uniform vec4 uSpawnB[4];
uniform vec4 uSpawnC[4];
uniform int uSpawnCount;
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 oA;

// All cell sums, bilinear between cell centres.
vec4 accAt(vec2 p) {
  vec2 g = p - 0.5, f = floor(g), t = g - f;
  ivec2 i0 = ivec2(f);
  vec4 a = vec4(0.0);
  for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
    ivec2 ii = clamp(i0 + ivec2(dx, dy), ivec2(0), uGrid - 1);
    a += (dx == 0 ? 1.0 - t.x : t.x) * (dy == 0 ? 1.0 - t.y : t.y) * texelFetch(uDensity, ii, 0);
  }
  return a;
}
float restAt(vec2 p) {
  vec2 g = p - 0.5, f = floor(g), t = g - f;
  ivec2 i0 = ivec2(f);
  float a = 0.0;
  for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
    ivec2 ii = clamp(i0 + ivec2(dx, dy), ivec2(0), uGrid - 1);
    a += (dx == 0 ? 1.0 - t.x : t.x) * (dy == 0 ? 1.0 - t.y : t.y) * texelFetch(uRest, ii, 0).r;
  }
  return a;
}

// Gradient of the excess density (above rest) at p: the four bilinear samples at p +- half a
// cell all fall inside one 3x3 block of cells, so that block is fetched once (9 reads, not 16).
float exBil(float e[9], vec2 g) {
  vec2 f = floor(g), t = g - f;
  int i = int(f.x), j = int(f.y);
  return mix(mix(e[j * 3 + i], e[j * 3 + i + 1], t.x), mix(e[j * 3 + i + 3], e[j * 3 + i + 4], t.x), t.y);
}
vec2 excessGrad(vec2 p) {
  ivec2 b = ivec2(floor(p)) - 1;
  float e[9];
  for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) {
    ivec2 ii = clamp(b + ivec2(i, j), ivec2(0), uGrid - 1);
    e[j * 3 + i] = max(texelFetch(uDensity, ii, 0).r - uRestDensity, 0.0);
  }
  vec2 g = p - 0.5 - vec2(b);   // cell-centre coordinates inside the block
  return vec2(exBil(e, g + vec2(0.5, 0.0)) - exBil(e, g - vec2(0.5, 0.0)),
              exBil(e, g + vec2(0.0, 0.5)) - exBil(e, g - vec2(0.0, 0.5)));
}

// Validity-weighted bilinear sample of one face component.
// Returns (weight sum, sum of new velocity, sum of new - old velocity).
vec3 sampleFace(vec2 gp, int comp) {
  ivec2 size = uGrid + 1;
  vec2 f = floor(gp);
  vec2 t = gp - f;
  ivec2 i0 = ivec2(f);
  vec3 acc = vec3(0.0);
  for (int dy = 0; dy < 2; dy++) {
    for (int dx = 0; dx < 2; dx++) {
      ivec2 ii = clamp(i0 + ivec2(dx, dy), ivec2(0), size - 1);
      float w = (dx == 0 ? 1.0 - t.x : t.x) * (dy == 0 ? 1.0 - t.y : t.y);
      vec4 n = texelFetch(uVel, ii, 0);
      vec4 ov = texelFetch(uVelOld, ii, 0);
      float nv = comp == 0 ? n.x : n.y;
      float oldv = comp == 0 ? ov.x : ov.y;
      w *= comp == 0 ? n.z : n.w;
      if (ii.y > uRowLimit) w = 0.0;   // not computed this step
      acc += vec3(w, w * nv, w * (nv - oldv));
    }
  }
  return acc;
}

float obsAt(vec2 p) { return texture(uObstacle, p / vec2(uGrid)).r; }
// Something sand can lie on: the floor, an obstacle, or resting sand / rock.
bool supported(vec2 q) { return q.y < 0.6 || obsAt(q) > 0.5 || restAt(q) > 0.6 * uRestDensity; }
bool drained(vec2 p) {
  for (int i = 0; i < 4; i++) {
    if (i >= uDrainCount) break;
    if (length(p - uDrains[i].xy) < uDrains[i].z) return true;
  }
  return false;
}

void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 P = texelFetch(uParticles, c, 0);
  vec4 A = texelFetch(uAttr, c, 0);
  if (P.x < 0.0) {
    o = P;
    oA = A;
    int idx = c.y * uTexWidth + c.x;
    for (int i = 0; i < 4; i++) {
      if (i >= uSpawnCount) break;
      vec4 SA = uSpawnA[i], SB = uSpawnB[i], SC = uSpawnC[i];
      int rel = idx - int(SA.x);
      if (rel < 0) rel += int(SA.z);
      if (rel >= int(SA.y)) continue;
      uint h = uint(idx) * 3u + uint(uSeed) * 2654435761u + uint(i) * 40503u;
      vec2 perp = vec2(-SB.w, SB.z);
      vec2 sp = SB.xy + perp * (rand(h) - 0.5) * SC.x + SB.zw * rand(h + 1u) * SC.y;
      o = vec4(sp, SB.zw * SC.z);
      oA = vec4(SA.w, SC.w, 0.0, 0.0);
      break;
    }
    return;
  }
  vec2 pos = P.xy, vel = P.zw;
  int mat = int(A.x + 0.5);
  float T = A.y, frozen = A.z;

  // Heat: towards the local mix (conduction), to the air at the surface, from heaters.
  vec4 acc = accAt(pos);
  float dens = acc.r;
  if (dens > 0.05) T += (acc.g * 100.0 / dens - T) * (1.0 - exp(-(mat == 3 ? 0.5 : mat == 4 ? 1.0 : 2.5) * uDt));
  float air = 1.0 - smoothstep(0.3 * uRestDensity, 0.8 * uRestDensity, dens);
  T += (20.0 - T) * (1.0 - exp(-(mat == 3 ? 0.25 : 0.03) * air * uDt));
  for (int i = 0; i < 4; i++) {
    if (i >= uHeaterCount) break;
    vec4 H = uHeaters[i];
    float d = length(pos - H.xy);
    if (d < H.z) T += (H.w - T) * (1.0 - exp(-3.0 * uDt * (1.0 - d / H.z)));
  }
  if (mat == 0) {
    T = min(T, 130.0);
    // Boiling water turns into steam (the spray pass shows it).
    uint h = uint(c.y * 4096 + c.x) * 2654435761u + uint(uSeed) * 2246822519u;
    if (T > 100.0 && rand(h) < (T - 100.0) * 0.08 * uDt) { o = vec4(-1.0, -1.0, 0.0, 0.0); oA = vec4(0.0); return; }
  }
  // Lava solidifies into rock when it cools down, and melts again when heated.
  if (mat == 3) {
    if (frozen < 0.5 && T < 500.0) frozen = 1.0;
    else if (frozen > 0.5 && T > 750.0) frozen = 0.0;
  }
  if (frozen > 0.5) {
    // Gone once its cell has become rock in the obstacle mask (see solidifyFS).
    bool gone = drained(pos) || obsAt(pos) > 0.5;
    o = gone ? vec4(-1.0, -1.0, 0.0, 0.0) : vec4(pos, 0.0, 0.0);
    oA = gone ? vec4(0.0) : vec4(A.x, T, 1.0, 0.0);
    return;
  }

  // Viscous fluids follow the grid more closely (PIC), sand a bit.
  float flip = uFlip * (1.0 - 0.9 * min(viscEff(mat, T, 0.0), 1.0));
  if (mat == 4) flip = min(flip, 0.6);
  vec3 su = sampleFace(pos - vec2(0.0, 0.5), 0);
  vec3 sv = sampleFace(pos - vec2(0.5, 0.0), 1);
  if (su.x > 1e-4) vel.x = mix(su.y / su.x, vel.x + su.z / su.x, flip);
  if (sv.x > 1e-4) vel.y = mix(sv.y / sv.x, vel.y + sv.z / sv.x, flip);

  // Sand on firm support (below and both diagonals, ~35 degrees) rests: static friction
  // unless the flow around it is fast enough to carry it along.
  bool resting = false;
  if (mat == 4 && supported(pos + vec2(0.0, -0.8)) && supported(pos + vec2(-1.3, -0.9)) && supported(pos + vec2(1.3, -0.9))) {
    float stick = 0.5 * uCellsPerMeter, sp = length(vel);
    resting = sp < stick;
    vel = resting ? vec2(0.0) : vel * (1.0 - stick / sp);
  }

  if (!resting) {
    vel.y -= uGravity * uDt;
    // Buoyancy against the surrounding mix: heavier sinks, lighter or warmer rises.
    if (dens > 0.5 * uRestDensity) {
      float rp = rhoEff(mat, T);
      vel.y += ${BUOY_SUB} * clamp(uGravity * (acc.b / dens - rp) / rp, -uGravity, uGravity) * uDt;
    }
  }
  vel = pumpForce(pos, vel, uDt);

  if (uMouse.w > 0.5) {
    float d = length(pos - uMouse.xy);
    if (d < uMouse.z) {
      float f = 1.0 - d / uMouse.z;
      vel = mix(vel, uMouseVel, 1.0 - exp(-uMouseRate * uDt * f * f));
    }
  }

  float sp = length(vel);
  if (sp > uMaxSpeed) vel *= uMaxSpeed / sp;

  vec2 np = pos + vel * uDt;

  // Particle separation: the grid cannot see clumps inside a cell (e.g. a packed layer on the
  // floor), so shift particles down the excess-density gradient. Only acts where the water is
  // compressed, so the free surface does not swell.
  vec2 eg = excessGrad(np);
  vec2 shift = -eg * uSeparation;
  float sl = length(shift);
  if (sl > 0.2) shift *= 0.2 / sl;
  np += shift;

  // Impact speed (cells/s) taken away by walls and obstacles this step; kept in attr.w so the
  // spray pass can throw up a splash where water slams into a quay or dam.
  float hit = 0.0;
  // Obstacles: step out along the gradient of the (smooth) obstacle field.
  // Particles are never removed here, otherwise water slowly leaks away into obstacles.
  if (obsAt(np) > 0.5) {
    bool freed = false;
    for (int k = 0; k < 6; k++) {
      vec2 gr = vec2(obsAt(np + vec2(0.5, 0.0)) - obsAt(np - vec2(0.5, 0.0)),
                     obsAt(np + vec2(0.0, 0.5)) - obsAt(np - vec2(0.0, 0.5)));
      if (length(gr) < 1e-4) break;   // deep inside: no direction to go
      vec2 n = -normalize(gr);
      np += n * 0.25;
      float vn = dot(vel, n);
      if (vn < 0.0) { vel -= vn * n; hit = max(hit, -vn); }
      if (obsAt(np) <= 0.5) { vel *= 0.98; freed = true; break; }
    }
    if (!freed) {
      if (obsAt(pos) <= 0.5) {
        // Came from free space: stay there.
        np = pos;
        vel *= 0.5;
      } else {
        // Stuck inside (e.g. an obstacle was painted over it): look for the nearest free spot.
        for (int ring = 1; ring <= 10 && !freed; ring++) {
          for (int a = 0; a < 8; a++) {
            float ang = float(a) * 0.7853982;
            vec2 q = np + vec2(cos(ang), sin(ang)) * float(ring) * 0.75;
            if (obsAt(q) <= 0.4) { np = q; vel = vec2(0.0); freed = true; break; }
          }
        }
      }
    }
  }

  // Machines: push out along the SDF normal, take on the machine's velocity component.
  vec2 mv;
  float md = machineSDF(np, mv);
  if (md < 0.3) {
    vec2 tmp;
    const float e = 0.25;
    vec2 n = vec2(machineSDF(np + vec2(e, 0.0), tmp) - machineSDF(np - vec2(e, 0.0), tmp),
                  machineSDF(np + vec2(0.0, e), tmp) - machineSDF(np - vec2(0.0, e), tmp));
    n = length(n) > 1e-5 ? normalize(n) : vec2(0.0, 1.0);
    np += n * (0.3 - md);
    float vn = dot(vel - mv, n);
    if (vn < 0.0) vel -= vn * n;
  }

  // Domain walls; the left wall doubles as the wave paddle.
  const float r = 0.3;
  float left = max(uWallX, 0.0) + r;
  if (np.x < left) { np.x = left; vel.x = max(vel.x, uWallVel); }
  if (np.x > float(uGrid.x) - r) { np.x = float(uGrid.x) - r; hit = max(hit, vel.x); vel.x = min(vel.x, 0.0); }
  if (np.y < r) { np.y = r; hit = max(hit, -vel.y); vel.y = max(vel.y, 0.0); }
  if (np.y > float(uGrid.y) - r) { np.y = float(uGrid.y) - r; vel.y = min(vel.y, 0.0); }

  if (drained(np)) { o = vec4(-1.0, -1.0, 0.0, 0.0); oA = vec4(0.0); return; }

  o = vec4(np, vel);
  oA = vec4(A.x, T, 0.0, hit);
}`;

  // Block of water on a half-cell lattice (4 particles per cell). With uClear = 1, all other slots die.
  const fillFS = header + hash + `
uniform sampler2D uParticles;
uniform sampler2D uAttr;
uniform float uMat;
uniform float uTemp;
uniform sampler2D uObstacle;
uniform ivec2 uGrid;
uniform int uTexWidth;
uniform int uTotal;
uniform int uHead;
uniform int uClear;
uniform int uSeed;
uniform vec4 uRect;   // x0, y0, x1, y1 in cells
uniform int uCircle;  // 1: only the inscribed circle of the rect
uniform sampler2D uDensity;
uniform float uDensityLimit;   // > 0: skip spots that already hold water
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 oA;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 P = uClear == 1 ? vec4(-1.0, -1.0, 0.0, 0.0) : texelFetch(uParticles, c, 0);
  oA = uClear == 1 ? vec4(0.0) : texelFetch(uAttr, c, 0);
  int idx = c.y * uTexWidth + c.x;
  int cols = int(floor((uRect.z - uRect.x) * 2.0));
  int rows = int(floor((uRect.w - uRect.y) * 2.0));
  int rel = idx - uHead;
  if (rel < 0) rel += uTotal;
  if (cols > 0 && rows > 0 && rel < cols * rows) {
    int col = rel % cols, row = rel / cols;
    uint h = uint(idx) * 2u + uint(uSeed) * 7919u;
    vec2 jit = (vec2(rand(h), rand(h + 1u)) - 0.5) * 0.2;
    vec2 pos = uRect.xy + (vec2(float(col), float(row)) + 0.5) * 0.5 + jit;
    bool ok = texture(uObstacle, pos / vec2(uGrid)).r < 0.3;
    if (uCircle == 1) ok = ok && length(pos - (uRect.xy + uRect.zw) * 0.5) < (uRect.z - uRect.x) * 0.5;
    if (uDensityLimit > 0.0) ok = ok && texelFetch(uDensity, clamp(ivec2(pos), ivec2(0), uGrid - 1), 0).r < uDensityLimit;
    if (ok) { P = vec4(pos, 0.0, 0.0); oA = vec4(uMat, uTemp, 0.0, 0.0); }
  }
  o = P;
}`;

  // Solidified lava becomes part of the obstacle mask (rock), so its particles can be freed:
  // cells where mostly solidified lava sits (cell viscosity sum > 1.2 x density) turn solid.
  const solidifyFS = header + `
uniform sampler2D uObstacle;
uniform sampler2D uDensity;
uniform float uMinDensity;
out vec4 o;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  float v = texelFetch(uObstacle, c, 0).r;
  vec4 a = texelFetch(uDensity, c, 0);
  if (a.r > uMinDensity && a.a > 1.2 * a.r) v = 1.0;
  o = vec4(v, v, v, 1.0);
}`;

  // Paint or erase an obstacle shape: 0 = capsule A-B (radius), 1 = box with corners A/B,
  // 2 = circle at A (radius), 3 = triangle A/B/C. Edges are anti-aliased over one cell.
  const brushFS = header + machines + `
uniform sampler2D uObstacle;
uniform int uShape;
uniform vec2 uA;
uniform vec2 uB;
uniform vec2 uC;
uniform float uRadius;
uniform float uMode;   // 1 = paint, 0 = erase
out vec4 o;
float sdTriangle(vec2 p, vec2 p0, vec2 p1, vec2 p2) {
  vec2 e0 = p1 - p0, e1 = p2 - p1, e2 = p0 - p2;
  vec2 v0 = p - p0, v1 = p - p1, v2 = p - p2;
  vec2 pq0 = v0 - e0 * clamp(dot(v0, e0) / dot(e0, e0), 0.0, 1.0);
  vec2 pq1 = v1 - e1 * clamp(dot(v1, e1) / dot(e1, e1), 0.0, 1.0);
  vec2 pq2 = v2 - e2 * clamp(dot(v2, e2) / dot(e2, e2), 0.0, 1.0);
  float sg = sign(e0.x * e2.y - e0.y * e2.x);
  vec2 d = min(min(vec2(dot(pq0, pq0), sg * (v0.x * e0.y - v0.y * e0.x)),
                   vec2(dot(pq1, pq1), sg * (v1.x * e1.y - v1.y * e1.x))),
                   vec2(dot(pq2, pq2), sg * (v2.x * e2.y - v2.y * e2.x)));
  return -sqrt(d.x) * sign(d.y);
}
void main() {
  vec2 p = gl_FragCoord.xy;
  float d;
  if (uShape == 0) d = sdSeg(p, uA, uB) - uRadius;
  else if (uShape == 1) d = sdBox(p - (uA + uB) * 0.5, abs(uB - uA) * 0.5);
  else if (uShape == 2) d = length(p - uA) - uRadius;
  else d = sdTriangle(p, uA, uB, uC);
  float b = 1.0 - smoothstep(-0.5, 0.5, d);
  float v = texelFetch(uObstacle, ivec2(p), 0).r;
  v = uMode > 0.5 ? max(v, b) : min(v, 1.0 - b);
  o = vec4(v, v, v, 1.0);
}`;

  // ---------------------------------------------------------------- spray, foam & bubbles
  //
  // Secondary particles in their own texture pair (MRT): A = (x, y, vx, vy), B = (life, type).
  // Dead slots pull a random fluid particle each frame and are born from it when that particle
  // is fast and near the surface. Type follows the local water density every frame:
  // 0 = spray (in air, ballistic), 1 = foam (on the surface, carried), 2 = bubble (rises).
// Steam (3) is born from boiling water, keeps its type, rises and fades. Only one slot in 64
// may hold steam (at most 256 small puffs), so it costs next to nothing to draw.
// Only water makes spray; oil, honey, lava and sand do not.
  const diffuseUpdateFS = header + hash + machines + `
uniform sampler2D uDiffA;
uniform sampler2D uDiffB;
uniform sampler2D uParticles;
uniform sampler2D uAttr;
uniform int uFluidTexWidth;
uniform int uFluidCount;
uniform int uDiffTexWidth;
uniform sampler2D uVel;
uniform sampler2D uDensity;
uniform sampler2D uObstacle;
uniform ivec2 uGrid;
uniform float uDt;
uniform float uGravity;
uniform float uRestDensity;
uniform float uEmit;
uniform float uSpeedMin;
uniform float uSpeedMax;
uniform float uBuoyancy;
uniform float uWallX;
uniform int uSeed;
layout(location = 0) out vec4 oA;
layout(location = 1) out vec4 oB;

float densAt(vec2 p) {
  vec2 g = p - 0.5, f = floor(g), t = g - f;
  ivec2 i0 = ivec2(f);
  float a = 0.0;
  for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
    ivec2 ii = clamp(i0 + ivec2(dx, dy), ivec2(0), uGrid - 1);
    a += (dx == 0 ? 1.0 - t.x : t.x) * (dy == 0 ? 1.0 - t.y : t.y) * texelFetch(uDensity, ii, 0).r;
  }
  return a;
}
float faceAt(vec2 gp, int comp) {
  vec2 f = floor(gp), t = gp - f;
  ivec2 i0 = ivec2(f);
  float a = 0.0;
  for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
    ivec2 ii = clamp(i0 + ivec2(dx, dy), ivec2(0), uGrid);
    vec4 n = texelFetch(uVel, ii, 0);
    a += (dx == 0 ? 1.0 - t.x : t.x) * (dy == 0 ? 1.0 - t.y : t.y) * (comp == 0 ? n.x : n.y);
  }
  return a;
}
vec2 velAt(vec2 p) { return vec2(faceAt(p - vec2(0.0, 0.5), 0), faceAt(p - vec2(0.5, 0.0), 1)); }

void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 A = texelFetch(uDiffA, c, 0);
  vec2 B = texelFetch(uDiffB, c, 0).xy;
  float life = B.x;

  if (life <= 0.0) {
    oA = A;
    oB = vec4(0.0);
    if (uFluidCount <= 0 || uEmit <= 0.0) return;
    uint h = hashU(uint(c.y * uDiffTexWidth + c.x) * 747796405u + uint(uSeed) * 2891336453u);
    int j = int(h % uint(uFluidCount));
    ivec2 jc = ivec2(j % uFluidTexWidth, j / uFluidTexWidth);
    vec4 P = texelFetch(uParticles, jc, 0);
    if (P.x < 0.0) return;
    vec4 PA = texelFetch(uAttr, jc, 0);
    if (PA.x > 0.5) return;
    if (PA.y > 92.0 && ((c.x | c.y) & 7) == 0 && rand(h + 5u) < 0.25) {
      vec2 jit = vec2(rand(h + 2u), rand(h + 3u)) - 0.5;
      oA = vec4(P.xy + jit, jit.x * uBuoyancy, uBuoyancy);
      oB = vec4(0.8 + 1.2 * rand(h + 4u), 3.0, 0.0, 0.0);
      return;
    }
    float sp = length(P.zw);
    float kin = smoothstep(uSpeedMin, uSpeedMax, sp);
    float surf = 1.0 - smoothstep(0.4 * uRestDensity, 0.9 * uRestDensity, densAt(P.xy));
    // Splash: water that just slammed into a wall or obstacle shoots up along it.
    float hit = PA.w;
    float imp = smoothstep(0.8 * uSpeedMin, 0.9 * uSpeedMax, hit) * (0.3 + 0.7 * surf);
    if (imp > 0.0 && rand(h + 6u) < min(1.0, 25.0 * uEmit) * imp) {
      vec2 jit = vec2(rand(h + 2u), rand(h + 3u)) - 0.5;
      vec2 p = P.xy;
      vec2 tc = 1.0 / vec2(uGrid);
      vec2 gr = vec2(texture(uObstacle, (p + vec2(1.0, 0.0)) * tc).r - texture(uObstacle, (p - vec2(1.0, 0.0)) * tc).r,
                     texture(uObstacle, (p + vec2(0.0, 1.0)) * tc).r - texture(uObstacle, (p - vec2(0.0, 1.0)) * tc).r);
      vec2 n = length(gr) > 1e-3 ? -normalize(gr) : (p.x < float(uGrid.x) - 2.0 ? vec2(0.0, 1.0) : vec2(-1.0, 0.0));
      vec2 v = P.zw + n * hit * (0.25 + 0.3 * rand(h + 7u)) + vec2(0.0, 1.0) * hit * (0.5 + 0.6 * rand(h + 8u)) + jit * hit * 0.35;
      oA = vec4(p + n * 0.8 + jit * 0.6, v);
      oB = vec4(0.8 + 1.6 * rand(h + 4u), 0.0, 0.0, 0.0);
      return;
    }
    if (rand(h + 1u) < uEmit * kin * (0.2 + 0.8 * surf)) {
      vec2 jit = vec2(rand(h + 2u), rand(h + 3u)) - 0.5;
      oA = vec4(P.xy + jit * 0.6, P.zw + jit * sp * 0.25);
      oB = vec4(1.0 + 2.0 * rand(h + 4u), 0.0, 0.0, 0.0);
    }
    return;
  }

  vec2 pos = A.xy, vel = A.zw;
  float dens = densAt(pos);
  float type;
  if (B.y > 2.5) {
    type = 3.0;
    vel = mix(vel, vec2(vel.x * 0.5, 1.5 * uBuoyancy), 1.0 - exp(-2.0 * uDt));
    life -= uDt;
  } else if (dens < 0.25 * uRestDensity) {
    type = 0.0;
    vel.y -= uGravity * uDt;
    vel *= 1.0 - 0.4 * uDt;
    life -= uDt;
  } else if (dens > 0.9 * uRestDensity && densAt(pos + vec2(0.0, 1.5)) > 0.6 * uRestDensity) {
    type = 2.0;
    vel = mix(vel, velAt(pos) + vec2(0.0, uBuoyancy), 1.0 - exp(-6.0 * uDt));
    life -= uDt * 0.5;
  } else {
    type = 1.0;
    vel = velAt(pos);
    life -= uDt * 0.6;
  }
  pos += vel * uDt;

  vec2 mv;
  if (pos.x < uWallX || pos.x > float(uGrid.x) || pos.y < 0.0 || pos.y > float(uGrid.y)
      || texture(uObstacle, pos / vec2(uGrid)).r > 0.5 || machineSDF(pos, mv) < 0.0) life = 0.0;

  oA = vec4(pos, vel);
  oB = vec4(max(life, 0.0), type, 0.0, 0.0);
}`;

  const diffuseVS = header + hash + `
uniform sampler2D uDiffA;
uniform sampler2D uDiffB;
uniform int uTexWidth;
uniform mat4 uCellToClip;     // cell (x, y, z) -> clip
uniform float uDepth;         // tank depth in cells (0 in the flat view)
uniform float uPxPerCell;
flat out vec2 vInfo;   // life, type
void main() {
  ivec2 c = ivec2(gl_VertexID % uTexWidth, gl_VertexID / uTexWidth);
  vec4 A = texelFetch(uDiffA, c, 0);
  vec4 B = texelFetch(uDiffB, c, 0);
  vInfo = B.xy;
  float size = B.y < 0.5 ? 0.35 : (B.y < 1.5 ? 0.9 : (B.y < 2.5 ? 0.6 : 1.2));
  // Steam puffs are capped in pixels, so zooming in does not make them fill the screen.
  gl_PointSize = B.y > 2.5 ? clamp(size * uPxPerCell, 1.5, 14.0) : max(1.5, size * uPxPerCell);
  if (B.x <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  gl_Position = uCellToClip * vec4(A.xy, uDepth * rand(uint(gl_VertexID) * 7u + 3u), 1.0);
}`;

  const diffuseFS = header + `
flat in vec2 vInfo;
out vec4 o;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r = length(q);
  if (r > 1.0) discard;
  float fade = clamp(vInfo.x, 0.0, 1.0);
  float a;
  vec3 col = vec3(0.92, 0.97, 1.0);
  if (vInfo.y < 0.5) a = (1.0 - smoothstep(0.6, 1.0, r)) * 0.85;          // spray
  else if (vInfo.y < 1.5) { float w = 1.0 - r * r; a = w * w * 0.55; }     // foam
  else if (vInfo.y < 2.5) { a = smoothstep(0.5, 0.75, r) * (1.0 - smoothstep(0.85, 1.0, r)) * 0.8; col = vec3(0.75, 0.92, 1.0); }  // bubble
  else { float w = 1.0 - r * r; a = w * w * 0.4; col = vec3(0.86, 0.88, 0.92); }   // steam
  o = vec4(col, a * fade);
}`;

  // ---------------------------------------------------------------- flow arrows
  // One arrow per uStep x uStep block (6 vertices = 3 line segments), coloured by vorticity:
  // blue = counter-clockwise, orange = clockwise, white = little rotation.
  const arrowsVS = header + `
uniform sampler2D uVel;
uniform sampler2D uCells;
uniform ivec2 uGrid;
uniform int uRowLimit;
uniform float uStep;
uniform int uCols;
uniform float uScale;
uniform float uCurlScale;
uniform mat4 uCellToClip;
uniform float uZ;
out vec4 vColor;
vec2 velCenter(ivec2 c) {
  c = clamp(c, ivec2(0), uGrid - 1);
  vec4 a = texelFetch(uVel, c, 0);
  return vec2(0.5 * (a.x + texelFetch(uVel, c + ivec2(1, 0), 0).x),
              0.5 * (a.y + texelFetch(uVel, c + ivec2(0, 1), 0).y));
}
void main() {
  int arrow = gl_VertexID / 6, k = gl_VertexID % 6;
  vec2 p = (vec2(float(arrow % uCols), float(arrow / uCols)) + 0.5) * uStep;
  ivec2 ci = ivec2(p);
  vec4 C = texelFetch(uCells, clamp(ci, ivec2(0), uGrid - 1), 0);
  vec2 v = velCenter(ci);
  float sp = length(v);
  if (C.x < 0.5 || C.x > 1.5 || sp < 0.5 || ci.y >= uRowLimit) { vColor = vec4(0.0); gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 dir = v / sp, perp = vec2(-dir.y, dir.x);
  float L = min(uStep * 0.95, sp * uScale);
  vec2 tail = p - dir * L * 0.5, tip = p + dir * L * 0.5;
  float h = max(L * 0.35, 0.4);
  vec2 pts[6] = vec2[6](tail, tip, tip, tip - dir * h + perp * h * 0.6, tip, tip - dir * h - perp * h * 0.6);
  float curl = 0.5 * (velCenter(ci + ivec2(1, 0)).y - velCenter(ci - ivec2(1, 0)).y)
             - 0.5 * (velCenter(ci + ivec2(0, 1)).x - velCenter(ci - ivec2(0, 1)).x);
  float w = clamp(curl * uCurlScale, -1.0, 1.0);
  vec3 base = vec3(0.93);
  vec3 col = w > 0.0 ? mix(base, vec3(0.30, 0.75, 1.0), w) : mix(base, vec3(1.0, 0.55, 0.25), -w);
  vColor = vec4(col, 0.9);
  gl_Position = uCellToClip * vec4(pts[k], uZ, 1.0);
}`;

  const arrowsFS = header + `
in vec4 vColor;
out vec4 o;
void main() { o = vColor; }`;

  // ---------------------------------------------------------------- rendering

  // Soft kernel splat for the smooth water surface.
  const splatFS = header + `
flat in vec4 vP;
out vec4 o;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float d2 = dot(q, q);
  if (d2 > 1.0) discard;
  float w = 1.0 - d2;
  w = w * w * w;
  o = vec4(w, w * length(vP.zw), 0.0, 0.0);
}`;

  // Splat with material colour: attachment 0 as splatFS, attachment 1 = weight * (colour,
  // coverage) of everything that is not water. Only used while such materials are present.
  const splatTintVS = header + materials + `
uniform sampler2D uParticles;
uniform sampler2D uAttr;
uniform int uTexWidth;
uniform vec2 uTarget;
uniform vec2 uOffset;
uniform float uPointSize;
flat out vec4 vP;
flat out vec4 vC;
void main() {
  ivec2 c = ivec2(gl_VertexID % uTexWidth, gl_VertexID / uTexWidth);
  vec4 p = texelFetch(uParticles, c, 0);
  vec4 a = texelFetch(uAttr, c, 0);
  vP = p;
  vC = matColor(int(a.x + 0.5), a.y, a.z);
  gl_PointSize = uPointSize;
  if (p.x < 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  gl_Position = vec4((p.xy + uOffset) / uTarget * 2.0 - 1.0, 0.0, 1.0);
}`;

  const splatTintFS = header + `
flat in vec4 vP;
flat in vec4 vC;
layout(location = 0) out vec4 o;
layout(location = 1) out vec4 oT;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float d2 = dot(q, q);
  if (d2 > 1.0) discard;
  float w = 1.0 - d2;
  w = w * w * w;
  o = vec4(w, w * length(vP.zw), 0.0, 0.0);
  oT = vec4(vC.rgb * vC.a, vC.a) * w;
}`;

  const particleViewFS = header + materials + `
flat in vec4 vP;
flat in vec4 vA;
uniform float uSpeedScale;
out vec4 o;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float d2 = dot(q, q);
  if (d2 > 1.0) discard;
  float s = clamp(length(vP.zw) * uSpeedScale, 0.0, 1.0);
  vec3 col = mix(vec3(0.12, 0.42, 0.95), vec3(0.85, 0.97, 1.0), s);
  vec4 m = matColor(int(vA.x + 0.5), vA.y, vA.z);
  if (m.a > 0.0) col = m.rgb * (0.8 + 0.3 * s);
  o = vec4(col, 1.0 - smoothstep(0.55, 1.0, sqrt(d2)));
}`;

  // Alternative to splat + blur: build the same field from the grid's particle density with a
  // cubic B-spline (smooth, 16 taps). Output matches the splat units: (density, density * speed).
  const gridSplatFS = header + `
uniform sampler2D uDensity;   // cell (i,j) at texel (i,j)
uniform sampler2D uVel;       // face velocities
uniform ivec2 uGrid;
uniform vec2 uRes;            // target size
uniform float uScale;         // grid density -> splat units
out vec4 o;
vec4 bspline(float t) {
  float t2 = t * t, t3 = t2 * t, s = 1.0 - t;
  return vec4(s * s * s, 3.0 * t3 - 6.0 * t2 + 4.0, -3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0, t3) / 6.0;
}
float dens(ivec2 c) { return texelFetch(uDensity, clamp(c, ivec2(0), uGrid - 1), 0).r; }
void main() {
  vec2 cell = gl_FragCoord.xy / uRes * vec2(uGrid);
  vec2 g = cell - 0.5, f = floor(g), t = g - f;
  ivec2 i0 = ivec2(f) - 1;
  vec4 wx = bspline(t.x), wy = bspline(t.y);
  float d = 0.0;
  for (int j = 0; j < 4; j++) {
    float row = 0.0;
    for (int i = 0; i < 4; i++) row += wx[i] * dens(i0 + ivec2(i, j));
    d += wy[j] * row;
  }
  ivec2 c = clamp(ivec2(cell), ivec2(0), uGrid - 1);
  vec4 a = texelFetch(uVel, c, 0);
  float speed = length(vec2(0.5 * (a.x + texelFetch(uVel, c + ivec2(1, 0), 0).x),
                            0.5 * (a.y + texelFetch(uVel, c + ivec2(0, 1), 0).y)));
  o = vec4(d * uScale, d * uScale * speed, 0.0, 0.0);
}`;

  // Particle display ("Deeltjes" view): flat, or spread through the tank depth in 3D.
  const particleShowVS = header + hash + `
uniform sampler2D uParticles;
uniform sampler2D uAttr;
uniform int uTexWidth;
uniform mat4 uCellToClip;
uniform float uDepth;
uniform float uPointSize;
flat out vec4 vP;
flat out vec4 vA;
void main() {
  ivec2 c = ivec2(gl_VertexID % uTexWidth, gl_VertexID / uTexWidth);
  vec4 p = texelFetch(uParticles, c, 0);
  vP = p;
  vA = texelFetch(uAttr, c, 0);
  if (p.x < 0.0) { gl_PointSize = 1.0; gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  gl_Position = uCellToClip * vec4(p.xy, uDepth * rand(uint(gl_VertexID) * 5u + 1u), 1.0);
  gl_PointSize = max(1.5, uPointSize / gl_Position.w);
}`;

  // Colour map overlay (speed, pressure or temperature) and the material colour field, for
  // the composite and the aquarium.
  const overlays = `
uniform int uHeatMode;      // 0 off, 1 speed, 2 pressure, 3 temperature
uniform sampler2D uHVel;    // face velocities
uniform sampler2D uHP;      // pressure
uniform sampler2D uHAcc;    // cell sums (density, T / 100, ...)
uniform ivec2 uHGrid;
uniform float uHScale;
uniform sampler2D uTint;
uniform float uTintOn;
// Turbo colour map (polynomial fit by Google).
vec3 turbo(float x) {
  x = clamp(x, 0.0, 1.0);
  vec4 v4 = vec4(1.0, x, x * x, x * x * x);
  vec2 v2 = v4.zw * v4.z;
  return clamp(vec3(
    dot(v4, vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2(-152.94239396, 59.28637943)),
    dot(v4, vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2(4.27729857, 2.82956604)),
    dot(v4, vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2(-89.90310912, 27.34824973))), 0.0, 1.0);
}
float heatCell(ivec2 c) {
  c = clamp(c, ivec2(0), uHGrid - 1);
  if (uHeatMode == 1) {
    vec4 a = texelFetch(uHVel, c, 0);
    vec2 v = vec2(0.5 * (a.x + texelFetch(uHVel, c + ivec2(1, 0), 0).x), 0.5 * (a.y + texelFetch(uHVel, c + ivec2(0, 1), 0).y));
    return length(v) * uHScale;
  }
  if (uHeatMode == 2) return texelFetch(uHP, c, 0).r * uHScale;
  vec4 s = texelFetch(uHAcc, c, 0);
  float T = s.r > 0.05 ? s.g * 100.0 / s.r : 20.0;
  // 0..100 °C on the first half (water), 100..1100 °C on the second (lava).
  return T <= 100.0 ? T * 0.005 : 0.5 + 0.5 * clamp((T - 100.0) / 1000.0, 0.0, 1.0);
}
vec3 heatColor(vec2 cell) {
  vec2 g = cell - 0.5, f = floor(g), t = g - f;
  ivec2 i0 = ivec2(f);
  float v = mix(mix(heatCell(i0), heatCell(i0 + ivec2(1, 0)), t.x),
                mix(heatCell(i0 + ivec2(0, 1)), heatCell(i0 + ivec2(1, 1)), t.x), t.y);
  return turbo(v);
}
// Material colour (rgb) and how much of the fluid here is not water (a).
vec4 tintAt(vec2 uv, float dens) {
  if (uTintOn < 0.5) return vec4(0.0);
  vec4 t = texture(uTint, uv);
  return vec4(t.rgb / max(t.a, 1e-4), clamp(t.a / max(dens, 1e-4), 0.0, 1.0));
}
`;

  // Aquarium: ray-march the 2D simulation extruded through a glass tank of depth uDepth.
  // Every object is a 2D shape swept along z, so the march only follows the ray's xy path.
  const aquariumFS = header + machines + overlays + `
uniform sampler2D uSplat;
uniform sampler2D uObstacle;
uniform mat4 uInvVP;          // clip -> cell space
uniform vec2 uRes;
uniform vec2 uGridSize;
uniform float uDepth;
uniform float uThreshold;
uniform float uFoamSpeed;
uniform float uWallX;
uniform float uShowWater;
out vec4 o;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), f.x),
             mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), f.x), f.y);
}

float waterAt(vec2 p) { return uShowWater * texture(uSplat, p / uGridSize).r; }
float rockAt(vec2 p) { return texture(uObstacle, p / uGridSize).r; }
float machAt(vec2 p) { vec2 mv; return uMachCount > 0 ? machineSDF(p, mv) : 1e9; }
// 0 nothing, 1 rock, 2 machine, 3 wave paddle
int solidAt(vec2 p) {
  if (p.x < uWallX) return 3;
  if (rockAt(p) > 0.5) return 1;
  if (machAt(p) < 0.0) return 2;
  return 0;
}

// Blueprint room: deep blue, the table is drawing paper with a 2/10-cell grid.
vec3 room(vec3 ro, vec3 rd) {
  vec3 sky = mix(vec3(0.03, 0.08, 0.16), vec3(0.06, 0.15, 0.29), clamp(rd.y * 0.5 + 0.5, 0.0, 1.0));
  if (rd.y >= -1e-4) return sky;
  float t = -ro.y / rd.y;
  vec3 p = ro + rd * t;
  vec2 q = vec2(max(max(-p.x, p.x - uGridSize.x), 0.0), max(max(-p.z, p.z - uDepth), 0.0));
  float shadow = 1.0 - 0.55 * exp(-length(q) / (0.06 * uGridSize.y));
  vec2 g1 = abs(fract(p.xz / 2.0) - 0.5) * 2.0, g2 = abs(fract(p.xz / 10.0) - 0.5) * 10.0;
  float fade = exp(-t / (2.0 * uGridSize.y));   // fine lines would alias far away
  float grid = (1.0 - smoothstep(0.04, 0.12, min(g1.x, g1.y))) * 0.06 * fade + (1.0 - smoothstep(0.06, 0.2, min(g2.x, g2.y))) * 0.16;
  vec3 table = mix(vec3(0.07, 0.19, 0.36), vec3(0.55, 0.80, 1.0), grid);
  return mix(sky, table * shadow, exp(-t / (5.0 * uGridSize.y)));
}

// Outline of an extruded blueprint shape: on the front and back faces where the shape ends
// in xy (d = its field, 0 at the edge), on the side faces where the tank depth ends.
float bpEdge(vec3 p, vec3 n, float d) {
  return abs(n.z) > 0.5 ? 1.0 - smoothstep(0.15, 0.45, d) : 1.0 - smoothstep(0.0, 0.6, min(p.z, uDepth - p.z));
}

// Blueprint section: 45° hatching (on the side faces along the depth), bright outline.
vec3 rockColor(vec3 p, vec3 n, vec3 L) {
  vec2 q = abs(n.z) > 0.5 ? p.xy : vec2(p.x + p.y, p.z);
  vec3 c = vec3(0.09, 0.23, 0.40);
  float hatch = 1.0 - smoothstep(0.08, 0.2, abs(fract((q.x - q.y) / 1.6) - 0.5) * 1.6);
  c = mix(c, vec3(0.55, 0.80, 1.0), hatch * 0.55);
  c = mix(c, vec3(0.85, 0.95, 1.0), bpEdge(p, n, (rockAt(p.xy) - 0.5) * 2.0));
  return c * (0.7 + 0.3 * max(dot(n, L), 0.0));
}

void main() {
  vec2 ndc = gl_FragCoord.xy / uRes * 2.0 - 1.0;
  vec4 a = uInvVP * vec4(ndc, -1.0, 1.0), b = uInvVP * vec4(ndc, 1.0, 1.0);
  vec3 ro = a.xyz / a.w, rd = normalize(b.xyz / b.w - ro);
  rd = vec3(abs(rd.x) < 1e-6 ? 1e-6 : rd.x, abs(rd.y) < 1e-6 ? 1e-6 : rd.y, abs(rd.z) < 1e-6 ? 1e-6 : rd.z);
  vec3 bg = room(ro, rd);

  // Tank box.
  vec3 bmax = vec3(uGridSize, uDepth);
  vec3 ta = (vec3(0.0) - ro) / rd, tb = (bmax - ro) / rd;
  vec3 tmn = min(ta, tb), tmx = max(ta, tb);
  float t0 = max(max(tmn.x, tmn.y), tmn.z), t1 = min(min(tmx.x, tmx.y), tmx.z);
  if (t1 <= max(t0, 0.0)) { o = vec4(bg, 1.0); return; }
  vec3 n0 = t0 == tmn.x ? vec3(-sign(rd.x), 0.0, 0.0) : (t0 == tmn.y ? vec3(0.0, -sign(rd.y), 0.0) : vec3(0.0, 0.0, -sign(rd.z)));
  t0 = max(t0, 0.0);

  // March along the ray (steps of ~0.6 cell in the xy plane, at most 96).
  float dt = max(0.6 / max(length(rd.xy), 1e-4), (t1 - t0) / 96.0);
  int hit = 0;
  float th = t1;
  bool entry = false;
  for (int i = 0; i < 96; i++) {
    float t = t0 + float(i) * dt + 1e-3;
    if (t > t1) break;
    vec2 p = (ro + rd * t).xy;
    int sk = solidAt(p);
    if (sk > 0) { hit = 10 + sk; th = t; entry = i == 0; break; }
    if (waterAt(p) > uThreshold) { hit = 1; th = t; entry = i == 0; break; }
  }
  if (hit != 0 && !entry) {   // refine the surface
    float lo = th - dt, hi = th;
    for (int k = 0; k < 6; k++) {
      float mid = 0.5 * (lo + hi);
      vec2 p = (ro + rd * mid).xy;
      bool inside = hit == 1 ? waterAt(p) > uThreshold : solidAt(p) > 0;
      if (inside) hi = mid; else lo = mid;
    }
    th = hi;
  }
  vec3 hp = ro + rd * th;
  vec3 L = normalize(vec3(-0.35, 0.85, 0.45));

  // Seen through the tank: the gridded floor if the ray leaves through the bottom, else the room.
  vec3 pe = ro + rd * t1;
  vec2 fg = abs(fract(pe.xz / 10.0) - 0.5) * 10.0;
  vec3 behind = pe.y < 0.05
    ? mix(vec3(0.06, 0.15, 0.29), vec3(0.55, 0.80, 1.0), (1.0 - smoothstep(0.06, 0.2, min(fg.x, fg.y))) * 0.2)
    : bg * 0.8 + vec3(0.01, 0.02, 0.03);

  vec3 col = behind;
  vec2 e = vec2(1.0, 0.0);
  if (hit == 1) {
    vec2 gr = vec2(waterAt(hp.xy + e.xy) - waterAt(hp.xy - e.xy), waterAt(hp.xy + e.yx) - waterAt(hp.xy - e.yx));
    vec3 n = entry ? n0 : normalize(vec3(-gr, 1e-4));
    // Thickness of water along the ray (for colour and transparency).
    float thick = 0.0, tt = th;
    bool endsOnRock = false;
    for (int k = 0; k < 48; k++) {
      tt += dt;
      if (tt > t1) break;
      vec2 p = (ro + rd * tt).xy;
      if (solidAt(p) > 0) { endsOnRock = true; break; }
      if (waterAt(p) <= uThreshold) break;
      thick += dt;
    }
    vec3 back = endsOnRock ? rockColor(ro + rd * tt, vec3(0.0, 0.0, 1.0), L) : behind;
    float absorb = 1.0 - exp(-thick / (0.3 * uGridSize.y));
    vec3 wc = mix(vec3(0.16, 0.56, 0.84), vec3(0.02, 0.16, 0.40), absorb);
    vec4 sp = texture(uSplat, hp.xy / uGridSize);
    vec4 tn = tintAt(hp.xy / uGridSize, sp.r);
    float foam = smoothstep(uFoamSpeed * 0.6, uFoamSpeed * 1.6, sp.g / max(sp.r, 1e-4)) * 0.5 * (1.0 - tn.a);
    wc = mix(wc, vec3(0.86, 0.95, 1.0), foam);
    float diff = 0.75 + 0.25 * max(dot(n, L), 0.0);
    float spec = pow(max(dot(reflect(rd, n), L), 0.0), 48.0);
    float fres = 0.04 + 0.96 * pow(1.0 - max(dot(-rd, n), 0.0), 5.0);
    float opacity = clamp(0.5 + absorb, 0.0, 0.95);
    wc = mix(wc, tn.rgb, tn.a);
    opacity = mix(opacity, 0.97, tn.a);
    if (uHeatMode > 0) { wc = mix(wc, heatColor(hp.xy), 0.85); opacity = 0.95; }
    col = mix(back, wc * diff, opacity) + spec * 0.5 + fres * 0.12;
  } else if (hit == 11) {
    vec2 gr = vec2(rockAt(hp.xy + e.xy) - rockAt(hp.xy - e.xy), rockAt(hp.xy + e.yx) - rockAt(hp.xy - e.yx));
    vec3 n = entry || length(gr) < 1e-4 ? n0 : normalize(vec3(-gr, 1e-4));
    col = rockColor(hp, n, L);
  } else if (hit == 12) {
    vec2 gr = vec2(machAt(hp.xy + e.xy) - machAt(hp.xy - e.xy), machAt(hp.xy + e.yx) - machAt(hp.xy - e.yx));
    vec3 n = entry ? n0 : normalize(vec3(gr, 1e-4));
    float rim = bpEdge(hp, n, -machAt(hp.xy));
    col = mix(vec3(0.08, 0.20, 0.36), vec3(0.88, 0.96, 1.0), rim) * (0.7 + 0.3 * max(dot(n, L), 0.0));
  } else if (hit == 13) {
    col = mix(vec3(0.08, 0.20, 0.36), vec3(0.88, 0.96, 1.0), bpEdge(hp, n0, uWallX - hp.x)) * (0.7 + 0.3 * max(dot(n0, L), 0.0));
  }

  // Glass: faint tint, a reflection and bright edges where two faces meet.
  vec3 pg = ro + rd * t0;
  vec3 dd = min(pg, bmax - pg);
  float d1 = min(dd.x, min(dd.y, dd.z));
  float d2 = dd.x + dd.y + dd.z - d1 - max(dd.x, max(dd.y, dd.z));
  float edgeLine = 1.0 - smoothstep(0.25, 0.9, d2);
  float glassFres = 0.03 + 0.5 * pow(1.0 - abs(dot(rd, n0)), 4.0);
  col = mix(col, vec3(0.70, 0.82, 0.95), 0.05 + glassFres * 0.25) + edgeLine * vec3(0.25, 0.32, 0.4);
  o = vec4(col, 1.0);
}`;

  // Separable 9-tap Gaussian (linear-sampling trick) to merge the particle kernels.
  const blurFS = header + `
uniform sampler2D uSrc;
uniform vec2 uDir;   // one texel along the blur axis
out vec4 o;
void main() {
  vec2 uv = gl_FragCoord.xy / vec2(textureSize(uSrc, 0));
  vec4 c = texture(uSrc, uv) * 0.2270270270;
  c += (texture(uSrc, uv + uDir * 1.3846153846) + texture(uSrc, uv - uDir * 1.3846153846)) * 0.3162162162;
  c += (texture(uSrc, uv + uDir * 3.2307692308) + texture(uSrc, uv - uDir * 3.2307692308)) * 0.0702702703;
  o = c;
}`;

  // Depth below the water surface (0..1), once per splat texel instead of per screen pixel:
  // averaged over three neighbouring columns so steep surfaces (overhanging waves) do not
  // leave vertical seams. The composite reads it with linear filtering.
  const depthFS = header + `
uniform sampler2D uSplat;
uniform vec2 uGridSize;
uniform float uThreshold;
out vec4 o;
// Distance (cells) up to the water surface: march up in 2-cell steps until the field drops
// below the threshold, then interpolate between the last two taps so the distance is
// continuous (counting taps instead gives visible horizontal bands).
float distToSurface(vec2 uv) {
  float prev = texture(uSplat, uv).r;
  for (int k = 1; k <= 12; k++) {
    float v = texture(uSplat, uv + vec2(0.0, float(k) * 2.0 / uGridSize.y)).r;
    if (v < uThreshold) return (float(k - 1) + clamp((prev - uThreshold) / max(prev - v, 1e-4), 0.0, 1.0)) * 2.0;
    prev = v;
  }
  return 24.0;
}
void main() {
  vec2 uv = gl_FragCoord.xy / vec2(textureSize(uSplat, 0));
  if (texture(uSplat, uv).r < uThreshold * 0.5) { o = vec4(0.0); return; }
  float dx = 2.0 / uGridSize.x;
  float dist = (distToSurface(uv - vec2(dx, 0.0)) + distToSurface(uv) + distToSurface(uv + vec2(dx, 0.0))) / 3.0;
  o = vec4(smoothstep(0.0, 24.0, dist), 0.0, 0.0, 0.0);
}`;

  const compositeFS = header + machines + overlays + `
uniform sampler2D uSplat;
uniform sampler2D uDepth;   // depth below the surface, from depthFS
uniform sampler2D uObstacle;
uniform vec2 uRes;
uniform vec2 uGridSize;
uniform vec4 uView;     // visible window: offset and size in tank uv (zoom)
uniform float uThreshold;
uniform float uFoamSpeed;
uniform float uWallX;
uniform float uShowWater;
uniform float uKernel;   // splat radius in cells
uniform float uTime;
out vec4 o;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), f.x),
             mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), f.x), f.y);
}

// Blueprint paper: a fine grid every 2 cells and a bold one every 10.
vec3 background(vec2 uv) {
  vec3 c = mix(vec3(0.07, 0.19, 0.36), vec3(0.04, 0.11, 0.23), uv.y);
  vec2 cell = uv * uGridSize;
  vec2 g1 = abs(fract(cell / 2.0) - 0.5) * 2.0, g2 = abs(fract(cell / 10.0) - 0.5) * 10.0;
  float minor = 1.0 - smoothstep(0.04, 0.12, min(g1.x, g1.y));
  float major = 1.0 - smoothstep(0.06, 0.2, min(g2.x, g2.y));
  return mix(c, vec3(0.55, 0.80, 1.0), minor * 0.06 + major * 0.16);
}

// 1 near the floor, side walls and obstacles: there the splat kernels are cut off, so the
// density reads low and the water would seem to come loose from the wall.
float wallProximity(vec2 cell, vec2 uv) {
  float r = uKernel * 1.5;
  float w = 1.0 - smoothstep(0.0, r, cell.y);
  w = max(w, 1.0 - smoothstep(0.0, r, cell.x - uWallX));
  w = max(w, 1.0 - smoothstep(0.0, r, uGridSize.x - cell.x));
  vec2 o = uKernel / uGridSize;
  float ob = max(max(texture(uObstacle, uv + vec2(o.x, 0.0)).r, texture(uObstacle, uv - vec2(o.x, 0.0)).r),
                 max(texture(uObstacle, uv + vec2(0.0, o.y)).r, texture(uObstacle, uv - vec2(0.0, o.y)).r));
  vec2 mv;
  w = max(w, 1.0 - smoothstep(0.0, r, machineSDF(cell, mv)));
  return max(w, smoothstep(0.1, 0.5, ob));
}

void main() {
  vec2 uv = uView.xy + gl_FragCoord.xy / uRes * uView.zw;
  vec2 cell = uv * uGridSize;
  vec2 tx = 1.5 / vec2(textureSize(uSplat, 0));

  vec4 s = texture(uSplat, uv);
  float d = s.r;
  float wall = wallProximity(cell, uv);
  float thr = uThreshold * (1.0 - 0.45 * wall);
  vec2 grad = vec2(texture(uSplat, uv + vec2(tx.x, 0.0)).r - texture(uSplat, uv - vec2(tx.x, 0.0)).r,
                   texture(uSplat, uv + vec2(0.0, tx.y)).r - texture(uSplat, uv - vec2(0.0, tx.y)).r) / thr;

  float water = uShowWater * smoothstep(thr * 0.85, thr * 1.15, d);
  // 1 at the surface, 0 inside: surface detail only where it belongs.
  float surface = 1.0 - smoothstep(thr, thr * 2.2, d);
  vec3 bg = background(uv - grad * 0.005 * water * surface);
  vec3 col = bg;

  if (water > 0.0) {
    float depth = texture(uDepth, uv).r;
    vec3 wc = mix(vec3(0.16, 0.56, 0.84), vec3(0.02, 0.16, 0.40), depth);

    float speed = s.g / max(d, 1e-4);
    vec4 tn = tintAt(uv, d);
    float foam = smoothstep(uFoamSpeed * 0.6, uFoamSpeed * 1.6, speed) * (0.25 + 0.5 * surface) * (1.0 - tn.a);
    float rim = surface * (1.0 - wall);
    wc = mix(wc, vec3(0.86, 0.95, 1.0), clamp(foam + rim * 0.3 * (1.0 - tn.a), 0.0, 1.0));
    // Other materials: their own colour, a little darker deeper down.
    wc = mix(wc, tn.rgb * (1.0 - 0.25 * depth), tn.a);
    if (uHeatMode > 0) wc = mix(wc, heatColor(cell), 0.85);

    vec3 N = normalize(vec3(-grad * 0.6 * surface, 1.0));
    vec3 L = normalize(vec3(-0.4, 0.7, 0.6));
    float spec = pow(max(dot(reflect(-L, N), vec3(0.0, 0.0, 1.0)), 0.0), 24.0);
    wc = wc * (0.8 + 0.2 * dot(N, L)) + spec * 0.4 * surface;
    col = mix(bg, wc, water * mix(0.94, 1.0, tn.a));
  }

  float px = uGridSize.y * uView.w / uRes.y;   // cells per pixel

  // Obstacles: blueprint section, 45° hatching with a bright outline.
  float ob = texture(uObstacle, uv).r;
  float solid = smoothstep(0.42, 0.58, ob);
  if (solid > 0.0) {
    vec2 ot = 1.0 / uGridSize;
    vec2 og = vec2(texture(uObstacle, uv + vec2(ot.x, 0.0)).r - texture(uObstacle, uv - vec2(ot.x, 0.0)).r,
                   texture(uObstacle, uv + vec2(0.0, ot.y)).r - texture(uObstacle, uv - vec2(0.0, ot.y)).r);
    // Approximate signed distance to the edge in cells (< 0 inside).
    float rd = (0.5 - ob) / max(length(og) * 0.5, 0.05);
    vec3 rock = vec3(0.09, 0.23, 0.40);
    float hatch = 1.0 - smoothstep(0.08, 0.08 + px * 1.5, abs(fract((cell.x - cell.y) / 1.6) - 0.5) * 1.6);
    rock = mix(rock, vec3(0.55, 0.80, 1.0), hatch * 0.55);
    rock = mix(rock, vec3(0.85, 0.95, 1.0), 1.0 - smoothstep(px * 1.2, px * 2.6, -rd));
    col = mix(col, rock, solid);
  }

  // Machines: dark fill with a light outline.
  vec2 mvel;
  float md = machineSDF(cell, mvel);
  if (md < px) {
    vec3 metal = mix(vec3(0.08, 0.20, 0.36), vec3(0.88, 0.96, 1.0), smoothstep(-px * 2.8, -px * 1.0, md));
    col = mix(col, metal, 1.0 - smoothstep(-px, px, md));
  }

  // Wave paddle: outline only on its moving face.
  if (cell.x < uWallX) {
    col = mix(vec3(0.08, 0.20, 0.36), vec3(0.88, 0.96, 1.0), smoothstep(uWallX - px * 2.5, uWallX - px, cell.x));
  }

  o = vec4(col, 1.0);
}`;

  return {
    fullscreenVS, pointsVS, countVS, countFS, boundsVS, boundsFS,
    p2gVS, p2gFS, gridPrepFS, viscosityFS, divergenceFS, mgSmoothFS, mgRestrictFS, mgProlongFS, projectFS,
    rescaleParticlesFS, blitFS,
    particleUpdateFS, fillFS, brushFS, solidifyFS,
    splatFS, depthFS, splatTintVS, splatTintFS, gridSplatFS, blurFS, particleViewFS, particleShowVS, compositeFS, aquariumFS,
    diffuseUpdateFS, diffuseVS, diffuseFS, arrowsVS, arrowsFS,
  };
})();
