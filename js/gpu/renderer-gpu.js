'use strict';

// WebGPU renderer: the same pictures as renderer.js (WebGL), drawn from the WebGPU solver's
// storage buffers. Steps per frame:
//   fields   compute: grid buffers -> one rgba16float texture per cell (obstacle, density,
//            colour-map value, speed), so the draw passes can use filtered sampling
//   splat    particles as instanced quads (6 vertices each, indirect draw from the solver's
//            live count) into a soft density field (+ material colour), blurred x then y;
//            or the field straight from the grid density (gridSplat)
//   depth    2D: distance below the water surface at splat resolution
//   canvas   composite (2D) or aquarium ray march (half res, blitted), then particle dots
//            and flow arrows on top
// Texture convention: all textures hold rows "GL style" after sampling with S(): uv (0,0) is
// the bottom-left (cell 0,0), as in the WebGL shaders, so their code ports almost unchanged.
// fc = GL-style fragment coordinate (y up). diffuse = spray/foam/bubbles/steam as instanced quads.

const RENDER_WGSL = (() => {
  // Shared uniforms (one buffer per frame, 576 bytes; offsets in RendererGPU._writeUniforms).
  const frame = /* wgsl */`
struct F {
  cellToClip: mat4x4f, invVP: mat4x4f, arrowM: mat4x4f,
  grid: vec2f, res: vec2f,
  splatRes: vec2f, aqRes: vec2f,
  view: vec4f,
  threshold: f32, foamSpeed: f32, wallX: f32, showWater: f32,
  kernel: f32, heatMode: i32, tintOn: f32, depth: f32,
  pointSize: f32, speedScale: f32, gridScale: f32, pxPerCell: f32,
  heatScale: f32, machCount: u32, nx: i32, ny: i32,
  step: f32, cols: u32, arrowScale: f32, splatSize: f32,
  machA: array<vec4f, 8>, machB: array<vec4f, 8>,
}
@group(0) @binding(0) var<uniform> U: F;
`;

  const sample = /* wgsl */`
@group(0) @binding(1) var samp: sampler;
fn S(t: texture_2d<f32>, uv: vec2f) -> vec4f { return textureSampleLevel(t, samp, vec2f(uv.x, 1.0 - uv.y), 0.0); }
`;

  const fullscreen = /* wgsl */`
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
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

  const particle = /* wgsl */`
struct Particle { pv: vec4f, at: vec4f }
@group(0) @binding(1) var<storage, read> parts: array<Particle>;
fn corner(v: u32) -> vec2f {
  var c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  return c[v];
}
// Display colour (rgb) and coverage (a = 0 for water, which gets the water shading).
fn matColor(m: i32, T: f32, frozen: f32) -> vec4f {
  if (m == 0) { return vec4f(0.0); }
  if (m == 1) { return vec4f(0.86, 0.72, 0.20, 1.0); }
  if (m == 2) { return vec4f(0.80, 0.44, 0.05, 1.0); }
  if (m == 4) { return vec4f(0.82, 0.70, 0.46, 1.0); }
  let h = select(smoothstep(450.0, 1150.0, T), 0.0, frozen > 0.5);
  let glow = mix(vec3f(0.70, 0.10, 0.02), vec3f(1.7, 0.80, 0.18), h);
  return vec4f(mix(vec3f(0.17, 0.15, 0.14), glow, smoothstep(0.0, 0.2, h)), 1.0);
}
`;

  const machines = /* wgsl */`
fn sdBox(p: vec2f, b: vec2f) -> f32 { let d = abs(p) - b; return length(max(d, vec2f(0.0))) + min(max(d.x, d.y), 0.0); }
fn sdSeg(p: vec2f, a: vec2f, b: vec2f) -> f32 {
  let pa = p - a; let ba = b - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  return length(pa - ba * h);
}
// Distance to the nearest machine in cells (negative inside).
fn machineSDF(p: vec2f) -> f32 {
  var best = 1e9;
  for (var i = 0u; i < min(U.machCount, 8u); i++) {
    let A = U.machA[i]; let B = U.machB[i];
    let q = p - A.yz;
    var d: f32;
    if (A.x < 1.5) {
      let R = A.w; let lq = length(q);
      if (lq > R + 1.0) { d = lq - R; }
      else {
        d = lq - R * 0.22;
        let n = u32(B.z);
        for (var k = 0u; k < min(n, 8u); k++) {
          let a = B.x + 6.2831853 * f32(k) / f32(n);
          d = min(d, sdSeg(q, vec2f(0.0), vec2f(cos(a), sin(a)) * R) - B.w);
        }
      }
    } else {
      d = sdBox(q, vec2f(A.w, B.x));
    }
    best = min(best, d);
  }
  return best;
}
`;

  // Colour map and material colour (fields.b = colour-map value per cell, see fields).
  const overlays = /* wgsl */`
fn turbo(x0: f32) -> vec3f {
  let x = clamp(x0, 0.0, 1.0);
  let v4 = vec4f(1.0, x, x * x, x * x * x);
  let v2 = v4.zw * v4.z;
  return clamp(vec3f(
    dot(v4, vec4f(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2f(-152.94239396, 59.28637943)),
    dot(v4, vec4f(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2f(4.27729857, 2.82956604)),
    dot(v4, vec4f(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2f(-89.90310912, 27.34824973))), vec3f(0.0), vec3f(1.0));
}
fn heatColor(cell: vec2f) -> vec3f { return turbo(S(fieldsT, cell / U.grid).b); }
fn tintAt(uv: vec2f, dens: f32) -> vec4f {
  if (U.tintOn < 0.5) { return vec4f(0.0); }
  let t = S(tintT, uv);
  return vec4f(t.rgb / max(t.a, 1e-4), clamp(t.a / max(dens, 1e-4), 0.0, 1.0));
}
`;

  // ------------------------------------------------------------ grid -> fields texture

  const fields = frame + /* wgsl */`
@group(0) @binding(1) var<storage, read> obstacle: array<f32>;
@group(0) @binding(2) var<storage, read> sums: array<vec4f>;
@group(0) @binding(3) var<storage, read> velNew: array<vec4f>;
@group(0) @binding(4) var<storage, read> pr: array<f32>;
@group(0) @binding(5) var fieldsOut: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = vec2i(g.xy);
  if (c.x >= U.nx || c.y >= U.ny) { return; }
  let FW = U.nx + 1;
  let f = c.y * FW + c.x;
  let k = c.y * U.nx + c.x;
  let s = sums[f];
  let a = velNew[f];
  let speed = length(vec2f(0.5 * (a.x + velNew[f + 1].x), 0.5 * (a.y + velNew[f + FW].y)));
  var heat = 0.0;
  if (U.heatMode == 1) { heat = speed * U.heatScale; }
  else if (U.heatMode == 2) { heat = pr[k] * U.heatScale; }
  else if (U.heatMode == 3) {
    let T = select(20.0, s.y * 100.0 / s.x, s.x > 0.05);
    // 0..100 °C on the first half (water), 100..1100 °C on the second (lava).
    heat = select(0.5 + 0.5 * clamp((T - 100.0) / 1000.0, 0.0, 1.0), T * 0.005, T <= 100.0);
  }
  textureStore(fieldsOut, vec2i(c.x, U.ny - 1 - c.y), vec4f(obstacle[k], s.x, heat, speed));
}`;

  // ------------------------------------------------------------ splat

  // Soft kernel per particle; with `tint` also weight * (colour, coverage) of non-water.
  const splat = tint => frame + particle + /* wgsl */`
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) q: vec2f,
  @location(1) @interpolate(flat) speed: f32,
  @location(2) @interpolate(flat) col: vec4f,
}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> VO {
  let p = parts[n];
  let q = corner(v);
  var o: VO;
  o.q = q;
  o.speed = length(p.pv.zw);
  o.col = ${tint ? 'matColor(i32(p.at.x + 0.5), p.at.y, p.at.z)' : 'vec4f(0.0)'};
  o.pos = vec4f(p.pv.xy / U.grid * 2.0 - 1.0 + q * U.splatSize / U.splatRes, 0.0, 1.0);
  return o;
}
${tint ? `struct FO { @location(0) o: vec4f, @location(1) t: vec4f }
@fragment fn fs(i: VO) -> FO {
  let d2 = dot(i.q, i.q);
  if (d2 > 1.0) { discard; }
  var w = 1.0 - d2; w = w * w * w;
  var r: FO;
  r.o = vec4f(w, w * i.speed, 0.0, 0.0);
  r.t = vec4f(i.col.rgb * i.col.a, i.col.a) * w;
  return r;
}` : `@fragment fn fs(i: VO) -> @location(0) vec4f {
  let d2 = dot(i.q, i.q);
  if (d2 > 1.0) { discard; }
  var w = 1.0 - d2; w = w * w * w;
  return vec4f(w, w * i.speed, 0.0, 0.0);
}`}`;

  // Field from the grid density with a cubic B-spline (no blur needed). Same units as the splat.
  const gridSplat = frame + fullscreen + /* wgsl */`
@group(0) @binding(2) var fieldsT: texture_2d<f32>;
fn ld(c0: vec2i) -> vec4f {
  let c = clamp(c0, vec2i(0), vec2i(U.nx - 1, U.ny - 1));
  return textureLoad(fieldsT, vec2i(c.x, U.ny - 1 - c.y), 0);
}
fn bspline(t: f32) -> vec4f {
  let t2 = t * t; let t3 = t2 * t; let s = 1.0 - t;
  return vec4f(s * s * s, 3.0 * t3 - 6.0 * t2 + 4.0, -3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0, t3) / 6.0;
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fc = vec2f(pos.x, U.splatRes.y - pos.y);
  let cell = fc / U.splatRes * U.grid;
  let g = cell - 0.5; let f = floor(g); let t = g - f;
  let i0 = vec2i(f) - 1;
  let wx = bspline(t.x); let wy = bspline(t.y);
  var d = 0.0;
  for (var j = 0; j < 4; j++) {
    var row = 0.0;
    for (var i = 0; i < 4; i++) { row += wx[i] * ld(i0 + vec2i(i, j)).g; }
    d += wy[j] * row;
  }
  let speed = ld(vec2i(cell)).a;
  return vec4f(d * U.gridScale, d * U.gridScale * speed, 0.0, 0.0);
}`;

  // Separable 9-tap Gaussian (linear-sampling trick).
  const blur = fullscreen + sample + /* wgsl */`
@group(0) @binding(0) var<uniform> dir: vec4f;
@group(0) @binding(2) var src: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(src));
  let uv = vec2f(pos.x, size.y - pos.y) / size;
  let d = dir.xy;
  var c = S(src, uv) * 0.2270270270;
  c += (S(src, uv + d * 1.3846153846) + S(src, uv - d * 1.3846153846)) * 0.3162162162;
  c += (S(src, uv + d * 3.2307692308) + S(src, uv - d * 3.2307692308)) * 0.0702702703;
  return c;
}`;

  // Depth below the water surface (0..1) per splat texel, averaged over three columns.
  const depth = frame + fullscreen + sample + /* wgsl */`
@group(0) @binding(2) var splatT: texture_2d<f32>;
fn distToSurface(uv: vec2f) -> f32 {
  var prev = S(splatT, uv).r;
  for (var k = 1; k <= 12; k++) {
    let v = S(splatT, uv + vec2f(0.0, f32(k) * 2.0 / U.grid.y)).r;
    if (v < U.threshold) { return (f32(k - 1) + clamp((prev - U.threshold) / max(prev - v, 1e-4), 0.0, 1.0)) * 2.0; }
    prev = v;
  }
  return 24.0;
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(splatT));
  let uv = vec2f(pos.x, size.y - pos.y) / size;
  if (S(splatT, uv).r < U.threshold * 0.5) { return vec4f(0.0); }
  let dx = 2.0 / U.grid.x;
  let dist = (distToSurface(uv - vec2f(dx, 0.0)) + distToSurface(uv) + distToSurface(uv + vec2f(dx, 0.0))) / 3.0;
  return vec4f(smoothstep(0.0, 24.0, dist), 0.0, 0.0, 0.0);
}`;

  // ------------------------------------------------------------ flat view

  const composite = frame + fullscreen + sample + machines + overlays + /* wgsl */`
@group(0) @binding(2) var splatT: texture_2d<f32>;
@group(0) @binding(3) var depthT: texture_2d<f32>;
@group(0) @binding(4) var tintT: texture_2d<f32>;
@group(0) @binding(5) var fieldsT: texture_2d<f32>;

// Blueprint paper: a fine grid every 2 cells and a bold one every 10.
fn background(uv: vec2f) -> vec3f {
  let c = mix(vec3f(0.07, 0.19, 0.36), vec3f(0.04, 0.11, 0.23), uv.y);
  let cell = uv * U.grid;
  let g1 = abs(fract(cell / 2.0) - 0.5) * 2.0; let g2 = abs(fract(cell / 10.0) - 0.5) * 10.0;
  let minor = 1.0 - smoothstep(0.04, 0.12, min(g1.x, g1.y));
  let major = 1.0 - smoothstep(0.06, 0.2, min(g2.x, g2.y));
  return mix(c, vec3f(0.55, 0.80, 1.0), minor * 0.06 + major * 0.16);
}
fn obAt(uv: vec2f) -> f32 { return S(fieldsT, uv).r; }
// 1 near the floor, side walls and obstacles (the splat kernels are cut off there).
fn wallProximity(cell: vec2f, uv: vec2f) -> f32 {
  let r = U.kernel * 1.5;
  var w = 1.0 - smoothstep(0.0, r, cell.y);
  w = max(w, 1.0 - smoothstep(0.0, r, cell.x - U.wallX));
  w = max(w, 1.0 - smoothstep(0.0, r, U.grid.x - cell.x));
  let o = U.kernel / U.grid;
  let ob = max(max(obAt(uv + vec2f(o.x, 0.0)), obAt(uv - vec2f(o.x, 0.0))),
               max(obAt(uv + vec2f(0.0, o.y)), obAt(uv - vec2f(0.0, o.y))));
  w = max(w, 1.0 - smoothstep(0.0, r, machineSDF(cell)));
  return max(w, smoothstep(0.1, 0.5, ob));
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fc = vec2f(pos.x, U.res.y - pos.y);
  let uv = U.view.xy + fc / U.res * U.view.zw;
  let cell = uv * U.grid;
  let tx = 1.5 / vec2f(textureDimensions(splatT));

  let s = S(splatT, uv);
  let d = s.r;
  let wall = wallProximity(cell, uv);
  let thr = U.threshold * (1.0 - 0.45 * wall);
  let grad = vec2f(S(splatT, uv + vec2f(tx.x, 0.0)).r - S(splatT, uv - vec2f(tx.x, 0.0)).r,
                   S(splatT, uv + vec2f(0.0, tx.y)).r - S(splatT, uv - vec2f(0.0, tx.y)).r) / thr;
  let water = U.showWater * smoothstep(thr * 0.85, thr * 1.15, d);
  let surface = 1.0 - smoothstep(thr, thr * 2.2, d);
  let bg = background(uv - grad * 0.005 * water * surface);
  var col = bg;

  if (water > 0.0) {
    let depth = S(depthT, uv).r;
    var wc = mix(vec3f(0.16, 0.56, 0.84), vec3f(0.02, 0.16, 0.40), depth);
    let speed = s.g / max(d, 1e-4);
    let tn = tintAt(uv, d);
    let foam = smoothstep(U.foamSpeed * 0.6, U.foamSpeed * 1.6, speed) * (0.25 + 0.5 * surface) * (1.0 - tn.a);
    let rim = surface * (1.0 - wall);
    wc = mix(wc, vec3f(0.86, 0.95, 1.0), clamp(foam + rim * 0.3 * (1.0 - tn.a), 0.0, 1.0));
    wc = mix(wc, tn.rgb * (1.0 - 0.25 * depth), tn.a);
    if (U.heatMode > 0) { wc = mix(wc, heatColor(cell), 0.85); }
    let N = normalize(vec3f(-grad * 0.6 * surface, 1.0));
    let L = normalize(vec3f(-0.4, 0.7, 0.6));
    let spec = pow(max(dot(reflect(-L, N), vec3f(0.0, 0.0, 1.0)), 0.0), 24.0);
    wc = wc * (0.8 + 0.2 * dot(N, L)) + spec * 0.4 * surface;
    col = mix(bg, wc, water * mix(0.94, 1.0, tn.a));
  }

  let px = U.grid.y * U.view.w / U.res.y;   // cells per pixel

  // Obstacles: blueprint section, 45° hatching with a bright outline.
  let ob = obAt(uv);
  let solid = smoothstep(0.42, 0.58, ob);
  if (solid > 0.0) {
    let ot = 1.0 / U.grid;
    let og = vec2f(obAt(uv + vec2f(ot.x, 0.0)) - obAt(uv - vec2f(ot.x, 0.0)),
                   obAt(uv + vec2f(0.0, ot.y)) - obAt(uv - vec2f(0.0, ot.y)));
    let rd = (0.5 - ob) / max(length(og) * 0.5, 0.05);
    var rock = vec3f(0.09, 0.23, 0.40);
    let hatch = 1.0 - smoothstep(0.08, 0.08 + px * 1.5, abs(fract((cell.x - cell.y) / 1.6) - 0.5) * 1.6);
    rock = mix(rock, vec3f(0.55, 0.80, 1.0), hatch * 0.55);
    rock = mix(rock, vec3f(0.85, 0.95, 1.0), 1.0 - smoothstep(px * 1.2, px * 2.6, -rd));
    col = mix(col, rock, solid);
  }

  // Machines: dark fill with a light outline.
  let md = machineSDF(cell);
  if (md < px) {
    let metal = mix(vec3f(0.08, 0.20, 0.36), vec3f(0.88, 0.96, 1.0), smoothstep(-px * 2.8, -px * 1.0, md));
    col = mix(col, metal, 1.0 - smoothstep(-px, px, md));
  }

  // Wave paddle: outline only on its moving face.
  if (cell.x < U.wallX) {
    col = mix(vec3f(0.08, 0.20, 0.36), vec3f(0.88, 0.96, 1.0), smoothstep(U.wallX - px * 2.5, U.wallX - px, cell.x));
  }
  return vec4f(col, 1.0);
}`;

  // ------------------------------------------------------------ aquarium

  const aquarium = frame + fullscreen + sample + machines + overlays + /* wgsl */`
@group(0) @binding(2) var splatT: texture_2d<f32>;
@group(0) @binding(3) var tintT: texture_2d<f32>;
@group(0) @binding(4) var fieldsT: texture_2d<f32>;

fn waterAt(p: vec2f) -> f32 { return U.showWater * S(splatT, p / U.grid).r; }
fn rockAt(p: vec2f) -> f32 { return S(fieldsT, p / U.grid).r; }
fn machAt(p: vec2f) -> f32 { if (U.machCount > 0u) { return machineSDF(p); } return 1e9; }
// 0 nothing, 1 rock, 2 machine, 3 wave paddle
fn solidAt(p: vec2f) -> i32 {
  if (p.x < U.wallX) { return 3; }
  if (rockAt(p) > 0.5) { return 1; }
  if (machAt(p) < 0.0) { return 2; }
  return 0;
}
// Blueprint room: deep blue, the table is drawing paper with a 2/10-cell grid.
fn room(ro: vec3f, rd: vec3f) -> vec3f {
  let sky = mix(vec3f(0.03, 0.08, 0.16), vec3f(0.06, 0.15, 0.29), clamp(rd.y * 0.5 + 0.5, 0.0, 1.0));
  if (rd.y >= -1e-4) { return sky; }
  let t = -ro.y / rd.y;
  let p = ro + rd * t;
  let q = vec2f(max(max(-p.x, p.x - U.grid.x), 0.0), max(max(-p.z, p.z - U.depth), 0.0));
  let shadow = 1.0 - 0.55 * exp(-length(q) / (0.06 * U.grid.y));
  let g1 = abs(fract(p.xz / 2.0) - 0.5) * 2.0; let g2 = abs(fract(p.xz / 10.0) - 0.5) * 10.0;
  let fade = exp(-t / (2.0 * U.grid.y));
  let grid = (1.0 - smoothstep(0.04, 0.12, min(g1.x, g1.y))) * 0.06 * fade + (1.0 - smoothstep(0.06, 0.2, min(g2.x, g2.y))) * 0.16;
  let table = mix(vec3f(0.07, 0.19, 0.36), vec3f(0.55, 0.80, 1.0), grid);
  return mix(sky, table * shadow, exp(-t / (5.0 * U.grid.y)));
}
fn bpEdge(p: vec3f, n: vec3f, d: f32) -> f32 {
  if (abs(n.z) > 0.5) { return 1.0 - smoothstep(0.15, 0.45, d); }
  return 1.0 - smoothstep(0.0, 0.6, min(p.z, U.depth - p.z));
}
fn rockColor(p: vec3f, n: vec3f, L: vec3f) -> vec3f {
  let q = select(vec2f(p.x + p.y, p.z), p.xy, abs(n.z) > 0.5);
  var c = vec3f(0.09, 0.23, 0.40);
  let hatch = 1.0 - smoothstep(0.08, 0.2, abs(fract((q.x - q.y) / 1.6) - 0.5) * 1.6);
  c = mix(c, vec3f(0.55, 0.80, 1.0), hatch * 0.55);
  c = mix(c, vec3f(0.85, 0.95, 1.0), bpEdge(p, n, (rockAt(p.xy) - 0.5) * 2.0));
  return c * (0.7 + 0.3 * max(dot(n, L), 0.0));
}
fn nz(x: f32) -> f32 { return select(x, 1e-6, abs(x) < 1e-6); }

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let fc = vec2f(pos.x, U.aqRes.y - pos.y);
  let ndc = fc / U.aqRes * 2.0 - 1.0;
  let a = U.invVP * vec4f(ndc, -1.0, 1.0); let b = U.invVP * vec4f(ndc, 1.0, 1.0);
  let ro = a.xyz / a.w;
  var rd = normalize(b.xyz / b.w - ro);
  rd = vec3f(nz(rd.x), nz(rd.y), nz(rd.z));
  let bg = room(ro, rd);

  // Tank box.
  let bmax = vec3f(U.grid, U.depth);
  let ta = (vec3f(0.0) - ro) / rd; let tb = (bmax - ro) / rd;
  let tmn = min(ta, tb); let tmx = max(ta, tb);
  var t0 = max(max(tmn.x, tmn.y), tmn.z);
  let t1 = min(min(tmx.x, tmx.y), tmx.z);
  if (t1 <= max(t0, 0.0)) { return vec4f(bg, 1.0); }
  var n0 = vec3f(0.0, 0.0, -sign(rd.z));
  if (t0 == tmn.x) { n0 = vec3f(-sign(rd.x), 0.0, 0.0); } else if (t0 == tmn.y) { n0 = vec3f(0.0, -sign(rd.y), 0.0); }
  t0 = max(t0, 0.0);

  // March along the ray (steps of ~0.6 cell in the xy plane, at most 96).
  let dt = max(0.6 / max(length(rd.xy), 1e-4), (t1 - t0) / 96.0);
  var hit = 0;
  var th = t1;
  var entry = false;
  for (var i = 0; i < 96; i++) {
    let t = t0 + f32(i) * dt + 1e-3;
    if (t > t1) { break; }
    let p = (ro + rd * t).xy;
    let sk = solidAt(p);
    if (sk > 0) { hit = 10 + sk; th = t; entry = i == 0; break; }
    if (waterAt(p) > U.threshold) { hit = 1; th = t; entry = i == 0; break; }
  }
  if (hit != 0 && !entry) {   // refine the surface
    var lo = th - dt; var hi = th;
    for (var k = 0; k < 6; k++) {
      let mid = 0.5 * (lo + hi);
      let p = (ro + rd * mid).xy;
      var inside = solidAt(p) > 0;
      if (hit == 1) { inside = waterAt(p) > U.threshold; }
      if (inside) { hi = mid; } else { lo = mid; }
    }
    th = hi;
  }
  let hp = ro + rd * th;
  let L = normalize(vec3f(-0.35, 0.85, 0.45));

  // Seen through the tank: the gridded floor if the ray leaves through the bottom, else the room.
  let pe = ro + rd * t1;
  let fg = abs(fract(pe.xz / 10.0) - 0.5) * 10.0;
  var behind = bg * 0.8 + vec3f(0.01, 0.02, 0.03);
  if (pe.y < 0.05) { behind = mix(vec3f(0.06, 0.15, 0.29), vec3f(0.55, 0.80, 1.0), (1.0 - smoothstep(0.06, 0.2, min(fg.x, fg.y))) * 0.2); }

  var col = behind;
  let e = vec2f(1.0, 0.0);
  if (hit == 1) {
    let gr = vec2f(waterAt(hp.xy + e.xy) - waterAt(hp.xy - e.xy), waterAt(hp.xy + e.yx) - waterAt(hp.xy - e.yx));
    var n = normalize(vec3f(-gr, 1e-4));
    if (entry) { n = n0; }
    // Thickness of water along the ray (for colour and transparency).
    var thick = 0.0; var tt = th;
    var endsOnRock = false;
    for (var k = 0; k < 48; k++) {
      tt += dt;
      if (tt > t1) { break; }
      let p = (ro + rd * tt).xy;
      if (solidAt(p) > 0) { endsOnRock = true; break; }
      if (waterAt(p) <= U.threshold) { break; }
      thick += dt;
    }
    var back = behind;
    if (endsOnRock) { back = rockColor(ro + rd * tt, vec3f(0.0, 0.0, 1.0), L); }
    let absorb = 1.0 - exp(-thick / (0.3 * U.grid.y));
    var wc = mix(vec3f(0.16, 0.56, 0.84), vec3f(0.02, 0.16, 0.40), absorb);
    let sp = S(splatT, hp.xy / U.grid);
    let tn = tintAt(hp.xy / U.grid, sp.r);
    let foam = smoothstep(U.foamSpeed * 0.6, U.foamSpeed * 1.6, sp.g / max(sp.r, 1e-4)) * 0.5 * (1.0 - tn.a);
    wc = mix(wc, vec3f(0.86, 0.95, 1.0), foam);
    let diff = 0.75 + 0.25 * max(dot(n, L), 0.0);
    let spec = pow(max(dot(reflect(rd, n), L), 0.0), 48.0);
    let fres = 0.04 + 0.96 * pow(max(1.0 - max(dot(-rd, n), 0.0), 0.0), 5.0);
    var opacity = clamp(0.5 + absorb, 0.0, 0.95);
    wc = mix(wc, tn.rgb, tn.a);
    opacity = mix(opacity, 0.97, tn.a);
    if (U.heatMode > 0) { wc = mix(wc, heatColor(hp.xy), 0.85); opacity = 0.95; }
    col = mix(back, wc * diff, opacity) + spec * 0.5 + fres * 0.12;
  } else if (hit == 11) {
    let gr = vec2f(rockAt(hp.xy + e.xy) - rockAt(hp.xy - e.xy), rockAt(hp.xy + e.yx) - rockAt(hp.xy - e.yx));
    var n = n0;
    if (!entry && length(gr) >= 1e-4) { n = normalize(vec3f(-gr, 1e-4)); }
    col = rockColor(hp, n, L);
  } else if (hit == 12) {
    let gr = vec2f(machAt(hp.xy + e.xy) - machAt(hp.xy - e.xy), machAt(hp.xy + e.yx) - machAt(hp.xy - e.yx));
    var n = normalize(vec3f(gr, 1e-4));
    if (entry) { n = n0; }
    let rim = bpEdge(hp, n, -machAt(hp.xy));
    col = mix(vec3f(0.08, 0.20, 0.36), vec3f(0.88, 0.96, 1.0), rim) * (0.7 + 0.3 * max(dot(n, L), 0.0));
  } else if (hit == 13) {
    col = mix(vec3f(0.08, 0.20, 0.36), vec3f(0.88, 0.96, 1.0), bpEdge(hp, n0, U.wallX - hp.x)) * (0.7 + 0.3 * max(dot(n0, L), 0.0));
  }

  // Glass: faint tint, a reflection and bright edges where two faces meet.
  let pg = ro + rd * t0;
  let dd = min(pg, bmax - pg);
  let d1 = min(dd.x, min(dd.y, dd.z));
  let d2 = dd.x + dd.y + dd.z - d1 - max(dd.x, max(dd.y, dd.z));
  let edgeLine = 1.0 - smoothstep(0.25, 0.9, d2);
  let glassFres = 0.03 + 0.5 * pow(max(1.0 - abs(dot(rd, n0)), 0.0), 4.0);
  col = mix(col, vec3f(0.70, 0.82, 0.95), 0.05 + glassFres * 0.25) + edgeLine * vec3f(0.25, 0.32, 0.4);
  return vec4f(col, 1.0);
}`;

  // Half-resolution aquarium -> canvas (same orientation, no flip).
  const blit = frame + fullscreen + /* wgsl */`
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var src: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return textureSampleLevel(src, samp, pos.xy / U.res, 0.0);
}`;

  // ------------------------------------------------------------ on top

  // Particle dots ("Deeltjes" view): flat, or spread through the tank depth in 3D.
  // Clip z from the GL-style matrices (-w..w) is moved to WebGPU's 0..w.
  const particles = frame + particle + hash + /* wgsl */`
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) q: vec2f,
  @location(1) @interpolate(flat) speed: f32,
  @location(2) @interpolate(flat) col: vec4f,
}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> VO {
  let p = parts[n];
  let q = corner(v);
  var o: VO;
  o.q = q;
  o.speed = length(p.pv.zw);
  o.col = matColor(i32(p.at.x + 0.5), p.at.y, p.at.z);
  let c = U.cellToClip * vec4f(p.pv.xy, U.depth * rand(n * 5u + 1u), 1.0);
  let size = max(1.5, U.pointSize / c.w);
  o.pos = vec4f(c.xy + q * size / U.res * c.w, 0.5 * (c.z + c.w), c.w);
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let d2 = dot(i.q, i.q);
  if (d2 > 1.0) { discard; }
  let s = clamp(i.speed * U.speedScale, 0.0, 1.0);
  var col = mix(vec3f(0.12, 0.42, 0.95), vec3f(0.85, 0.97, 1.0), s);
  if (i.col.a > 0.0) { col = i.col.rgb * (0.8 + 0.3 * s); }
  return vec4f(col, 1.0 - smoothstep(0.55, 1.0, sqrt(d2)));
}`;

  // Spray, foam, bubbles and steam (port of diffuseVS/FS): one quad per slot, dead slots off-screen.
  const diffuse = frame + hash + /* wgsl */`
@group(0) @binding(1) var<storage, read> diff: array<vec4f>;
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) q: vec2f,
  @location(1) @interpolate(flat) info: vec2f,
}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) n: u32) -> VO {
  var o: VO;
  let A = diff[2u * n]; let B = diff[2u * n + 1u];
  o.info = B.xy;
  var corners = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0));
  let q = corners[v];
  o.q = q;
  if (B.x <= 0.0) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let size = select(select(select(1.2, 0.6, B.y < 2.5), 0.9, B.y < 1.5), 0.35, B.y < 0.5);
  // Steam puffs are capped in pixels, so zooming in does not make them fill the screen.
  let px = select(max(1.5, size * U.pxPerCell), clamp(size * U.pxPerCell, 1.5, 14.0), B.y > 2.5);
  let c = U.cellToClip * vec4f(A.xy, U.depth * rand(n * 7u + 3u), 1.0);
  o.pos = vec4f(c.xy + q * px / U.res * c.w, 0.5 * (c.z + c.w), c.w);
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let r = length(i.q);
  if (r > 1.0) { discard; }
  let fade = clamp(i.info.x, 0.0, 1.0);
  var a: f32;
  var col = vec3f(0.92, 0.97, 1.0);
  if (i.info.y < 0.5) { a = (1.0 - smoothstep(0.6, 1.0, r)) * 0.85; }                       // spray
  else if (i.info.y < 1.5) { let w = 1.0 - r * r; a = w * w * 0.55; }                       // foam
  else if (i.info.y < 2.5) { a = smoothstep(0.5, 0.75, r) * (1.0 - smoothstep(0.85, 1.0, r)) * 0.8; col = vec3f(0.75, 0.92, 1.0); }  // bubble
  else { let w = 1.0 - r * r; a = w * w * 0.4; col = vec3f(0.86, 0.88, 0.92); }             // steam
  return vec4f(col, a * fade);
}`;

  // One arrow per step x step block (6 vertices = 3 line segments), coloured by vorticity:
  // blue = counter-clockwise, orange = clockwise, white = little rotation.
  const arrows = frame + /* wgsl */`
@group(0) @binding(1) var<storage, read> velNew: array<vec4f>;
@group(0) @binding(2) var<storage, read> cells: array<vec4f>;
fn fi(c0: vec2i) -> i32 {
  let c = clamp(c0, vec2i(0), vec2i(U.nx - 1, U.ny - 1));
  return c.y * (U.nx + 1) + c.x;
}
fn velCenter(c: vec2i) -> vec2f {
  let f = fi(c);
  let a = velNew[f];
  return vec2f(0.5 * (a.x + velNew[f + 1].x), 0.5 * (a.y + velNew[f + U.nx + 1].y));
}
struct VO { @builtin(position) pos: vec4f, @location(0) col: vec4f }
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VO {
  var o: VO;
  let arrow = vi / 6u; let k = vi % 6u;
  let p = (vec2f(f32(arrow % U.cols), f32(arrow / U.cols)) + 0.5) * U.step;
  let ci = vec2i(p);
  let C = cells[fi(ci)];
  let v = velCenter(ci);
  let sp = length(v);
  if (C.x < 0.5 || C.x > 1.5 || sp < 0.5) { o.col = vec4f(0.0); o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let dir = v / sp; let perp = vec2f(-dir.y, dir.x);
  let L = min(U.step * 0.95, sp * U.arrowScale);
  let tail = p - dir * L * 0.5; let tip = p + dir * L * 0.5;
  let h = max(L * 0.35, 0.4);
  var pts = array<vec2f, 6>(tail, tip, tip, tip - dir * h + perp * h * 0.6, tip, tip - dir * h - perp * h * 0.6);
  let curl = 0.5 * (velCenter(ci + vec2i(1, 0)).y - velCenter(ci - vec2i(1, 0)).y)
           - 0.5 * (velCenter(ci + vec2i(0, 1)).x - velCenter(ci - vec2i(0, 1)).x);
  let w = clamp(curl * 0.25, -1.0, 1.0);
  let base = vec3f(0.93);
  var col = mix(base, vec3f(1.0, 0.55, 0.25), -w);
  if (w > 0.0) { col = mix(base, vec3f(0.30, 0.75, 1.0), w); }
  o.col = vec4f(col, 0.9);
  let c = U.arrowM * vec4f(pts[k], 0.0, 1.0);
  o.pos = vec4f(c.xy, 0.5 * (c.z + c.w), c.w);
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f { return i.col; }`;

  return { fields, splat: splat(false), splatTint: splat(true), gridSplat, blur, depth, composite, aquarium, blit, particles, diffuse, arrows };
})();

class RendererGPU {
  constructor(device, sim, canvas) {
    this.device = device;
    this.sim = sim;
    this.canvas = canvas;
    this.ctx = canvas.getContext('webgpu');
    if (!this.ctx) throw new Error('geen WebGPU-canvas');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    const BU = GPUBufferUsage;
    this.ubuf = device.createBuffer({ size: 576, usage: BU.UNIFORM | BU.COPY_DST, label: 'renderUniforms' });
    this.ua = new ArrayBuffer(576);
    this.uf = new Float32Array(this.ua); this.ui = new Int32Array(this.ua); this.uu = new Uint32Array(this.ua);
    this.dirX = device.createBuffer({ size: 16, usage: BU.UNIFORM | BU.COPY_DST, label: 'blurX' });
    this.dirY = device.createBuffer({ size: 16, usage: BU.UNIFORM | BU.COPY_DST, label: 'blurY' });

    const W = RENDER_WGSL, modules = new Map();
    const mod = (code, label) => {
      if (modules.has(code)) return modules.get(code);
      const m = device.createShaderModule({ code, label });
      if (m.getCompilationInfo) {
        m.getCompilationInfo().then(info => {
          for (const x of info.messages) if (x.type === 'error') console.error(`WGSL ${label}:${x.lineNum}:${x.linePos} ${x.message}`);
        });
      }
      modules.set(code, m);
      return m;
    };
    const add = { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } };
    const over = { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } };
    const rp = (name, targets, topology = 'triangle-list') => {
      const module = mod(W[name], name);
      return device.createRenderPipeline({
        layout: 'auto', label: name,
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets },
        primitive: { topology },
      });
    };
    this.pipe = {
      fields: device.createComputePipeline({ layout: 'auto', label: 'fields', compute: { module: mod(W.fields, 'fields'), entryPoint: 'main' } }),
      splat: rp('splat', [{ format: 'rg16float', blend: add }]),
      splatTint: rp('splatTint', [{ format: 'rg16float', blend: add }, { format: 'rgba16float', blend: add }]),
      gridSplat: rp('gridSplat', [{ format: 'rg16float' }]),
      blurRG: rp('blur', [{ format: 'rg16float' }]),
      blurRGBA: rp('blur', [{ format: 'rgba16float' }]),
      depth: rp('depth', [{ format: 'r16float' }]),
      composite: rp('composite', [{ format: this.format }]),
      aquarium: rp('aquarium', [{ format: 'rgba8unorm' }]),
      blit: rp('blit', [{ format: this.format }]),
      particles: rp('particles', [{ format: this.format, blend: over }]),
      diffuse: rp('diffuse', [{ format: this.format, blend: over }]),
      arrows: rp('arrows', [{ format: this.format, blend: over }], 'line-list'),
    };

    this.splat = null;
    this.splatScale = 0.35;   // splat buffer resolution relative to the canvas (in CSS pixels)
    this.pixelScale = 1;      // auto quality: fewer canvas pixels on high-DPI screens
    this.forceGrid = false;   // set by auto quality as an emergency step
    this.view2D = new View2D(sim, canvas);
    this.aquarium = null;
    this.settings = null;
    this.simB = null;         // solver buffers the sim bind groups were made for
    this.gs = null;           // bind groups on solver buffers
    this.tg = null;           // bind groups on render targets
    this.fieldsTex = null;
  }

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

  // Same sizes as Renderer.resize (WebGL).
  resize(force = false) {
    const sys = Math.min(window.devicePixelRatio || 1, 2);
    const dpr = sys > 1 ? Math.max(1, sys * this.pixelScale) : sys;
    const cw = this.canvas.clientWidth * Math.sqrt(sys), ch = this.canvas.clientHeight * Math.sqrt(sys);
    const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    const r = this.view2D.rect, z = this.settings && this.settings.view3d === 'aquarium' ? null : this.view2D.win;
    const zx = z ? Math.min(2, this.sim.nx / r.w) : 1, zy = z ? Math.min(2, this.sim.ny / r.h) : 1;
    const sw = Math.max(1, Math.round(cw * this.splatScale * zx));
    const sh = Math.max(1, Math.round(ch * this.splatScale * zy));
    if (this.canvas.width === w && this.canvas.height === h && this.splat && this.splat.w === sw && this.splat.h === sh && !force) return;
    this.canvas.width = w;
    this.canvas.height = h;
    if (this.splat) for (const t of [this.splat, this.blurTmp, this.tint, this.tintTmp, this.depth, this.aqTarget]) t.tex.destroy();
    const d = this.device, TU = GPUTextureUsage;
    const target = (tw, th, format, label) => {
      const tex = d.createTexture({ size: [tw, th], format, usage: TU.TEXTURE_BINDING | TU.RENDER_ATTACHMENT, label });
      return { w: tw, h: th, tex, view: tex.createView() };
    };
    this.splat = target(sw, sh, 'rg16float', 'splat');
    this.blurTmp = target(sw, sh, 'rg16float', 'blurTmp');
    this.tint = target(sw, sh, 'rgba16float', 'tint');
    this.tintTmp = target(sw, sh, 'rgba16float', 'tintTmp');
    this.depth = target(sw, sh, 'r16float', 'depth');
    this.aqTarget = target(Math.max(1, Math.ceil(w / 2)), Math.max(1, Math.ceil(h / 2)), 'rgba8unorm', 'aquarium');
    d.queue.writeBuffer(this.dirX, 0, new Float32Array([1 / sw, 0, 0, 0]));
    d.queue.writeBuffer(this.dirY, 0, new Float32Array([0, 1 / sh, 0, 0]));
    this.tg = null;
  }

  _group(pipe, list, label) {
    const entries = [];
    list.forEach((r, i) => {
      if (r) entries.push({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r });
    });
    return this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries, label });
  }

  // Bind groups on the solver's buffers (new after init/rescale: new buffers, maybe a new size).
  _buildSimGroups() {
    const sim = this.sim, b = sim.b, P = this.pipe, G = (p, l, n) => this._group(p, l, n);
    this.simB = b;
    if (!this.fieldsTex || this.fieldsTex.width !== sim.nx || this.fieldsTex.height !== sim.ny) {
      if (this.fieldsTex) this.fieldsTex.destroy();
      const TU = GPUTextureUsage;
      this.fieldsTex = this.device.createTexture({ size: [sim.nx, sim.ny], format: 'rgba16float', usage: TU.STORAGE_BINDING | TU.TEXTURE_BINDING, label: 'fields' });
      this.fieldsView = this.fieldsTex.createView();
      this.tg = null;
    }
    const u = this.ubuf;
    this.gs = {
      fields: G(P.fields, [u, b.obstacle, b.sums, b.velNew, b.p0, this.fieldsView], 'fields'),
      splat: b.parts.map(p => G(P.splat, [u, p], 'splat')),
      splatTint: b.parts.map(p => G(P.splatTint, [u, p], 'splatTint')),
      particles: b.parts.map(p => G(P.particles, [u, p], 'particles')),
      arrows: G(P.arrows, [u, b.velNew, b.cells], 'arrows'),
      diffuse: b.diff ? G(P.diffuse, [u, b.diff], 'diffuse') : null,
    };
  }

  // Bind groups on the render targets (new after a resize).
  _buildTargetGroups() {
    const P = this.pipe, G = (p, l, n) => this._group(p, l, n), u = this.ubuf, s = this.sampler, F = this.fieldsView;
    this.tg = {
      blurX: G(P.blurRG, [this.dirX, s, this.splat.view], 'blurX'),
      blurY: G(P.blurRG, [this.dirY, s, this.blurTmp.view], 'blurY'),
      tintX: G(P.blurRGBA, [this.dirX, s, this.tint.view], 'tintX'),
      tintY: G(P.blurRGBA, [this.dirY, s, this.tintTmp.view], 'tintY'),
      gridSplat: G(P.gridSplat, [u, null, F], 'gridSplat'),
      depth: G(P.depth, [u, s, this.splat.view], 'depth'),
      composite: G(P.composite, [u, s, this.splat.view, this.depth.view, this.tint.view, F], 'composite'),
      aquarium: G(P.aquarium, [u, s, this.splat.view, this.tint.view, F], 'aquarium'),
      blit: G(P.blit, [u, s, this.aqTarget.view], 'blit'),
    };
  }

  static _att(view) {
    return { view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } };
  }

  // One full-screen triangle into `view`.
  _fullscreen(enc, pipe, group, view) {
    const pass = enc.beginRenderPass({ colorAttachments: [RendererGPU._att(view)] });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
  }

  render(settings) {
    const sim = this.sim, d = this.device, P = this.pipe;
    if (!sim.b) return;
    this.settings = settings;
    const view = this.view;
    view.update();
    if (!this.splat) this.resize();
    if (this.simB !== sim.b) this._buildSimGroups();
    if (!this.tg) this._buildTargetGroups();
    const gs = this.gs, tg = this.tg;

    const R = Renderer.SPLAT_RADIUS;
    const threshold = 0.3 * Math.PI * R * R;
    const showWater = settings.view === 'water';
    const tinted = sim.hasTint;
    const W = this.canvas.width, H = this.canvas.height;
    const pxPerCell = view.scale(sim.nx / 2, sim.ny / 2, W, H);
    const arrows = settings.flow && sim.supports.flow ? this._arrowGrid(pxPerCell) : null;
    this._writeUniforms(settings, view, threshold, showWater, tinted, pxPerCell, arrows);

    const enc = d.createCommandEncoder();
    // Grid buffers -> fields texture (obstacles and colour map are always drawn).
    const cp = enc.beginComputePass();
    cp.setPipeline(P.fields);
    cp.setBindGroup(0, gs.fields);
    cp.dispatchWorkgroups(Math.ceil(sim.nx / 8), Math.ceil(sim.ny / 8));
    cp.end();

    const pi = Math.max(0, sim.b.parts.indexOf(sim.particles));
    if (showWater && (settings.waterRender === 'grid' || this.forceGrid) && !tinted) {
      this._fullscreen(enc, P.gridSplat, tg.gridSplat, this.splat.view);
    } else if (showWater) {
      const att = [RendererGPU._att(this.splat.view)];
      if (tinted) att.push(RendererGPU._att(this.tint.view));
      const pass = enc.beginRenderPass({ colorAttachments: att });
      pass.setPipeline(tinted ? P.splatTint : P.splat);
      pass.setBindGroup(0, (tinted ? gs.splatTint : gs.splat)[pi]);
      pass.drawIndirect(sim.args, 16);
      pass.end();
      this._fullscreen(enc, P.blurRG, tg.blurX, this.blurTmp.view);
      this._fullscreen(enc, P.blurRG, tg.blurY, this.splat.view);
      if (tinted) {
        this._fullscreen(enc, P.blurRGBA, tg.tintX, this.tintTmp.view);
        this._fullscreen(enc, P.blurRGBA, tg.tintY, this.tint.view);
      }
    }
    if (showWater && !view.is3D) this._fullscreen(enc, P.depth, tg.depth, this.depth.view);
    if (view.is3D) this._fullscreen(enc, P.aquarium, tg.aquarium, this.aqTarget.view);

    const pass = enc.beginRenderPass({ colorAttachments: [RendererGPU._att(this.ctx.getCurrentTexture().createView())] });
    pass.setPipeline(view.is3D ? P.blit : P.composite);
    pass.setBindGroup(0, view.is3D ? tg.blit : tg.composite);
    pass.draw(3);
    if (!showWater) {
      pass.setPipeline(P.particles);
      pass.setBindGroup(0, gs.particles[pi]);
      pass.drawIndirect(sim.args, 16);
    }
    if (settings.spray && gs.diffuse) {
      pass.setPipeline(P.diffuse);
      pass.setBindGroup(0, gs.diffuse);
      pass.draw(6, sim.diffuseCount);
    }
    if (arrows && arrows.count > 0) {
      pass.setPipeline(P.arrows);
      pass.setBindGroup(0, gs.arrows);
      pass.draw(arrows.count * 6);
    }
    pass.end();
    d.queue.submit([enc.finish()]);
  }

  // One arrow per block of `step` cells, about 40 px apart on screen.
  _arrowGrid(pxPerCell) {
    const sim = this.sim;
    const step = Math.max(3, Math.round((40 * Math.min(window.devicePixelRatio || 1, 2)) / pxPerCell));
    const cols = Math.floor(sim.nx / step), rows = Math.floor(sim.ny / step);
    return { step, cols, count: cols * rows };
  }

  // Offsets (in 4-byte words) follow struct F in RENDER_WGSL.
  _writeUniforms(settings, view, threshold, showWater, tinted, pxPerCell, arrows) {
    const sim = this.sim, f = this.uf, i = this.ui, u = this.uu, R = Renderer.SPLAT_RADIUS;
    const cpm = sim.cellsPerMeter, W = this.canvas.width, H = this.canvas.height;
    const depth = view.is3D ? view.depth : 0;
    const wCenter = view.is3D ? Mat4.transform(view.vp, sim.nx / 2, sim.ny / 2, depth / 2)[3] : 1;
    f.set(view.is3D ? view.vp : view.cellToClip, 0);
    if (view.is3D) f.set(view.invVP, 16);
    f.set(view.is3D ? view.frontToClip : view.cellToClip, 32);
    f[48] = sim.nx; f[49] = sim.ny; f[50] = W; f[51] = H;
    f[52] = this.splat.w; f[53] = this.splat.h; f[54] = this.aqTarget.w; f[55] = this.aqTarget.h;
    if (view.is3D) { f[56] = 0; f[57] = 0; f[58] = 1; f[59] = 1; }
    else {
      const r = view.rect;
      f[56] = r.x / sim.nx; f[57] = r.y / sim.ny; f[58] = r.w / sim.nx; f[59] = r.h / sim.ny;
    }
    f[60] = threshold; f[61] = 2.5 * cpm; f[62] = sim.wave.x; f[63] = showWater ? 1 : 0;
    const mode = { speed: 1, pressure: 2, temp: 3 }[settings.heatmap] || 0;
    f[64] = R; i[65] = mode; f[66] = tinted ? 1 : 0; f[67] = depth;
    f[68] = Math.max(2, 0.8 * pxPerCell) * wCenter; f[69] = 1 / (4 * cpm); f[70] = Math.PI * R * R / 4; f[71] = pxPerCell;
    // Speed: 0..4 m/s. Pressure: 0..the hydrostatic pressure at the bottom of a full tank.
    f[72] = mode === 1 ? 1 / (4 * cpm) : mode === 2 ? 1 / (Math.max(settings.gravity, 1) * cpm * sim.ny) : 1;
    const m = sim.machUniforms;
    u[73] = Math.min(8, m.uMachCount); i[74] = sim.nx; i[75] = sim.ny;
    f[76] = arrows ? arrows.step : 1; u[77] = arrows ? Math.max(1, arrows.cols) : 1;
    f[78] = (arrows ? arrows.step : 1) / (2 * cpm); f[79] = 2 * R * this.splat.h / sim.ny;
    f.set(m.uMachA.subarray(0, 32), 80);
    f.set(m.uMachB.subarray(0, 32), 112);
    this.device.queue.writeBuffer(this.ubuf, 0, this.ua);
  }
}
