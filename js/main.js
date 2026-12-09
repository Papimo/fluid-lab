'use strict';

(async () => {
  let canvas = document.getElementById('gl');
  const overlay = document.getElementById('overlay');
  const panel = document.getElementById('panel');
  const topbar = document.getElementById('topbar');
  const stage = document.getElementById('stage');
  const errorBox = document.getElementById('error');

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
    panel.hidden = true;
    topbar.hidden = true;
    console.error(msg);
  }

  const settings = {
    tool: 'push',
    shape: 'free',       // free | line | rect | circle | ramp
    snap: 0,             // snap grid in cells (0 = off)
    machine: 'wheel',    // wheel | pump | gate | slider | plate
    brushSize: 3,
    fluid: 'water',      // what faucets and the water tool make: water | oil | honey | lava | sand
    fluidTemp: 20,       // °C (lava is always hot)
    viscWater: 0,        // viscosity per fluid, 0..1
    viscOil: 0.3,
    viscHoney: 0.8,
    viscLava: 0.7,
    heatMode: 'hot',     // heater tool: hot | boil | cold
    heatmap: 'off',      // colour map: off | speed | pressure | temp
    soundOn: true,
    volume: 0.5,
    // Volume per sound, 0..1 (0 = off): see LabAudio.
    sndFlow: 1, sndPour: 1, sndSlosh: 1, sndSplash: 1, sndBoil: 1, sndDrops: 1,
    faucetsOn: true,
    flowSpeed: 2.0,      // m/s
    flowWidth: 0.15,     // m
    waveOn: false,
    waveMode: 'regular', // 'regular' | 'groups'
    waveStroke: 0.22,    // m
    wavePeriod: 1.4,     // s
    gravity: 9.81,       // m/s²
    flip: 0.96,
    pressureIters: 30,   // light mode (Gauss-Seidel iterations)
    pressureCycles: 1,   // GPU mode (multigrid V-cycles per substep)
    substeps: 2,
    autoQuality: true,
    view: 'water',
    spray: 1,            // 0 off, 1 some, 2 lots
    waterRender: 'particles',   // water field from 'particles' (splat + blur) or the 'grid'
    view3d: '2d',        // '2d' side view or 'aquarium' (glass tank, orbit camera)
    aqYaw: -28,          // aquarium camera, degrees
    aqPitch: 18,
    aqZoom: 1,
    aqDepth: 0.35,       // tank depth relative to its height
    flow: false,         // flow arrows
    resolution: 120,
    tankWidth: 1,        // tank 1x/2x/3x as wide as the screen shape (scenario default, own choice)
    tankHeight: 1,       // tank 1x/2x/3x as high (3/6/9 m, same cells per metre; scenario default, own choice)
    paused: false,
    // Limits (performance dashboard)
    fpsLimit: 0,         // 0 = no limit
    maxParticles: 0,     // 0 = texture capacity
    renderScale: 0.35,   // water render buffer relative to the screen
    showDash: false,
    sidebar: true,       // settings sheet over the right edge of the field
    eco: false,          // "Zuinig": less energy (fps cap, no glass/spray, smaller render buffer)
  };
  // Defaults for a 1x scene; applyPreset scales them with the tank height.
  const BASE = { waveStroke: settings.waveStroke, wavePeriod: settings.wavePeriod, flowWidth: settings.flowWidth, flowSpeed: settings.flowSpeed };
  try { settings.sidebar = localStorage.getItem('lab.sidebar') !== '0'; } catch (e) { /* no storage */ }
  panel.hidden = !settings.sidebar;
  try { settings.eco = localStorage.getItem('lab.eco') === '1'; } catch (e) { /* no storage */ }

  // ------------------------------------------------------------ backend: WebGPU, WebGL2 or light

  // Wanted backend: ?webgpu / ?webgl / ?lite in the URL, else the remembered choice, else
  // WebGPU. Whatever is missing falls through to the next one: WebGPU -> WebGL2 -> light.
  const BACKENDS = ['webgpu', 'webgl', 'lite'];
  const BACKEND_NAME = { webgpu: 'WebGPU', webgl: 'WebGL', lite: 'Lichte modus' };
  const query = location.search;
  let wanted = BACKENDS.find(b => new RegExp(`[?&]${b}\\b`).test(query)) || null;
  if (!wanted) { try { wanted = localStorage.getItem('lab.backend'); } catch (e) { /* no storage */ } }
  if (!BACKENDS.includes(wanted)) wanted = 'webgpu';
  let backend = wanted, backendReason = '', gpuName = '';
  let gl = null, caps = null, gpuDevice = null;

  async function initWebGPU() {
    if (!navigator.gpu) return 'geen WebGPU';
    if (typeof FluidSimGPU === 'undefined' || typeof RendererGPU === 'undefined') return 'WebGPU-versie in aanbouw';
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return 'geen WebGPU-adapter';
      const info = adapter.info || {};
      gpuName = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'WebGPU-adapter';
      gpuDevice = await adapter.requestDevice({ requiredLimits: FluidSimGPU.limits(adapter) });
      gpuDevice.lost.then(e => { if (e.reason !== 'destroyed') showError(`De WebGPU-verbinding is verloren gegaan (${e.message}). Herlaad de pagina.`); });
      return '';
    } catch (err) {
      console.error(err);
      return 'WebGPU faalde';
    }
  }

  function initWebGL() {
    gl = canvas.getContext('webgl2', {
      alpha: false, antialias: false, depth: false, stencil: false,
      premultipliedAlpha: false, powerPreference: 'high-performance',
    });
    if (!gl) return 'geen WebGL2';
    if (!gl.getExtension('EXT_color_buffer_float')) return 'geen float-textures';
    caps = { floatBlend: !!gl.getExtension('EXT_float_blend'), maxPointSize: gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1] };
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    gpuName = gl.getParameter(dbg ? dbg.UNMASKED_RENDERER_WEBGL : gl.RENDERER) || '';
    GLU.dedupe(gl);
    return '';
  }

  // Falls back one step and remembers why (the first reason is the one shown).
  function fallBack(reason, to) {
    if (reason && !backendReason) backendReason = reason;
    backend = to;
  }
  if (backend === 'webgpu') {
    const r = await initWebGPU();
    if (r) fallBack(r, 'webgl');
  }
  if (backend === 'webgl') {
    const r = initWebGL();
    if (r) fallBack(r, 'lite');
  }
  if (wanted === 'lite' && !backendReason) backendReason = 'gekozen';
  let lite = backend === 'lite';

  // Status text for the mode, when it is not the one that was wanted.
  const modeStatus = () => lite ? `Lichte modus (${backendReason || 'gekozen'})`
    : backend !== wanted ? `${BACKEND_NAME[backend]} (${backendReason})` : '';

  // A canvas that already has a WebGL/WebGPU context cannot give another kind: swap in a fresh element.
  function freshCanvas() {
    const c = canvas.cloneNode(false);
    canvas.replaceWith(c);
    canvas = c;
    gl = null;
  }

  let sim, renderer, ui, history, dashboard, audio;
  let preset = 'sea';
  let challenge = null;   // running LabChallenge (optional assignment), or null

  function create() {
    if (backend === 'webgpu') {
      try {
        sim = new FluidSimGPU(gpuDevice, settings);
        renderer = new RendererGPU(gpuDevice, sim, canvas);
        return;
      } catch (err) {
        console.error(err);
        if (gpuDevice) gpuDevice.destroy();
        gpuDevice = null;
        freshCanvas();
        const r = initWebGL();
        fallBack('WebGPU-modus faalde', r ? 'lite' : 'webgl');
      }
    }
    if (backend === 'webgl') {
      try {
        sim = new FluidSim(gl, caps, settings);
        renderer = new Renderer(gl, caps, sim, canvas);
        gl.bindVertexArray(gl.createVertexArray());   // attribute-less drawing
        return;
      } catch (err) {
        console.error(err);
        fallBack('GPU-modus faalde', 'lite');
        freshCanvas();
      }
    } else if (gl) {
      freshCanvas();
    }
    lite = true;
    gpuName = 'CPU';
    sim = new LiteSim(settings);
    renderer = new LiteRenderer(sim, canvas);
  }

  // Grid size for the shape of the stage (the whole window) times the tank width and height.
  // `resolution` = rows per 3 m. Light mode uses a coarser grid so the CPU keeps up.
  function gridSize() {
    const aspect = stage.clientWidth / Math.max(1, stage.clientHeight);
    // Light mode keeps at most ~90 rows in all (coarser per metre in a high tank).
    const rows = lite
      ? Math.max(24, Math.min(72, Math.floor(90 / settings.tankHeight), Math.round(settings.resolution * 0.45)))
      : settings.resolution;
    // Too wide for the cap: fewer rows per metre (coarser), so the tank keeps its shape.
    const cap = backend === 'webgpu' ? 1536 : 768;
    const r = Math.min(rows, Math.floor(cap / (aspect * settings.tankWidth)));
    return [Math.max(32, Math.round(r * aspect * settings.tankWidth)), r * settings.tankHeight];
  }

  // A fresh scene takes the current shape of the stage (e.g. after a window resize); while a
  // scene runs, the tank keeps its shape and is letterboxed instead.
  function refitGrid() {
    const [nx, ny] = gridSize();
    if (Math.abs(nx - sim.nx) <= 1 && ny === sim.ny) return;
    sim.init(nx, ny);
    history.reset();
  }

  // 2D zoom: the canvases show a window on the tank. zoom 1 = the whole tank fits (letterboxed);
  // above 1 the canvases grow to the stage and the window shrinks. cx/cy = window centre (0..1).
  const cam = { zoom: 1, cx: 0.5, cy: 0.5 };
  const ZOOM_STEP = 1.5;
  const zoomable = () => !lite && settings.view3d !== 'aquarium';
  const fitScale = () => Math.min(stage.clientWidth / sim.nx, stage.clientHeight / sim.ny);
  // Zoom at which the tank fills the stage without bars (for wide tanks: the full height).
  const coverZoom = () => Math.max(stage.clientWidth / sim.nx, stage.clientHeight / sim.ny) / fitScale();
  const maxZoom = () => Math.max(4, coverZoom() * 3);

  // Canvases at the window's aspect ratio, centred in the stage (no stretching).
  function fitCanvas() {
    const W = stage.clientWidth, H = stage.clientHeight;
    if (!sim || !sim.nx || !W || !H) return;
    const zoom = zoomable() ? cam.zoom : 1;
    const sc = fitScale() * zoom;   // css px per cell
    const vw = Math.min(sim.nx, W / sc), vh = Math.min(sim.ny, H / sc);
    const ox = Math.max(0, Math.min(sim.nx - vw, cam.cx * sim.nx - vw / 2));
    const oy = Math.max(0, Math.min(sim.ny - vh, cam.cy * sim.ny - vh / 2));
    cam.cx = (ox + vw / 2) / sim.nx;
    cam.cy = (oy + vh / 2) / sim.ny;
    const whole = vw >= sim.nx - 1e-6 && vh >= sim.ny - 1e-6;
    if (renderer.view2D) renderer.view2D.win = whole ? null : { x: ox, y: oy, w: vw, h: vh };
    else renderer.view.win = null;
    document.body.classList.toggle('zoomed', !whole);
    document.body.classList.toggle('zoomed-y', vh < sim.ny - 1e-6);
    const w = vw * sc, h = vh * sc;
    for (const c of [canvas, overlay]) {
      Object.assign(c.style, { width: `${w}px`, height: `${h}px`, left: `${(W - w) / 2}px`, top: `${(H - h) / 2}px` });
    }
    renderer.resize();
    ui.resize();
  }

  // Zoom buttons (2D only): in/out around the window centre, fit, and pan by a quarter window.
  function zoomAction(name) {
    if (!zoomable()) return;
    const r = renderer.view2D.rect, dx = r.w / sim.nx / 4, dy = r.h / sim.ny / 4;
    if (name === 'zoomIn') cam.zoom = Math.min(maxZoom(), cam.zoom * ZOOM_STEP);
    else if (name === 'zoomOut') cam.zoom = Math.max(1, cam.zoom / ZOOM_STEP);
    else if (name === 'zoomFit') cam.zoom = cam.zoom > 1.01 ? 1 : coverZoom();
    else if (name === 'panLeft') cam.cx -= dx;
    else if (name === 'panRight') cam.cx += dx;
    else if (name === 'panUp') cam.cy += dy;
    else if (name === 'panDown') cam.cy -= dy;
    fitCanvas();
  }

  // A new scene starts fitted; a tank wider than it is high starts at full height, centred,
  // unless its scenario asks for the whole tank (view: 'fit'). A high tank shows all of it.
  function resetCam() {
    cam.zoom = settings.tankWidth > settings.tankHeight && PRESETS[preset].view !== 'fit' ? coverZoom() : 1;
    cam.cx = 0.5;
    cam.cy = 0.5;
  }

  // A running assignment survives a restart (R) or resolution change of its own scenario.
  function applyPreset(name) {
    const keepGoal = challenge && challenge.key === name;
    if (challenge) { challenge.stop(); challenge = null; }
    preset = name;
    refitGrid();
    resetCam();
    fitCanvas();
    // The scene is built in the bottom part (sceneHeight); rows above it are open air, so a wide
    // 'fit' scene fills the screen instead of black bands (WebGL skips air rows: rowLimit).
    const sh = Math.min(settings.sceneHeight || settings.tankHeight, settings.tankHeight);
    const nyS = Math.round(sim.ny * sh / settings.tankHeight);
    const p = PRESETS[name](sim.nx, nyS, sim.cellsPerMeter);
    if (nyS < sim.ny) {
      const full = new Uint8Array(sim.nx * sim.ny * 4);
      full.set(p.mask.data);
      p.mask.data = full;
    }
    sim.setObstacles(p.mask.data);
    sim.clearWater();
    for (const f of p.fills || (p.fill ? [{ rect: p.fill }] : [])) sim.fillRect(...f.rect, { mat: f.mat, temp: f.temp });
    sim.faucets = p.faucets.map(f => ({ carry: 0, ...f }));
    sim.drains = p.drains.map(d => ({ ...d }));
    sim.heaters = (p.heaters || []).map(h => ({ ...h }));
    if (sim.supports.machines) {
      sim.machines = (p.machines || []).map(m => Object.assign(Machines.create(m.type, m.a, m.b, sim.cellsPerMeter), m.set));
    }
    if (p.heatmap && sim.supports.gpu) settings.heatmap = p.heatmap;
    sim.wave = { amp: 0, phase: 0, x: 0, vel: 0 };
    settings.waveOn = p.wave;
    // A k times larger scene: lengths x k, times and speeds x sqrt(k) (Froude), so waves and
    // jets look the same, only bigger.
    const k = sh, rk = Math.sqrt(k), r2 = v => Math.round(v * 100) / 100;
    settings.waveMode = p.waveMode || 'regular';
    settings.waveStroke = r2((p.waveStroke || BASE.waveStroke) * k);
    settings.wavePeriod = r2((p.wavePeriod || BASE.wavePeriod) * rk);
    settings.flowWidth = r2(BASE.flowWidth * k);
    settings.flowSpeed = r2(BASE.flowSpeed * rk);
    history.reset();
    ui.setPreset(name);
    ui.sync();
    ui.setStatus(modeStatus());
    if (keepGoal) startChallenge(name);
  }

  function startChallenge(name) {
    if (challenge) challenge.stop();
    challenge = LAB_CHALLENGES[name] && sim.supports.gpu ? new LabChallenge(name, sim, settings) : null;
    if (challenge) { settings.faucetsOn = true; settings.paused = false; ui.sync(); }
  }

  // Scenario tank size. .scale: the whole scene k times larger in metres (width and height alike).
  function presetTank(name) {
    const k = PRESETS[name].scale || 1;
    settings.tankWidth = (PRESETS[name].width || 1) * k;
    settings.sceneHeight = (PRESETS[name].height || 1) * k;
    // A 'fit' scene wider than the screen: air on top up to the screen shape (no black bands).
    settings.tankHeight = PRESETS[name].view === 'fit' ? Math.max(settings.sceneHeight, settings.tankWidth) : settings.sceneHeight;
  }

  function buildGrid() {
    sim.init(...gridSize());
    applyPreset(preset);
    if (dashboard) dashboard.sync();
  }

  // ------------------------------------------------------------ auto quality

  // Steps down when the frame rate drops below the target, back up after a stable stretch.
  // Pressure iterations are cut last: too few make the water springy.
  // px = canvas pixels per device pixel on high-DPI screens (see Renderer.resize).
  const QUALITY = [
    { iters: 1.0, sub: 0, splat: 1.0, px: 1 },
    { iters: 1.0, sub: 0, splat: 0.8, px: 0.85 },
    { iters: 1.0, sub: -1, splat: 0.72, px: 0.75 },
    { iters: 0.8, sub: -1, splat: 0.72, px: 0.75 },
    { iters: 0.6, sub: -1, splat: 0.63, px: 0.66 },
  ];
  const quality = { level: 0, good: 0, needGood: 3, justRaised: false, lowStreak: 0, gridFallback: false, glassOff: false };
  const RES_STEPS = [240, 200, 160, 120, 80, 60];
  // Upwards (WebGPU only): finer grid while the GPU has room. load = GPU-busy time per frame
  // (submit -> onSubmittedWorkDone, so an upper bound) / frame budget at the target fps.
  const RES_UP = [160, 200, 240];
  const headroom = { load: 1, pending: false, good: 0, ceiling: Infinity, raisedAt: -1e9 };
  function probeGpu(t0) {
    if (backend !== 'webgpu' || !gpuDevice || headroom.pending) return;
    headroom.pending = true;
    gpuDevice.queue.onSubmittedWorkDone().then(() => {
      const ms = performance.now() - t0;
      headroom.load = 0.7 * headroom.load + 0.3 * ms * targetFps() / 1000;
      headroom.pending = false;
    }, () => { headroom.pending = false; });
  }
  // Target for auto quality: the cap outside calm stretches (those seconds are not measured).
  const targetFps = () => {
    const user = settings.fpsLimit > 0 ? settings.fpsLimit : 60;
    return settings.eco ? Math.min(user, 30) : user;
  };

  // ------------------------------------------------------------ Zuinig (energy saving)

  // Frame cap: the user's limit, at most 30 in Zuinig, 10 while the water is calm.
  const ECO_FPS = 30, ECO_CALM_FPS = 10;   // keep ECO_FPS in step with targetFps
  let calm = false, calmSeen = false, lastView3d = settings.view3d;
  function frameCap() {
    const user = settings.fpsLimit > 0 ? settings.fpsLimit : Infinity;
    if (!settings.eco) return settings.fpsLimit;
    return Math.min(user, calm ? ECO_CALM_FPS : ECO_FPS);
  }

  // Calm = nothing visible moves: no fast particles (from the stats readback), no running
  // faucets, wave maker, boiling or interaction. Light mode has no stats: never calm.
  function isCalm() {
    if (!settings.eco || settings.paused || !sim.supports.gpu || ui.dirty || ui.pointer.down) return false;
    if (settings.waveOn || sim.wave.big >= 0 || (settings.faucetsOn && sim.faucets.length)) return false;
    return sim.alive > 0 && sim.fastCount === 0 && sim.boilCount === 0;
  }

  // Zuinig switches glass and spray off and restores them afterwards.
  const ecoSaved = { flat: false, spray: 1 };
  function applyEco(init) {
    const body = document.body;
    if (settings.eco) {
      ecoSaved.flat = body.classList.contains('flat');
      ecoSaved.spray = settings.spray;
      body.classList.add('flat');
      settings.spray = 0;
      if (sim.clearDiffuse) sim.clearDiffuse();
    } else if (!init) {
      body.classList.toggle('flat', ecoSaved.flat);
      settings.spray = ecoSaved.spray;
    }
    calm = false;
    try { localStorage.setItem('lab.eco', settings.eco ? '1' : '0'); } catch (e) { /* no storage */ }
    if (renderer) applyRenderScale();
    if (ui) ui.sync();
  }

  function updateQuality(fps) {
    const target = targetFps();
    // A step up that turns out too heavy goes straight back, and stays the ceiling.
    if (fps < target * 0.83 && performance.now() - headroom.raisedAt < 8000) {
      headroom.ceiling = settings.resolution;
      headroom.raisedAt = -1e9;
      const back = RES_STEPS.find(r => r < settings.resolution);
      if (back) { setResolution(back, `Resolutie terug naar ${back} (${headroom.ceiling} was te zwaar)`); return; }
    }
    raiseResolution(fps, target);
    if (!settings.autoQuality) {
      quality.level = 0;
    } else if (fps < target * 0.83 && quality.level < QUALITY.length - 1) {
      // Dropping right after a step up means that step was too much: wait longer next time.
      if (quality.good === 0 && quality.justRaised) quality.needGood = Math.min(quality.needGood * 2, 24);
      quality.level++;
      quality.good = 0;
      quality.justRaised = false;
    } else if (fps > target * 0.95) {
      quality.justRaised = false;
      if (quality.level > 0 && ++quality.good >= quality.needGood) {
        quality.level--;
        quality.good = 0;
        quality.justRaised = true;
      }
    } else {
      quality.good = 0;
    }
    // Still too slow at the lowest level for a few seconds: first switch the glass blur off
    // (the browser re-blurs it every frame), then draw the water from the grid (cheaper), then
    // lower the grid resolution. Glass and grid drawing come back once quality recovers.
    if (settings.autoQuality && quality.level === QUALITY.length - 1 && fps < target * 0.83) {
      if (++quality.lowStreak >= 3) {
        quality.lowStreak = 0;
        if (!quality.glassOff && !document.body.classList.contains('flat')) {
          quality.glassOff = true;
          document.body.classList.add('flat');
          ui.setStatus('Glas-effect tijdelijk uit (sneller)');
        } else if (!quality.gridFallback && settings.waterRender !== 'grid' && !lite) {
          quality.gridFallback = true;
          ui.setStatus('Water tijdelijk via rooster getekend (sneller)');
        } else {
          lowerResolution();
        }
      }
    } else {
      quality.lowStreak = 0;
    }
    if (quality.level < QUALITY.length - 2 || !settings.autoQuality) {
      quality.gridFallback = false;
      if (quality.glassOff) {
        quality.glassOff = false;
        let wanted = true;   // the user's own glass choice (button) wins
        try { wanted = localStorage.getItem('lab.glass') !== '0'; } catch (e) { /* no storage */ }
        if (!settings.eco && wanted) document.body.classList.remove('flat');
      }
    }
    renderer.forceGrid = quality.gridFallback;
    applyRenderScale();
  }

  // One resolution step down, keeping the water (the scene is rescaled, not rebuilt).
  function lowerResolution() {
    quality.lowStreak = 0;
    const next = RES_STEPS.find(r => r < settings.resolution);
    if (!next || lite) return;
    setResolution(next, `Resolutie automatisch verlaagd naar ${next}`);
    quality.level = 2;
  }

  // Few seconds of clear headroom at full quality: one resolution step up (WebGPU).
  function raiseResolution(fps, target) {
    if (!settings.autoQuality || settings.eco || backend !== 'webgpu' || quality.level > 0
        || fps < target * 0.95 || headroom.load > 0.35) { headroom.good = 0; return; }
    if (++headroom.good < 4) return;
    headroom.good = 0;
    const next = RES_UP.find(r => r > settings.resolution && r < headroom.ceiling);
    if (!next) return;
    const ny = next * settings.tankHeight;
    if (Math.round((ny * sim.nx) / sim.ny) > 1536) return;
    setResolution(next, `Resolutie automatisch verhoogd naar ${next} (GPU heeft ruimte)`);
    headroom.raisedAt = performance.now();
    headroom.load = 1;   // measure afresh on the new grid
  }

  function setResolution(next, msg) {
    const ny = next * settings.tankHeight, nx = Math.max(32, Math.round((ny * sim.nx) / sim.ny));
    settings.resolution = next;
    sim.rescale(nx, ny);
    history.reset();   // undo snapshots belong to the old grid size
    fitCanvas();   // the zoom window is in cells
    dashboard.sync();
    ui.sync();
    ui.setStatus(msg);
  }

  function applyRenderScale() {
    const eco = settings.eco ? 0.75 : 1;
    const q = QUALITY[quality.level];
    renderer.setSplatScale(Math.round(settings.renderScale * q.splat * eco * 100) / 100, q.px);
  }

  // Effective solver settings at the current quality level. `solver` is what step() takes:
  // V-cycles on the GPU, Gauss-Seidel iterations in light mode.
  // Substeps are meant per 1/60 s: on a fast screen (100+ Hz) each frame is shorter, so fewer
  // substeps per frame give the same step length (else the GPU does 2.4x the work at 144 Hz).
  function effective(dt = 1 / 60) {
    const q = QUALITY[quality.level];
    const base = Math.max(1, (settings.substeps | 0) + q.sub);
    const substeps = Math.max(1, Math.min(base, Math.ceil(base * dt * 60 - 0.25)));
    const solver = lite
      ? Math.max(8, Math.round(settings.pressureIters * q.iters * 0.6))
      : Math.max(1, Math.round(settings.pressureCycles * q.iters));
    return { substeps, solver, text: lite ? `${substeps}×${solver}` : `${substeps} sub · ${solver} V` };
  }

  // ------------------------------------------------------------ start

  try {
    create();
    history = new History(sim);
    ui = new UI({
      settings, sim, history, overlay, panel: document.body,   // glass panels + settings sheet
      getView: () => renderer.view,
      onPreset: (name, goal) => {
        if (challenge && (!goal || challenge.key !== name)) { challenge.stop(); challenge = null; }
        presetTank(name);
        applyPreset(name);
        if (goal) startChallenge(name);
      },
      onStopChallenge: () => { if (challenge) { challenge.stop(); challenge = null; ui.dirty = true; } },
      getChallenge: () => challenge,
      onZoom: name => zoomAction(name),
      onReset: () => applyPreset(preset),
      onResolution: () => buildGrid(),
      onDashboard: () => { dashboard.setVisible(!settings.showDash); ui.sync(); },
      onSound: () => audio.applyVolume(),
      onClean: () => { refitGrid(); fitCanvas(); },
      onSidebar: () => {
        settings.sidebar = !settings.sidebar;
        panel.hidden = !settings.sidebar;
        try { localStorage.setItem('lab.sidebar', settings.sidebar ? '1' : '0'); } catch (e) { /* no storage */ }
      },
      onEco: () => applyEco(false),
      backend,
      onMeasure: () => measureAction(),
    });
    if (settings.eco) applyEco(true);
    audio = new LabAudio(settings);
    // Browsers only allow sound after a user action.
    const startAudio = () => { if (settings.soundOn) audio.start(); };
    window.addEventListener('pointerdown', startAudio);
    window.addEventListener('keydown', startAudio);
    dashboard = new Dashboard({
      gl, settings,
      getSim: () => sim,
      getRenderer: () => renderer,
      quality: () => {
        const e = effective();
        const grid = quality.gridFallback ? ', rooster' : '';
        return { text: quality.level ? `−${quality.level} (${e.text}${grid})` : `vol (${e.text})` };
      },
      onLimits: key => { if (key === 'renderScale') applyRenderScale(); },
    });
    // The dashboard lives in the settings sheet.
    const dash = document.getElementById('dash');
    if (dash) document.getElementById('dash-slot').appendChild(dash);
    renderer.resize();
    ui.resize();
    presetTank(preset);
    buildGrid();
    applyRenderScale();
  } catch (err) {
    return showError(err.message);
  }

  // Debug hook for diagnosis: open index.html?debug
  if (/[?&]debug\b/.test(location.search)) {
    window.__fluid = { gl, gpuDevice, sim, renderer, settings, applyPreset, history, dashboard, quality, buildGrid, ui, audio, hold: false };
  }

  // Window resizes change the space for the field.
  let resizeTimer = 0;
  new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(fitCanvas, 60);
  }).observe(stage);

  canvas.addEventListener('webglcontextlost', e => {
    e.preventDefault();
    showError('De WebGL-context is verloren gegaan. Herlaad de pagina.');
  });

  // ------------------------------------------------------------ measuring (10 s)

  // "Meet 10 s": average fps, frame time and p95 over 10 s plus the setup, as one line. The
  // lines are kept (last 12, also across reloads and backends) and all copied at once, so a
  // WebGPU/WebGL comparison is one paste. Browsers may refuse the clipboard 10 s after the
  // click: then the button turns into "Kopieer metingen" (a fresh click may copy).
  const MEASURE_MS = 10000, MEASURE_KEEP = 12;
  const measure = { on: false, t0: 0, frames: [], parts: 0, pending: '' };
  function measureAction() {
    if (measure.pending) return copyMeasure();
    if (measure.on) return;
    Object.assign(measure, { on: true, t0: performance.now(), frames: [], parts: 0 });
    ui.setMeasure('Meten…');
    ui.setStatus('Meten: 10 s niets aanraken');
  }
  function measureFrame(now, elapsedMs) {
    if (!measure.on) return;
    measure.frames.push(elapsedMs);
    measure.parts += sim.alive;
    if (now - measure.t0 < MEASURE_MS) return;
    measure.on = false;
    const f = measure.frames, n = f.length;
    if (!n) { ui.setMeasure(''); return; }
    const sum = f.reduce((a, b) => a + b, 0);
    const p95 = [...f].sort((a, b) => a - b)[Math.min(n - 1, Math.floor(n * 0.95))];
    const e = effective(sum / n / 1000);
    const d = new Date(), pad = v => String(v).padStart(2, '0');
    const opts = [
      settings.view3d === 'aquarium' && 'aquarium', settings.eco && 'Zuinig',
      settings.fpsLimit > 0 && `limiet ${settings.fpsLimit}`, settings.paused && 'pauze',
      quality.gridFallback && 'roosterwater', quality.level && `kwaliteit −${quality.level}`,
    ].filter(Boolean);
    const line = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}` +
      ` · ${BACKEND_NAME[backend]} · ${gpuName || '?'} · scherm ${screen.width}×${screen.height} @${devicePixelRatio}x` +
      ` · canvas ${canvas.width}×${canvas.height} · rooster ${sim.nx}×${sim.ny} · ${Math.round(measure.parts / n).toLocaleString('nl-NL')} deeltjes` +
      ` · ${preset} · ${e.text}${opts.length ? ' · ' + opts.join(', ') : ''}` +
      ` · ${(1000 * n / sum).toFixed(1)} fps · ${(sum / n).toFixed(1)} ms (p95 ${p95.toFixed(1)} ms)`;
    let lines = [];
    try { lines = JSON.parse(localStorage.getItem('lab.measure') || '[]'); } catch (err) { /* no storage */ }
    lines = [...lines, line].slice(-MEASURE_KEEP);
    try { localStorage.setItem('lab.measure', JSON.stringify(lines)); } catch (err) { /* no storage */ }
    measure.pending = `Fluid-generation metingen (${navigator.userAgent}):\n${lines.join('\n')}`;
    ui.setStatus(`${(1000 * n / sum).toFixed(1)} fps gemeten`);
    copyMeasure();
  }
  async function copyMeasure() {
    const text = measure.pending;
    let ok = false;
    try { await navigator.clipboard.writeText(text); ok = true; } catch (err) {
      // Older route (also works on file:// in most browsers).
      const ta = Object.assign(document.createElement('textarea'), { value: text });
      document.body.appendChild(ta);
      ta.select();
      try { ok = document.execCommand('copy'); } catch (err2) { ok = false; }
      ta.remove();
    }
    if (ok) {
      measure.pending = '';
      ui.setMeasure('');
      ui.setStatus(`Meting gekopieerd (${text.split('\n').length - 1} regels): plak in de chat`);
    } else {
      ui.setMeasure('Kopieer metingen');
    }
  }

  // ------------------------------------------------------------ frame loop

  let last = performance.now();
  let fpsTime = 0, fpsFrames = 0;
  let simDt = 1 / 60;
  const timer = dashboard.gpu;

  function frame(now) {
    requestAnimationFrame(frame);
    if (window.__fluid && window.__fluid.hold) return;   // debug: measurements drive the frames
    // FPS limit: skip display frames until the next one is due.
    const cap = frameCap();
    if (cap > 0 && now - last < 1000 / cap - 1) return;
    const elapsedMs = now - last;
    const elapsed = elapsedMs / 1000;
    last = now;
    // Smoothed time step: frame-time jitter would otherwise shake the water.
    if (elapsed > 0) simDt += (Math.min(elapsed, 1 / 30) - simDt) * 0.1;
    const dt = simDt;

    dashboard.cpuBegin();
    ui.update();
    sim.pollStats(now);
    if (challenge) { sim.pollZones(now); challenge.update(simDt); }
    const gpuT0 = performance.now();
    if (!settings.paused) {
      const { substeps, solver } = effective(dt);
      timer.begin('sim');
      for (let i = 0; i < substeps; i++) sim.step(dt / substeps, solver);
      sim.updateDiffuse(dt);
      timer.end();
    }
    // Paused and nothing changed: the last frame is still on screen, skip drawing.
    if (!settings.paused || ui.dirty) {
      ui.dirty = false;
      timer.begin('render');
      renderer.render(settings);
      timer.end();
      if (!settings.paused) probeGpu(gpuT0);
      ui.draw();
    }
    audio.update(elapsed, sim);
    dashboard.cpuEnd();
    calm = isCalm();
    if (settings.view3d !== lastView3d) { lastView3d = settings.view3d; fitCanvas(); }
    if (calm) calmSeen = true;

    // Ignore long gaps (hidden tab, breakpoints) for the frame rate.
    if (elapsed < 0.25) {
      fpsTime += elapsed;
      fpsFrames++;
      dashboard.frame(elapsedMs);
      measureFrame(now, elapsedMs);
    }
    if (fpsTime > 1) {
      const fps = fpsFrames / fpsTime;
      if (!calmSeen) updateQuality(fps);   // a calm (10 fps) stretch says nothing about speed
      calmSeen = false;
      const e = effective(simDt);
      ui.setFps(fps, `${(1000 / fps).toFixed(1)} ms · ${BACKEND_NAME[backend]}`);
      ui.setInfo(`${sim.alive.toLocaleString('nl-NL')} deeltjes${sim.full ? ' (maximum!)' : ''} · ` +
        (quality.level ? `kwaliteit −${quality.level} (${e.text})` : e.text));
      fpsTime = 0;
      fpsFrames = 0;
    }
  }
  requestAnimationFrame(frame);
})();
