'use strict';

// Procedural sound for the Lab with the Web Audio API (no sound files):
//   flow   - band-passed noise, louder with the share of fast-moving water
//   pour   - brighter hiss while faucets run
//   slosh  - low rumble with the wave paddle and pushing by hand
//   sizzle - high crackle while water boils
//   splash - short noise bursts when a lot of water suddenly moves very fast
//   bloop  - little rising sine chirps (drops, bubbles), more of them with more flow
// The numbers come from the particle count the simulation already reads back a few times per
// second, so the sound adds no GPU work. Audio runs on its own thread; when switched off the
// context is suspended and update() returns at once.
class LabAudio {
  constructor(settings) {
    this.settings = settings;
    this.ctx = null;
    this.lastSplash = 0;
    this.bloopWait = 0;
  }

  start() {
    if (this.ctx || !window.AudioContext) return;
    const ctx = this.ctx = new AudioContext();
    // Two seconds of white noise, looped by every layer (different filters).
    const len = ctx.sampleRate * 2, buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    this.noise = buf;

    this.master = ctx.createGain();
    this.master.connect(ctx.destination);
    const layer = (type, freq, q) => {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.playbackRate.value = 0.7 + Math.random() * 0.6;
      const f = ctx.createBiquadFilter();
      f.type = type;
      f.frequency.value = freq;
      f.Q.value = q;
      const g = ctx.createGain();
      g.gain.value = 0;
      src.connect(f).connect(g).connect(this.master);
      src.start();
      return g;
    };
    this.flow = layer('bandpass', 800, 0.7);
    this.pour = layer('bandpass', 2200, 0.9);
    this.slosh = layer('lowpass', 320, 0.7);
    this.sizzle = layer('highpass', 4500, 0.6);
    this.applyVolume();
  }

  applyVolume() {
    const s = this.settings;
    if (!this.ctx) { if (s.soundOn) this.start(); return; }
    this.master.gain.setTargetAtTime(s.soundOn ? 0.2 * s.volume : 0, this.ctx.currentTime, 0.1);
    if (s.soundOn && this.ctx.state === 'suspended') this.ctx.resume();
    else if (!s.soundOn && this.ctx.state === 'running') this.ctx.suspend();
  }

  _set(gain, v) { gain.gain.setTargetAtTime(v, this.ctx.currentTime, 0.15); }

  // Once per frame.
  update(dt, sim) {
    const s = this.settings;
    if (!this.ctx || !s.soundOn || this.ctx.state !== 'running') return;
    const alive = Math.max(1, sim.alive || 0);
    const fast = (sim.fastCount || 0) / alive;
    const splash = (sim.splashCount || 0) / alive;
    const pouring = s.faucetsOn && !s.paused ? Math.min(sim.faucets.length, 3) : 0;
    const quiet = s.paused ? 0 : 1;

    this._set(this.flow, s.sndFlow * quiet * Math.min(0.6, Math.sqrt(fast) * 0.9));
    this._set(this.pour, s.sndPour * quiet * pouring * 0.07 * Math.sqrt(s.flowSpeed / 2));
    const hand = sim.mouse.active ? Math.min(1, Math.hypot(sim.mouse.vx, sim.mouse.vy) / (2 * sim.cellsPerMeter)) : 0;
    const wave = s.waveOn ? 0.5 + 0.5 * Math.sin(sim.wave.phase - Math.PI / 2) : 0;
    this._set(this.slosh, s.sndSlosh * quiet * Math.min(0.8, 0.45 * wave + 0.6 * hand));
    this._set(this.sizzle, s.sndBoil * quiet * Math.min(0.35, (sim.boilCount || 0) / 400));

    // A sudden rise in very fast water: a splash.
    if (quiet && s.sndSplash > 0 && splash - this.lastSplash > 0.004) {
      this._burst(s.sndSplash * Math.min(1, (splash - this.lastSplash) * 60));
    }
    this.lastSplash += (splash - this.lastSplash) * Math.min(1, dt * 4);

    // Drops and bubbles.
    this.bloopWait -= dt;
    const rate = quiet * (s.sndDrops > 0 ? pouring * 3 + fast * 25 : 0);   // per second
    if (rate > 0.2 && this.bloopWait <= 0) {
      this._bloop(s.sndDrops);
      this.bloopWait = (0.5 + Math.random()) / rate;
    }
  }

  _burst(strength) {
    const ctx = this.ctx, t = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.noise;
    src.playbackRate.value = 0.8 + Math.random() * 0.5;
    const f = ctx.createBiquadFilter();
    f.type = 'bandpass';
    f.frequency.value = 600 + Math.random() * 900;
    f.Q.value = 0.8;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.5 * strength, t + 0.02);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.45);
    src.connect(f).connect(g).connect(this.master);
    src.start(t, Math.random());
    src.stop(t + 0.5);
  }

  _bloop(volume) {
    const ctx = this.ctx, t = ctx.currentTime;
    const o = ctx.createOscillator(), g = ctx.createGain();
    const f0 = 350 + Math.random() * 500;
    o.frequency.setValueAtTime(f0, t);
    o.frequency.exponentialRampToValueAtTime(f0 * (1.6 + Math.random()), t + 0.07);
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(volume * (0.05 + Math.random() * 0.05), t + 0.008);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.1);
    o.connect(g).connect(this.master);
    o.start(t);
    o.stop(t + 0.12);
  }
}
