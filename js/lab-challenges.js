'use strict';

// Optional assignments on top of some Lab scenarios (key = preset name). Each has zones (tank
// fractions [x0, y0, x1, y1]) whose water fraction the GPU measures, with a label and an
// optional mark (level line, 0..1 of the zone height) for the blueprint overlay, and
// update(st, f, settings) which gets the smoothed fractions and returns the status text,
// progress (0..1) and, once decided, { won, reason }. st.t = simulated seconds.
const LAB_CHALLENGES = {
  dams: {
    title: 'Dammen',
    text: 'Vul bekken 3 tot de streep, maar houd het dorp droog. Klik op een sluisdeur om hem te openen of te sluiten.',
    zones: {
      basin: { rect: [0.585, 0.05, 0.80, 0.42], label: 'BEKKEN 3', mark: 0.6 },
      village: { rect: [0.83, 0.05, 1.0, 0.30], label: 'DORP' },
    },
    update(st, f) {
      const left = 120 - st.t;
      if (f.village > 0.04) return { won: false, reason: 'Het dorp loopt onder' };
      st.full = f.basin >= 0.6 ? (st.full || 0) + st.dt : 0;
      if (st.full > 2) return { won: true, reason: `Bekken 3 vol in ${Math.round(st.t)} s` };
      if (left <= 0) return { won: false, reason: 'Tijd op: bekken 3 niet vol' };
      return { text: `Bekken 3: ${Math.round(f.basin * 100)} % / 60 % · nog ${Math.ceil(left)} s`, progress: Math.min(1, f.basin / 0.6) };
    },
  },

  island: {
    title: 'Eiland',
    text: 'De zee stijgt tot de streep. Bouw dijken (obstakels) of stort zand zodat de bouwplaats droog blijft.',
    stopFaucets: true,
    zones: {
      sea: { rect: [0.0, 0.0, 0.05, 0.6], label: 'ZEEPEIL', mark: 0.75 },
      plot: { rect: [0.46, 0.345, 0.54, 0.42], label: 'BOUWPLAATS' },
    },
    update(st, f) {
      if (f.plot > 0.05) return { won: false, reason: 'De bouwplaats is nat' };
      if (f.sea >= 0.75) return { won: true, reason: `Droog gehouden (${Math.round(st.t)} s)` };
      return { text: `Zee: ${Math.round(f.sea / 0.75 * 100)} % van de streep · bouwplaats droog`, progress: f.sea / 0.75 };
    },
  },

  cellar: {
    title: 'Kelder',
    text: 'Het regent 40 s. De kelder mag nooit voor 40 % vollopen en moet daarna bijna leeg zijn. Klik op de pomp om hem aan te zetten.',
    stopFaucets: true,
    zones: {
      cellar: { rect: [0.30, 0.12, 0.62, 0.48], label: 'KELDER', mark: 0.4 },
    },
    update(st, f, s) {
      const rain = st.t < 40;
      s.faucetsOn = rain;
      if (f.cellar > 0.4) return { won: false, reason: 'De kelder is ondergelopen' };
      if (!rain && f.cellar < 0.1) return { won: true, reason: `Kelder droog na ${Math.round(st.t)} s` };
      if (st.t > 75) return { won: false, reason: 'Tijd op: nog water in de kelder' };
      return {
        text: rain ? `Regen nog ${Math.ceil(40 - st.t)} s · kelder ${Math.round(f.cellar * 100)} %`
          : `Geen regen meer · kelder ${Math.round(f.cellar * 100)} % (< 10 %)`,
        progress: rain ? st.t / 40 : 1 - f.cellar,
      };
    },
  },

  polder: {
    title: 'Polder',
    text: 'Buien trekken over. Houd 60 s lang de sloot boven de onderste streep en de boerderij droog. Pomp = gemaal, deur rechts = sluis (klik).',
    stopFaucets: true,
    zones: {
      ditch: { rect: [0.37, 0.02, 0.50, 0.10], label: 'SLOOT', mark: 0.2 },
      farm: { rect: [0.62, 0.10, 0.74, 0.20], label: 'BOERDERIJ' },
    },
    update(st, f, s) {
      s.faucetsOn = st.t % 30 < 18;   // showers of 18 s, 12 s dry
      if (f.farm > 0.25) return { won: false, reason: 'De boerderij staat onder water' };
      st.dry = f.ditch < 0.2 ? (st.dry || 0) + st.dt : 0;
      if (st.dry > 4) return { won: false, reason: 'De sloot is drooggevallen' };
      if (st.t >= 60) return { won: true, reason: 'Polder 60 s op peil gehouden' };
      return {
        text: `${s.faucetsOn ? 'Bui' : 'Droog'} · sloot ${Math.round(f.ditch * 100)} % · nog ${Math.ceil(60 - st.t)} s`,
        progress: st.t / 60,
      };
    },
  },
};

// The running assignment: smooths the zone measurements, keeps time and the result.
class LabChallenge {
  constructor(key, sim, settings) {
    this.key = key;
    this.def = LAB_CHALLENGES[key];
    this.sim = sim;
    this.settings = settings;
    this.state = { t: 0, dt: 0 };
    this.fill = null;     // smoothed water fractions per zone
    this.status = { text: 'Meten…', progress: 0 };
    this.result = null;   // { won, reason } once decided
    const zones = {};
    // Zones are fractions of the scene; air rows above it (sceneHeight < tankHeight) shrink y.
    const f = Math.min(1, (settings.sceneHeight || settings.tankHeight) / settings.tankHeight);
    for (const [k, z] of Object.entries(this.def.zones)) zones[k] = [z.rect[0], z.rect[1] * f, z.rect[2], z.rect[3] * f];
    this.rects = zones;
    sim.setZones(zones);
  }

  stop() { this.sim.setZones(null); }

  update(dt) {
    if (this.result || this.settings.paused) return;
    const raw = this.sim.zoneFill;
    if (!raw) return;   // no measurement yet: the clock waits too
    if (raw !== this.lastRaw) {
      // Splashes make single readings jumpy: average over about half a second.
      this.lastRaw = raw;
      if (!this.fill) this.fill = { ...raw };
      else for (const k in raw) this.fill[k] += (raw[k] - this.fill[k]) * 0.35;
    }
    this.state.dt = dt;
    this.state.t += dt;
    const r = this.def.update(this.state, this.fill, this.settings);
    if (r.won !== undefined) {
      this.result = r;
      if (this.def.stopFaucets) this.settings.faucetsOn = false;
    } else {
      this.status = r;
    }
  }
}
