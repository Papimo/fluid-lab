'use strict';

// Moving machines. State lives on the CPU; every step it is packed into uniform arrays that
// the shaders evaluate as signed distance fields (see SHADERS: machines / pumps).
//   wheel  - paddle wheel that turns
//   gate   - sluice gate that slides up (open) and down (closed)
//   slider - plate that moves back and forth along a path
//   plate  - plate you drag by hand; it follows the pointer (speed-limited) and pushes water
//   pump   - not solid: drives water along its axis
const Machines = (() => {
  const MAX_SOLID = 8;
  const MAX_PUMPS = 4;
  const TYPES = {
    wheel: 'Scheprad',
    pump: 'Pomp',
    gate: 'Sluisdeur',
    slider: 'Schuif',
    plate: 'Schot',
  };

  const isSolid = m => m.type !== 'pump';

  function count(list, solid) {
    return list.filter(m => isSolid(m) === solid).length;
  }

  function canAdd(list, type) {
    return type === 'pump' ? count(list, false) < MAX_PUMPS : count(list, true) < MAX_SOLID;
  }

  // a = press point, b = release point (cells). cpm = cells per metre.
  function create(type, a, b, cpm) {
    const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy);
    const dragged = len > 2;
    switch (type) {
      case 'wheel': {
        const r = dragged ? Math.max(4, len) : 0.25 * cpm;
        return { type, x: a.x, y: a.y, r, on: true, speed: -1.6, angle: 0, omega: 0, blades: 6 };
      }
      case 'gate': {
        // Drag spans the gate vertically; a click drops it from the click point to the floor.
        const top = dragged ? Math.max(a.y, b.y) : a.y;
        const bottom = dragged ? Math.min(a.y, b.y) : 0;
        const h = Math.max(4, top - bottom);
        return { type, x: a.x, y0: bottom, h, hw: 1.2, on: false, open: 0, cy: bottom + h / 2, vy: 0 };
      }
      case 'slider': {
        const end = dragged ? b : { x: a.x + 0.5 * cpm, y: a.y };
        const horizontal = Math.abs(end.x - a.x) >= Math.abs(end.y - a.y);
        return {
          type, x0: a.x, y0: a.y, x1: end.x, y1: end.y,
          hw: horizontal ? 1.2 : 0.12 * cpm, hh: horizontal ? 0.12 * cpm : 1.2,
          on: true, phase: 0, period: 3, x: a.x, y: a.y, vx: 0, vy: 0,
        };
      }
      case 'plate': {
        // Drag spans the plate; a click gives an upright plate centred on the click point.
        const hw = dragged ? Math.max(1, Math.abs(dx) / 2) : 1.2;
        const hh = dragged ? Math.max(1, Math.abs(dy) / 2) : 0.2 * cpm;
        const x = dragged ? (a.x + b.x) / 2 : a.x, y = dragged ? (a.y + b.y) / 2 : a.y;
        return { type, x, y, tx: x, ty: y, hw, hh, vx: 0, vy: 0, vmax: 4 * cpm, on: true };
      }
      case 'pump': {
        const angle = dragged ? Math.atan2(dy, dx) : Math.PI / 2;
        const half = dragged ? Math.max(3, len / 2) : 0.15 * cpm;
        const cx = dragged ? (a.x + b.x) / 2 : a.x, cy = dragged ? (a.y + b.y) / 2 : a.y;
        return { type, x: cx, y: cy, angle, len: half, width: 0.06 * cpm, on: true, speed: 3 * cpm };
      }
    }
    return null;
  }

  function update(list, dt) {
    for (const m of list) {
      switch (m.type) {
        case 'wheel': {
          const target = m.on ? m.speed : 0;
          m.omega += (target - m.omega) * Math.min(1, dt * 2);
          m.angle = (m.angle + m.omega * dt) % (Math.PI * 2);
          break;
        }
        case 'gate': {
          const target = m.on ? 1 : 0;
          const step = 0.5 * dt;
          m.open += Math.max(-step, Math.min(step, target - m.open));
          const cy = m.y0 + m.h / 2 + m.open * m.h * 0.9;
          m.vy = dt > 0 ? (cy - m.cy) / dt : 0;
          m.cy = cy;
          break;
        }
        case 'slider': {
          if (m.on) {
            const prev = m.phase;
            m.phase = (m.phase + (2 * Math.PI / m.period) * dt) % (2 * Math.PI);
            // halfStop: one click = one trip (out or back), then it stops.
            if (m.halfStop && Math.floor(prev / Math.PI) !== Math.floor(m.phase / Math.PI)) {
              m.phase = prev < Math.PI ? Math.PI : 0;
              m.on = false;
            }
          }
          const t = 0.5 - 0.5 * Math.cos(m.phase);
          const x = m.x0 + (m.x1 - m.x0) * t, y = m.y0 + (m.y1 - m.y0) * t;
          m.vx = dt > 0 ? (x - m.x) / dt : 0;
          m.vy = dt > 0 ? (y - m.y) / dt : 0;
          m.x = x;
          m.y = y;
          break;
        }
        case 'plate': {
          // Towards the pointer at most vmax; the speed is what the water feels.
          const dx = m.tx - m.x, dy = m.ty - m.y, d = Math.hypot(dx, dy), max = m.vmax * dt;
          const k = d > max ? max / d : 1;
          m.vx = dt > 0 ? (dx * k) / dt : 0;
          m.vy = dt > 0 ? (dy * k) / dt : 0;
          m.x += dx * k;
          m.y += dy * k;
          break;
        }
      }
    }
  }

  const packed = {
    uMachA: new Float32Array(MAX_SOLID * 4), uMachB: new Float32Array(MAX_SOLID * 4), uMachCount: 0,
    uPumpA: new Float32Array(MAX_PUMPS * 4), uPumpB: new Float32Array(MAX_PUMPS * 4), uPumpCount: 0,
  };

  const put = (arr, k, a, b, c, d) => { arr[k] = a; arr[k + 1] = b; arr[k + 2] = c; arr[k + 3] = d; };

  // Uniform values for the shaders (shared object, refreshed on every call; no allocations,
  // since this runs several times per simulation step).
  function pack(list) {
    let ns = 0, np = 0;
    for (const m of list) {
      if (m.type === 'pump') {
        if (np >= MAX_PUMPS) continue;
        put(packed.uPumpA, np * 4, m.x, m.y, Math.cos(m.angle) * m.speed, Math.sin(m.angle) * m.speed);
        put(packed.uPumpB, np * 4, m.len, m.width, m.on ? 1 : 0, 0);
        np++;
        continue;
      }
      if (ns >= MAX_SOLID) continue;
      const k = ns * 4;
      if (m.type === 'wheel') {
        put(packed.uMachA, k, 1, m.x, m.y, m.r);
        put(packed.uMachB, k, m.angle, m.omega, m.blades, 0.6);
      } else if (m.type === 'gate') {
        put(packed.uMachA, k, 2, m.x, m.cy, m.hw);
        put(packed.uMachB, k, m.h / 2, 0, m.vy, 0);
      } else {
        put(packed.uMachA, k, 2, m.x, m.y, m.hw);
        put(packed.uMachB, k, m.hh, m.vx, m.vy, 0);
      }
      ns++;
    }
    packed.uMachCount = ns;
    packed.uPumpCount = np;
    return packed;
  }

  // Is (x, y) on this machine (with a little slack for clicking)?
  function hit(m, x, y) {
    switch (m.type) {
      case 'wheel': return Math.hypot(x - m.x, y - m.y) < m.r + 1;
      case 'gate': return Math.abs(x - m.x) < m.hw + 1.5 && Math.abs(y - m.cy) < m.h / 2 + 1;
      case 'slider':
      case 'plate': return Math.abs(x - m.x) < m.hw + 1.5 && Math.abs(y - m.y) < m.hh + 1.5;
      case 'pump': {
        const c = Math.cos(m.angle), s = Math.sin(m.angle);
        const qx = x - m.x, qy = y - m.y;
        return Math.abs(qx * c + qy * s) < m.len + 1 && Math.abs(-qx * s + qy * c) < m.width + 1;
      }
    }
    return false;
  }

  function move(m, dx, dy) {
    if (m.type === 'gate') { m.x += dx; m.y0 += dy; m.cy += dy; }
    else if (m.type === 'slider') { m.x0 += dx; m.x1 += dx; m.y0 += dy; m.y1 += dy; m.x += dx; m.y += dy; }
    else if (m.type === 'plate') { m.tx += dx; m.ty += dy; }   // the plate itself follows in update()
    else { m.x += dx; m.y += dy; }
  }

  // Scale positions and sizes by k (scene moved to another grid resolution).
  function scale(m, k) {
    const keys = {
      wheel: ['x', 'y', 'r'],
      gate: ['x', 'y0', 'h', 'hw', 'cy'],
      slider: ['x0', 'y0', 'x1', 'y1', 'hw', 'hh', 'x', 'y'],
      plate: ['x', 'y', 'tx', 'ty', 'hw', 'hh', 'vmax'],
      pump: ['x', 'y', 'len', 'width', 'speed'],
    }[m.type] || [];
    for (const key of keys) m[key] *= k;
  }

  return { TYPES, MAX_SOLID, MAX_PUMPS, canAdd, create, update, pack, hit, move, scale };
})();
