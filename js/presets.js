'use strict';

// Rasterises simple shapes into an RGBA8 obstacle mask (row 0 = bottom of the tank).
class ObstacleMask {
  constructor(nx, ny) {
    this.nx = nx;
    this.ny = ny;
    this.data = new Uint8Array(nx * ny * 4);
  }

  _set(i, j) {
    if (i < 0 || j < 0 || i >= this.nx || j >= this.ny) return;
    const k = (j * this.nx + i) * 4;
    this.data[k] = this.data[k + 1] = this.data[k + 2] = this.data[k + 3] = 255;
  }

  _each(test, x0, y0, x1, y1) {
    for (let j = Math.max(0, Math.floor(y0)); j <= Math.min(this.ny - 1, Math.ceil(y1)); j++) {
      for (let i = Math.max(0, Math.floor(x0)); i <= Math.min(this.nx - 1, Math.ceil(x1)); i++) {
        if (test(i + 0.5, j + 0.5)) this._set(i, j);
      }
    }
    return this;
  }

  circle(cx, cy, r) {
    return this._each((x, y) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r, cx - r, cy - r, cx + r, cy + r);
  }

  rect(x0, y0, x1, y1) {
    return this._each((x, y) => x >= x0 && x <= x1 && y >= y0 && y <= y1, x0, y0, x1, y1);
  }

  // Cut a rectangle free again (channels through walls).
  clear(x0, y0, x1, y1) {
    for (let j = Math.max(0, Math.floor(y0)); j <= Math.min(this.ny - 1, Math.ceil(y1)); j++) {
      for (let i = Math.max(0, Math.floor(x0)); i <= Math.min(this.nx - 1, Math.ceil(x1)); i++) {
        const x = i + 0.5, y = j + 0.5;
        if (x >= x0 && x <= x1 && y >= y0 && y <= y1) this.data.fill(0, (j * this.nx + i) * 4, (j * this.nx + i) * 4 + 4);
      }
    }
    return this;
  }

  polygon(pts) {
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const inside = (x, y) => {
      let c = false;
      for (let a = 0, b = pts.length - 1; a < pts.length; b = a++) {
        const [xa, ya] = pts[a], [xb, yb] = pts[b];
        if ((ya > y) !== (yb > y) && x < ((xb - xa) * (y - ya)) / (yb - ya) + xa) c = !c;
      }
      return c;
    };
    return this._each(inside, Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys));
  }

  // Thick line segment (a plank).
  plank(ax, ay, bx, by, thickness) {
    const dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy) || 1;
    const nx = (-dy / len) * thickness / 2, ny = (dx / len) * thickness / 2;
    return this.polygon([[ax + nx, ay + ny], [bx + nx, by + ny], [bx - nx, by - ny], [ax - nx, ay - ny]]);
  }
}

// Each preset gets the grid size and returns the starting scene:
//   mask, fill (one water block) or fills [{ rect, mat, temp }], faucets [{ x, y, angle, mat, temp }],
//   drains, heaters [{ x, y, r, temp }], machines [{ type, a, b, set }], wave, heatmap (optional).
const PRESETS = {
  sea(nx, ny) {
    const mask = new ObstacleMask(nx, ny)
      .polygon([[nx * 0.6, 0], [nx, 0], [nx, ny * 0.52]])   // beach
      .circle(nx * 0.42, 0, ny * 0.08);                      // reef
    return {
      mask,
      fill: [0, 0, nx, ny * 0.4],
      faucets: [],
      drains: [],
      wave: true,
    };
  },

  faucet(nx, ny) {
    const mask = new ObstacleMask(nx, ny)
      .plank(nx * 0.08, ny * 0.62, nx * 0.4, ny * 0.5, 2.5)
      .circle(nx * 0.55, ny * 0.38, ny * 0.07)
      .circle(nx * 0.3, ny * 0.22, ny * 0.05)
      .plank(nx * 0.7, ny * 0.3, nx * 0.92, ny * 0.42, 2.5)
      .rect(nx * 0.75, 0, nx * 0.75 + 2, ny * 0.18);
    return {
      mask,
      fill: null,
      faucets: [{ x: nx * 0.12, y: ny * 0.9, angle: -Math.PI / 2 + 0.35 }],
      drains: [{ x: nx - 4, y: 3, r: 3 }],
      wave: false,
    };
  },

  dam(nx, ny) {
    const mask = new ObstacleMask(nx, ny)
      .rect(nx * 0.6 - 2, 0, nx * 0.6 + 2, ny * 0.22);
    return {
      mask,
      fill: [0, 0, nx * 0.28, ny * 0.75],
      faucets: [],
      drains: [],
      wave: false,
    };
  },

  // Paddle wheel under a chute, a basin with a sluice gate (click it to open), a pump that
  // lifts water and a slider that sloshes it around.
  machines(nx, ny) {
    const gx = nx * 0.55;
    const mask = new ObstacleMask(nx, ny)
      .plank(nx * 0.04, ny * 0.74, nx * 0.27, ny * 0.64, 2.5)
      .rect(gx - 1, ny * 0.12, gx + 1, ny * 0.38);
    return {
      mask,
      fill: [0, 0, gx - 1.5, ny * 0.24],
      faucets: [{ x: nx * 0.08, y: ny * 0.93, angle: -Math.PI / 2 + 0.25 }],
      drains: [],
      machines: [
        { type: 'wheel', a: { x: nx * 0.36, y: ny * 0.55 }, b: { x: nx * 0.36 + ny * 0.1, y: ny * 0.55 } },
        { type: 'gate', a: { x: gx, y: 0 }, b: { x: gx, y: ny * 0.12 } },
        { type: 'pump', a: { x: nx * 0.72, y: ny * 0.04 }, b: { x: nx * 0.72, y: ny * 0.36 } },
        { type: 'slider', a: { x: nx * 0.84, y: ny * 0.08 }, b: { x: nx * 0.95, y: ny * 0.08 } },
      ],
      wave: false,
    };
  },

  // A river runs over a cliff into a pool with rocks.
  waterfall(nx, ny) {
    const mask = new ObstacleMask(nx, ny)
      .polygon([[0, 0], [nx * 0.42, 0], [nx * 0.42, ny * 0.5], [nx * 0.4, ny * 0.53], [0, ny * 0.6]])
      .circle(nx * 0.6, 0, ny * 0.06)
      .circle(nx * 0.78, ny * 0.01, ny * 0.05);
    return {
      mask,
      fills: [{ rect: [nx * 0.42, 0, nx, ny * 0.14] }],
      faucets: [{ x: nx * 0.04, y: ny * 0.74, angle: -0.35 }],
      drains: [{ x: nx - 4, y: 3, r: 3 }],
      wave: false,
    };
  },

  // A pump in a basin shoots a jet upwards; bowls on both sides catch it.
  fountain(nx, ny, cpm) {
    const cx = nx / 2;
    const mask = new ObstacleMask(nx, ny)
      .rect(nx * 0.18 - 2, 0, nx * 0.18, ny * 0.3)
      .rect(nx * 0.82, 0, nx * 0.82 + 2, ny * 0.3)
      .plank(cx - ny * 0.42, ny * 0.62, cx - ny * 0.16, ny * 0.5, 2)
      .plank(cx + ny * 0.42, ny * 0.62, cx + ny * 0.16, ny * 0.5, 2);
    return {
      mask,
      fills: [{ rect: [nx * 0.18, 0, nx * 0.82, ny * 0.24] }],
      faucets: [],
      drains: [],
      machines: [{ type: 'pump', a: { x: cx, y: ny * 0.02 }, b: { x: cx, y: ny * 0.22 }, set: { speed: 7 * cpm } }],
      wave: false,
    };
  },

  // Siphon: a primed tube carries water from the high basin over the wall to the low side,
  // as long as the inlet stays under water.
  siphon(nx, ny) {
    const W = Math.max(4, Math.round(ny * 0.045)), T = 2;
    const xw = nx * 0.34, xl = nx * 0.2, xr = nx * 0.62;
    const top = ny * 0.82, y0L = ny * 0.12, y0R = ny * 0.05;
    const mask = new ObstacleMask(nx, ny)
      .rect(xw, 0, xw + 3, ny * 0.72)
      .rect(xl - T, y0L, xl + W + T, top + W + T)
      .rect(xl - T, top - T, xr + W + T, top + W + T)
      .rect(xr - T, y0R, xr + W + T, top + W + T)
      .clear(xl, y0L, xl + W, top + W)
      .clear(xl, top, xr + W, top + W)
      .clear(xr, y0R, xr + W, top + W);
    return {
      mask,
      fills: [
        { rect: [0, 0, xw, ny * 0.62] },
        { rect: [xl, y0L, xl + W, top] },
        { rect: [xl, top, xr + W, top + W] },
        { rect: [xr, y0R, xr + W, top] },
      ],
      faucets: [{ x: nx * 0.04, y: ny * 0.93, angle: -Math.PI / 2 + 0.2 }],
      drains: [{ x: nx - 5, y: 4, r: 4 }],
      wave: false,
    };
  },

  // Oil next to water: the oil slides over the water and floats on top.
  oil(nx, ny) {
    return {
      mask: new ObstacleMask(nx, ny),
      fills: [
        { rect: [nx * 0.35, 0, nx, ny * 0.4] },
        { rect: [0, 0, nx * 0.35, ny * 0.4], mat: 'oil' },
      ],
      faucets: [],
      drains: [],
      wave: false,
    };
  },

  // Honey poured onto a slope and straight onto the floor (it coils).
  honey(nx, ny) {
    const mask = new ObstacleMask(nx, ny).plank(nx * 0.08, ny * 0.56, nx * 0.45, ny * 0.34, 3);
    return {
      mask,
      fills: [],
      faucets: [
        { x: nx * 0.14, y: ny * 0.9, angle: -Math.PI / 2, mat: 'honey' },
        { x: nx * 0.75, y: ny * 0.9, angle: -Math.PI / 2, mat: 'honey' },
      ],
      drains: [],
      wave: false,
    };
  },

  // Lava runs down a volcano into the sea: steam, and it solidifies into new rock.
  lava(nx, ny) {
    const mask = new ObstacleMask(nx, ny)
      .polygon([[0, 0], [nx * 0.5, 0], [nx * 0.12, ny * 0.5], [0, ny * 0.5]]);
    return {
      mask,
      fills: [{ rect: [nx * 0.42, 0, nx, ny * 0.22] }],
      faucets: [{ x: nx * 0.05, y: ny * 0.6, angle: -0.25, mat: 'lava' }],
      drains: [],
      wave: false,
    };
  },

  // Hourglass: sand trickles through the neck and builds a heap.
  hourglass(nx, ny) {
    const cx = nx / 2, hw = ny * 0.3, mid = ny * 0.5, n = Math.max(1.5, ny * 0.016), th = 3;
    const yt = ny * 0.95, yb = ny * 0.03;
    const mask = new ObstacleMask(nx, ny)
      .plank(cx - hw, yt, cx - n - th / 2, mid, th)
      .plank(cx + hw, yt, cx + n + th / 2, mid, th)
      .plank(cx - n - th / 2, mid, cx - hw, yb, th)
      .plank(cx + n + th / 2, mid, cx + hw, yb, th);
    // Sand in the upper bulb, in horizontal strips that follow the funnel walls.
    const fills = [];
    for (let y = ny * 0.6; y < ny * 0.86; y += 3) {
      const half = n + 2 + (hw - n) * (y - mid) / (yt - mid) - th;
      fills.push({ rect: [cx - half, y, cx + half, y + 3], mat: 'sand' });
    }
    return { mask, fills, faucets: [], drains: [], wave: false };
  },

  // Convection: a hot plate under the water and a cold one near the surface.
  convection(nx, ny) {
    return {
      mask: new ObstacleMask(nx, ny),
      fills: [{ rect: [0, 0, nx, ny * 0.6] }],
      faucets: [],
      drains: [],
      heaters: [
        { x: nx * 0.25, y: 2, r: ny * 0.08, temp: 90 },
        { x: nx * 0.75, y: ny * 0.52, r: ny * 0.08, temp: 0 },
      ],
      wave: false,
      heatmap: 'temp',
    };
  },

  // Three basins on terraces, each held back by a dam with a sluice gate (click to open).
  // Everything let through ends up in the lowest basin; too much floods the village.
  dams(nx, ny) {
    const X = f => nx * f, Y = f => ny * f, T = Math.max(3, Math.round(ny * 0.03)), gap = Y(0.12);
    const mask = new ObstacleMask(nx, ny)
      .rect(0, 0, X(0.28) + T, Y(0.40))                       // terrace 1
      .rect(X(0.28), Y(0.40) + gap, X(0.28) + T, Y(0.95))     // dam 1, above its gate
      .rect(X(0.28), 0, X(0.55) + T, Y(0.22))                 // terrace 2
      .rect(X(0.55), Y(0.22) + gap, X(0.55) + T, Y(0.75))     // dam 2
      .rect(X(0.55), 0, nx, Y(0.05))                          // valley floor
      .rect(X(0.80), 0, X(0.80) + T, Y(0.42))                 // dike before the village
      .rect(X(0.87), Y(0.05), X(0.90), Y(0.11))               // houses
      .rect(X(0.93), Y(0.05), X(0.96), Y(0.11));
    const gate = (x, y) => ({ type: 'gate', a: { x: x + T / 2, y }, b: { x: x + T / 2, y: y + gap }, set: { hw: T / 2 + 0.3 } });
    return {
      mask,
      fills: [{ rect: [0, Y(0.40), X(0.28), Y(0.88)] }],
      faucets: [],
      drains: [],
      machines: [gate(X(0.28), Y(0.40)), gate(X(0.55), Y(0.22))],
      wave: false,
    };
  },

  // An island in a rising sea: build dikes (or pour sand) to keep the building plot dry.
  island(nx, ny) {
    const mask = new ObstacleMask(nx, ny)
      .polygon([[nx * 0.34, 0], [nx * 0.66, 0], [nx * 0.58, ny * 0.34], [nx * 0.42, ny * 0.34]]);
    return {
      mask,
      fills: [{ rect: [0, 0, nx, ny * 0.22] }],
      faucets: [
        { x: nx * 0.03, y: ny * 0.95, angle: -Math.PI / 2 + 0.3 },
        { x: nx * 0.97, y: ny * 0.95, angle: -Math.PI / 2 - 0.3 },
      ],
      drains: [],
      wave: false,
    };
  },

  // Rain runs down the street into the basement stairs. A pump in a shaft (click: on/off)
  // lifts the water back to the street, which slopes to a drain.
  cellar(nx, ny, cpm) {
    const X = f => nx * f, Y = f => ny * f;
    const mask = new ObstacleMask(nx, ny)
      .polygon([[0, 0], [nx, 0], [nx, Y(0.48)], [X(0.36), Y(0.55)], [X(0.30), Y(0.55)], [0, Y(0.62)]])
      .clear(X(0.30), Y(0.12), X(0.62), Y(0.48))    // basement
      .clear(X(0.30), Y(0.47), X(0.36), Y(0.57))    // stairwell
      .clear(X(0.61), Y(0.12), X(0.68), Y(0.18))    // shaft inlet
      .clear(X(0.64), Y(0.12), X(0.68), Y(0.56));   // pump shaft
    return {
      mask,
      fills: [],
      faucets: [{ x: X(0.12), y: Y(0.95), angle: -Math.PI / 2 }],
      drains: [{ x: nx - 5, y: Y(0.48) + 3, r: 3 }],
      machines: [{ type: 'pump', a: { x: X(0.66), y: Y(0.14) }, b: { x: X(0.66), y: Y(0.50) }, set: { on: false, speed: 6 * cpm } }],
      wave: false,
    };
  },

  // Polder: a river behind the left dike, a canal behind the right one. The pumping station
  // (pump in the dike, click: on/off) lifts ditch water into the river; the sluice gate in the
  // right dike lets canal water in.
  polder(nx, ny, cpm) {
    const X = f => nx * f, Y = f => ny * f;
    const mask = new ObstacleMask(nx, ny)
      .polygon([[X(0.24), 0], [X(0.37), 0], [X(0.335), Y(0.70)], [X(0.275), Y(0.70)]])   // left dike
      .clear(X(0.31), Y(0.03), X(0.33), Y(0.66))     // pump shaft
      .clear(X(0.31), Y(0.03), X(0.38), Y(0.09))     // inlet from the ditch
      .clear(X(0.23), Y(0.62), X(0.33), Y(0.66))     // outlet into the river
      .rect(X(0.37), 0, X(0.50), Y(0.02))            // ditch bottom
      .rect(X(0.50), 0, X(0.80), Y(0.10))            // fields
      .rect(X(0.66), Y(0.10), X(0.70), Y(0.15))      // farm
      .polygon([[X(0.77), 0], [X(0.87), 0], [X(0.84), Y(0.55)], [X(0.80), Y(0.55)]])     // right dike
      .clear(X(0.76), Y(0.11), X(0.88), Y(0.17));    // culvert
    return {
      mask,
      fills: [
        { rect: [0, 0, X(0.24), Y(0.55)] },
        { rect: [X(0.37), Y(0.02), X(0.50), Y(0.07)] },
        { rect: [X(0.87), 0, nx, Y(0.45)] },
      ],
      faucets: [{ x: X(0.55), y: Y(0.95), angle: -Math.PI / 2 }],
      drains: [],
      machines: [
        { type: 'pump', a: { x: X(0.32), y: Y(0.05) }, b: { x: X(0.32), y: Y(0.60) }, set: { on: false, speed: 6 * cpm } },
        { type: 'gate', a: { x: X(0.82), y: Y(0.11) }, b: { x: X(0.82), y: Y(0.17) } },
      ],
      wave: false,
    };
  },

  // Volcanic island: lava wells up in the crater, runs down both flanks into the sea, hisses to
  // steam and solidifies into new land.
  volcano(nx, ny) {
    const X = f => nx * f, Y = f => ny * f;
    const mask = new ObstacleMask(nx, ny)
      .polygon([[X(0.22), 0], [X(0.78), 0], [X(0.545), Y(0.5)], [X(0.455), Y(0.5)]])
      .clear(X(0.485), Y(0.3), X(0.515), Y(0.5));     // vent
    return {
      mask,
      fills: [{ rect: [0, 0, nx, Y(0.2)] }],
      faucets: [{ x: X(0.5), y: Y(0.33), angle: Math.PI / 2, mat: 'lava' }],
      drains: [],
      heaters: [{ x: X(0.5), y: Y(0.36), r: Y(0.06), temp: 1100 }],
      wave: false,
    };
  },

  // Quay: a long tank (3x) with a flat sea bed, then a gentle slope (about 1:10) where the waves
  // get steeper, a low breakwater whose crest sits just above the water, and a vertical quay wall
  // with bollards. Wave groups make the occasional wave break over the dam and slam into the quay.
  quay(nx, ny) {
    const X = f => nx * f, Y = f => ny * f, T = Math.max(3, Math.round(ny * 0.025));
    const toe = Y(0.25), slope = x => toe * Math.max(0, Math.min(1, (x - X(0.35)) / (X(0.82) - X(0.35))));
    const damX = X(0.53), damY = slope(damX);
    const mask = new ObstacleMask(nx, ny)
      .polygon([[X(0.35), 0], [X(0.82), 0], [X(0.82), toe]])                          // slope
      .polygon([[damX - Y(0.09), damY - 2], [damX + Y(0.09), damY - 2],                 // breakwater
                [damX + Y(0.025), Y(0.38)], [damX - Y(0.025), Y(0.38)]])
      .rect(X(0.82), 0, nx, Y(0.47))                                                     // quay and land
      .rect(X(0.86), Y(0.47) - 1, X(0.86) + T, Y(0.47) + T)                              // bollards
      .rect(X(0.93), Y(0.47) - 1, X(0.93) + T, Y(0.47) + T);
    return {
      mask,
      fills: [{ rect: [0, 0, X(0.82), Y(0.36)] }],
      faucets: [],
      drains: [],
      wave: true,
      waveMode: 'groups',
      wavePeriod: 2.2,
      waveStroke: 0.25,
    };
  },

  // Tsunami: the wave maker drives waves up a beach against a dike with houses behind it.
  tsunami(nx, ny) {
    const X = f => nx * f, Y = f => ny * f, T = Math.max(3, Math.round(ny * 0.03));
    const mask = new ObstacleMask(nx, ny)
      .polygon([[X(0.45), 0], [nx, 0], [nx, Y(0.3)], [X(0.68), Y(0.3)]])   // beach and land
      .rect(X(0.72), Y(0.29), X(0.72) + T, Y(0.46))                          // dike
      .rect(X(0.79), Y(0.29), X(0.82), Y(0.37))                              // houses
      .rect(X(0.86), Y(0.29), X(0.88), Y(0.40))
      .rect(X(0.92), Y(0.29), X(0.95), Y(0.36));
    return {
      mask,
      fills: [{ rect: [0, 0, X(0.6), Y(0.34)] }],
      faucets: [],
      drains: [],
      wave: true,
    };
  },

  // Cascade: a faucet fills the top bowl; each bowl overflows into the next, the last one onto
  // a paddle wheel above a basin with a drain.
  cascade(nx, ny) {
    const X = f => nx * f, Y = f => ny * f, T = 2;
    const mask = new ObstacleMask(nx, ny);
    for (let i = 0; i < 4; i++) {
      const x0 = X(0.04 + 0.16 * i), x1 = x0 + X(0.15), y0 = Y(0.76 - 0.17 * i), h = Y(0.11);
      mask.rect(x0, y0, x1, y0 + T)            // floor
        .rect(x0, y0, x0 + T, y0 + h)          // back wall
        .rect(x1 - T, y0, x1, y0 + h * 0.6);   // low front wall: overflows to the right
    }
    mask.rect(X(0.6), 0, X(0.6) + T, Y(0.12));   // basin wall
    return {
      mask,
      fills: [],
      faucets: [{ x: X(0.08), y: Y(0.96), angle: -Math.PI / 2 }],
      drains: [{ x: nx - 5, y: 4, r: 4 }],
      machines: [{ type: 'wheel', a: { x: X(0.72), y: Y(0.2) }, b: { x: X(0.72) + Y(0.1), y: Y(0.2) } }],
      wave: false,
    };
  },

  // Pin board: water from a funnel bounces through rows of pins into bins.
  pins(nx, ny) {
    const X = f => nx * f, Y = f => ny * f, cx = nx / 2;
    const r = Math.max(1.5, ny * 0.014), dx = Math.max(6, ny * 0.07), dy = dx * 0.87;
    const mask = new ObstacleMask(nx, ny)
      .plank(cx - Y(0.3), Y(0.97), cx - 3, Y(0.86), 2)
      .plank(cx + Y(0.3), Y(0.97), cx + 3, Y(0.86), 2);
    for (let row = 0; row < 8; row++) {
      const y = Y(0.8) - row * dy;
      for (let k = -row; k <= row; k += 2) mask.circle(cx + k * dx / 2, y, r);
    }
    for (let x = cx - dx * 4.5; x <= cx + dx * 4.5 + 0.1; x += dx) mask.rect(x - 0.8, 0, x + 0.8, Y(0.18));
    return {
      mask,
      fills: [],
      faucets: [{ x: cx, y: Y(0.99), angle: -Math.PI / 2 }],
      drains: [],
      wave: false,
    };
  },

  // U-tube: water in both legs, oil poured on top of the right one. Oil is lighter, so its
  // column stands higher than the water on the other side.
  utube(nx, ny) {
    const X = f => nx * f, Y = f => ny * f;
    const mask = new ObstacleMask(nx, ny)
      .rect(X(0.22), 0, X(0.72), Y(0.88))
      .clear(X(0.26), Y(0.1), X(0.36), ny)     // left leg
      .clear(X(0.58), Y(0.1), X(0.68), ny)     // right leg
      .clear(X(0.26), Y(0.1), X(0.68), Y(0.22));
    return {
      mask,
      fills: [
        { rect: [X(0.26), Y(0.1), X(0.68), Y(0.22)] },
        { rect: [X(0.26), Y(0.22), X(0.36), Y(0.45)] },
        { rect: [X(0.58), Y(0.22), X(0.68), Y(0.45)] },
        { rect: [X(0.58), Y(0.45), X(0.68), Y(0.7)], mat: 'oil' },
      ],
      faucets: [],
      drains: [],
      wave: false,
    };
  },

  // Lock: upper canal, lock chamber and lower canal with two lock gates (click to open/close).
  // The faucet keeps the upper canal fed; the drain on the right is the lower canal's overflow.
  locks(nx, ny) {
    const X = f => nx * f, Y = f => ny * f, T = Math.max(3, Math.round(ny * 0.03)), gap = Y(0.12);
    const x1 = X(0.36), x2 = X(0.64);
    const mask = new ObstacleMask(nx, ny)
      .rect(0, 0, nx, Y(0.1))                          // bottom
      .rect(0, 0, x1, Y(0.3))                          // upper canal bed
      .rect(x1, Y(0.3) + gap, x1 + T, Y(0.8))          // wall above the upper gate
      .rect(x2, Y(0.1) + gap, x2 + T, Y(0.7));         // wall above the lower gate
    const gate = (x, y) => ({ type: 'gate', a: { x: x + T / 2, y }, b: { x: x + T / 2, y: y + gap }, set: { hw: T / 2 + 0.3 } });
    return {
      mask,
      fills: [
        { rect: [0, Y(0.3), x1, Y(0.62)] },
        { rect: [x1 + T, Y(0.1), x2, Y(0.3)] },
        { rect: [x2 + T, Y(0.1), nx, Y(0.28)] },
      ],
      faucets: [{ x: X(0.03), y: Y(0.9), angle: -Math.PI / 2 + 0.3 }],
      drains: [{ x: nx - 4, y: Y(0.33), r: 4 }],
      machines: [gate(x1, Y(0.3)), gate(x2, Y(0.1))],
      wave: false,
    };
  },

  // Density tower: oil, honey and water poured in shuffled bands; they sort themselves into
  // honey at the bottom, water in the middle and oil on top (stir with the mouse to mix again).
  tower(nx, ny) {
    const X = f => nx * f, Y = f => ny * f, T = Math.max(2, Math.round(ny * 0.015));
    const x0 = X(0.36), x1 = X(0.64), y0 = Y(0.06), band = Y(0.09);
    const mask = new ObstacleMask(nx, ny)
      .rect(x0 - T, y0 - T, x0, Y(0.9))
      .rect(x1, y0 - T, x1 + T, Y(0.9))
      .rect(x0 - T, y0 - T, x1 + T, y0);
    const order = ['oil', 'honey', 'water', 'oil', 'honey', 'water'];
    return {
      mask,
      fills: order.map((mat, k) => ({ rect: [x0, y0 + k * band, x1, y0 + (k + 1) * band], mat })),
      faucets: [],
      drains: [],
      wave: false,
    };
  },

  // Rayleigh-Taylor: heavy honey resting on a plate above water. Click the plate: it slides out
  // sideways and the honey sinks through the water in mushroom-shaped fingers.
  layers(nx, ny) {
    const Y = f => ny * f, yp = Y(0.42), hh = Math.max(1.5, ny * 0.01);
    return {
      mask: new ObstacleMask(nx, ny),
      fills: [
        { rect: [0, 0, nx, yp - hh - 0.5] },
        { rect: [0, yp + hh + 0.5, nx, Y(0.68)], mat: 'honey' },
      ],
      faucets: [],
      drains: [],
      machines: [{
        type: 'slider', a: { x: nx / 2, y: yp }, b: { x: nx * 1.5 + 4, y: yp },
        set: { hw: nx / 2 + 2, hh, period: 3, halfStop: true, on: false },
      }],
      wave: false,
    };
  },

  // Cooking pot on a hot plate with the lid ajar: it boils, steams and may boil over.
  pot(nx, ny) {
    const X = f => nx * f, Y = f => ny * f;
    const mask = new ObstacleMask(nx, ny)
      .rect(X(0.3), Y(0.08), X(0.7), Y(0.11))        // bottom
      .rect(X(0.3), Y(0.08), X(0.32), Y(0.62))       // walls
      .rect(X(0.68), Y(0.08), X(0.7), Y(0.62))
      .plank(X(0.29), Y(0.65), X(0.6), Y(0.63), 2)   // lid, ajar on the right
      .rect(X(0.25), 0, X(0.75), Y(0.04));           // stove
    return {
      mask,
      fills: [{ rect: [X(0.32), Y(0.11), X(0.68), Y(0.45)], temp: 70 }],
      faucets: [],
      drains: [],
      heaters: [
        { x: X(0.42), y: Y(0.13), r: Y(0.06), temp: 180 },
        { x: X(0.58), y: Y(0.13), r: Y(0.06), temp: 180 },
      ],
      wave: false,
      heatmap: 'temp',
    };
  },

  empty(nx, ny) {
    return {
      mask: new ObstacleMask(nx, ny),
      fill: null,
      faucets: [{ x: nx * 0.5, y: ny * 0.92, angle: -Math.PI / 2 }],
      drains: [],
      wave: false,
    };
  },
};

// Default tank width (screen widths) for scenarios that need room; the rest use 1. A scenario
// can also set .height (1/2/3 x 3 m); assignments are tuned for height 1.
PRESETS.dams.width = 2;
PRESETS.polder.width = 2;
PRESETS.dams.view = PRESETS.polder.view = 'fit';   // all parts matter: start with the whole tank
PRESETS.tsunami.width = PRESETS.locks.width = 2;
PRESETS.quay.width = 3;
// Bigger scenes (.scale: width and height both k times, see onPreset in main.js). Waves 3x where
// the tank allows it; Kade and Tsunami are already wide, so 2x (3x would need 9 screen widths).
PRESETS.sea.scale = 3;
PRESETS.quay.scale = PRESETS.tsunami.scale = 2;
for (const n of ['dam', 'waterfall', 'volcano', 'cascade', 'pins']) PRESETS[n].scale = 2;
PRESETS.tsunami.view = PRESETS.locks.view = PRESETS.quay.view = 'fit';

// Operating notes, shown in the lower left of the drawing (clickable machines).
PRESETS.machines.hint = ['Klik op een machine: aan/uit.', 'M2 sluisdeur: klik = open/dicht.'];
PRESETS.dams.hint = ['Klik op sluisdeur M1 of M2 om hem', 'te openen of te sluiten.'];
PRESETS.cellar.hint = ['Klik op pomp P1: aan/uit.', 'Scrollen op de pomp: sneller/trager.'];
PRESETS.polder.hint = ['Klik op gemaal P1: aan/uit.', 'Klik op sluisdeur M1: open/dicht.'];
PRESETS.tower.hint = ['Roer met de muis: de lagen', 'sorteren zich weer op dichtheid.'];
PRESETS.layers.hint = ['Klik op schuif M1: hij glijdt weg', 'en de honing zakt door het water.'];
PRESETS.quay.hint = ['G: één grote golf.', 'W: golfschot aan/uit · Golven: Groepen/Regelmatig.'];
PRESETS.cascade.hint = ['Klik op scheprad M1: aan/uit.'];
PRESETS.locks.hint = [
  'Klik op een sluisdeur: open/dicht.',
  'Omlaag schutten: open M1 tot de kolk vol is,',
  'sluit M1, open M2 tot het peil gelijk is.',
  'Omhoog: andersom (M2 dicht, dan M1 open).',
];
