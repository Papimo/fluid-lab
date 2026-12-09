'use strict';

// Undo/redo for everything the user builds: obstacles, faucets, drains, heaters and machines.
// (Water itself is not part of the history.) Call push() right before a change.
class History {
  static LIMIT = 60;

  constructor(sim) {
    this.sim = sim;
    this.undoStack = [];
    this.redoStack = [];
  }

  _snapshot() {
    const sim = this.sim;
    const clone = v => JSON.parse(JSON.stringify(v));
    return {
      obstacles: sim.getObstacles(),
      faucets: clone(sim.faucets),
      drains: clone(sim.drains),
      heaters: clone(sim.heaters || []),
      machines: clone(sim.machines || []),
    };
  }

  _restore(s) {
    const sim = this.sim;
    sim.setObstacles(s.obstacles);
    sim.faucets = s.faucets;
    sim.drains = s.drains;
    if (sim.heaters) sim.heaters = s.heaters;
    if (sim.machines) sim.machines = s.machines;
  }

  push() {
    this.undoStack.push(this._snapshot());
    if (this.undoStack.length > History.LIMIT) this.undoStack.shift();
    this.redoStack.length = 0;
  }

  undo() {
    if (!this.undoStack.length) return false;
    this.redoStack.push(this._snapshot());
    this._restore(this.undoStack.pop());
    return true;
  }

  redo() {
    if (!this.redoStack.length) return false;
    this.undoStack.push(this._snapshot());
    this._restore(this.redoStack.pop());
    return true;
  }

  reset() {
    this.undoStack.length = 0;
    this.redoStack.length = 0;
  }

  get canUndo() { return this.undoStack.length > 0; }
  get canRedo() { return this.redoStack.length > 0; }
}
