export class ContinuousLoop {
  constructor(runFrame, onFrame) {
    this.runFrame = runFrame;
    this.onFrame = onFrame;
    this.running = false;
    this.inFlight = false;
    this.budget = 1;
    this.timer = 0;
    this.generation = 0;
  }

  setBudget(percent) {
    this.budget = Math.min(1, Math.max(0.01, percent / 100));
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.schedule(0);
  }

  stop() {
    this.running = false;
    this.generation++;
    clearTimeout(this.timer);
  }

  schedule(delay) {
    clearTimeout(this.timer);
    if (!this.running) return;
    this.timer = setTimeout(() => this.tick(), Math.max(0, delay));
  }

  async tick() {
    if (!this.running || this.inFlight) return;
    const generation = this.generation;
    this.inFlight = true;
    const startedAt = performance.now();
    try {
      const result = await this.runFrame();
      const completedAt = performance.now();
      if (generation === this.generation) this.onFrame?.(result, completedAt - startedAt);
      const workMs = completedAt - startedAt;
      const idleMs = this.budget >= 1 ? 0 : workMs * (1 / this.budget - 1);
      this.inFlight = false;
      if (generation === this.generation) this.schedule(idleMs);
      else if (this.running) this.schedule(0);
    } catch (error) {
      this.inFlight = false;
      if (generation === this.generation) {
        this.stop();
        console.error(error);
      } else if (this.running) {
        this.schedule(0);
      }
    }
  }
}

export class FpsCounter {
  constructor() {
    this.frames = [];
  }

  push(now = performance.now()) {
    this.frames.push(now);
    this.trim(now);
  }

  trim(now = performance.now()) {
    const cutoff = now - 1000;
    while (this.frames.length && this.frames[0] < cutoff) this.frames.shift();
  }

  value(now = performance.now()) {
    this.trim(now);
    return this.frames.length;
  }

  reset() {
    this.frames.length = 0;
  }
}
