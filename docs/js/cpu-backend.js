function defaultWorkerCount() {
  const logicalCores = Math.max(1, navigator.hardwareConcurrency || 4);
  return Math.max(1, Math.min(8, logicalCores - 1));
}

export class CpuBackend {
  constructor() {
    this.workers = [];
    this.pending = new Map();
    this.nextFrameId = 1;
    this.lastConfig = null;
  }

  resolveWorkerCount(requested) {
    return requested === 'auto' ? defaultWorkerCount() : Math.max(1, Number(requested) || 1);
  }

  ensureWorkers(requested) {
    const count = this.resolveWorkerCount(requested);
    if (this.workers.length === count) return;
    for (const worker of this.workers) worker.terminate();
    for (const frame of this.pending.values()) frame.reject(new Error('CPU worker pool was reconfigured'));
    this.pending.clear();
    this.workers = Array.from({ length: count }, (_, workerIndex) => {
      const worker = new Worker('./js/cpu-worker.js?v=palette-lut-1', { type: 'module' });
      worker.onmessage = ({ data }) => this.handleMessage(workerIndex, data);
      return worker;
    });
    if (this.lastConfig) this.broadcastConfig(this.lastConfig);
  }

  handleMessage(workerIndex, data) {
    if (data.type === 'error') {
      const frame = this.pending.get(data.frameId);
      if (frame) {
        this.pending.delete(data.frameId);
        frame.reject(new Error(data.message));
      }
      return;
    }
    const frame = this.pending.get(data.frameId);
    if (!frame) return;
    frame.parts[workerIndex] = data;
    frame.remaining--;
    if (frame.remaining > 0) return;
    this.pending.delete(data.frameId);
    const pixels = new Uint8ClampedArray(frame.width * frame.height * 4);
    for (const part of frame.parts) {
      pixels.set(new Uint8ClampedArray(part.buffer), part.startY * frame.width * 4);
    }
    frame.resolve({
      type: 'frame',
      version: frame.version,
      frameId: data.frameId,
      width: frame.width,
      height: frame.height,
      log2Scale: frame.log2Scale,
      computeMs: performance.now() - frame.startedAt,
      workerCount: this.workers.length,
      buffer: pixels.buffer
    });
  }

  broadcastConfig(config) {
    for (const worker of this.workers) worker.postMessage({ type: 'config', ...config });
  }

  configure(config) {
    this.lastConfig = { ...config };
    this.ensureWorkers(config.workerCount ?? 'auto');
    this.version = config.version;
    this.broadcastConfig(this.lastConfig);
  }

  render(view, precision = this.lastConfig?.precision || 'fp32', palette = this.lastConfig?.palette || 'classic') {
    const frameId = this.nextFrameId++;
    const width = this.lastConfig.width, height = this.lastConfig.height;
    return new Promise((resolve, reject) => {
      const parts = new Array(this.workers.length);
      this.pending.set(frameId, {
        resolve, reject, parts, remaining: this.workers.length,
        width, height, version: this.version, log2Scale: view.log2Scale,
        startedAt: performance.now()
      });
      for (let workerIndex = 0; workerIndex < this.workers.length; workerIndex++) {
        const startY = Math.floor(height * workerIndex / this.workers.length);
        const endY = Math.floor(height * (workerIndex + 1) / this.workers.length);
        this.workers[workerIndex].postMessage({
          type: 'frame', frameId, startY, endY, view, precision, palette
        });
      }
    });
  }

  workerCount() {
    return this.workers.length;
  }

  dispose() {
    for (const worker of this.workers) worker.terminate();
    this.workers = [];
  }
}
