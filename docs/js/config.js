export const ANCHORS = Object.freeze({
  endpoint: Object.freeze({ x: -2, y: 0, decimalX: '-2', decimalY: '0', label: 'Exact left endpoint' }),
  misiurewiczI: Object.freeze({ x: 0, y: 1, decimalX: '0', decimalY: '1', label: 'Exact Misiurewicz point c = i' }),
  misiurewiczNegI: Object.freeze({ x: 0, y: -1, decimalX: '0', decimalY: '-1', label: 'Exact Misiurewicz point c = -i' })
});

export const DEFAULTS = Object.freeze({
  width: 800,
  height: 600,
  maxIter: 256,
  budget: 100,
  anchorKey: 'misiurewiczI',
  precision: 'auto',
  palette: 'aurora',
  cpuWorkers: 'auto',
  zoomOctavesPerSecond: -Math.log2(0.985) * 60
});

export const VALIDATION_SIZE = Object.freeze({ width: 64, height: 40 });
