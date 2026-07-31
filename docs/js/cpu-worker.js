import { renderRowsF32 } from './cpu-core.js?v=palette-lut-1';
import { renderRowsDeep } from './precision/deep-core.js?v=palette-lut-1';

let config = { version: 0, width: 800, height: 600, maxIter: 256, precision: 'fp32' };

self.onmessage = ({ data }) => {
  if (data.type === 'config') {
    config = { ...config, ...data };
    return;
  }
  if (data.type !== 'frame') return;
  const frameConfig = { ...config };
  const startedAt = performance.now();
  const precision = data.precision || frameConfig.precision;
  const render = precision === 'deep' ? renderRowsDeep : renderRowsF32;
  if (precision === 'deep' && !frameConfig.referenceOrbit) {
    self.postMessage({ type: 'error', frameId: data.frameId, message: 'Deep precision reference orbit is missing' });
    return;
  }
  const pixels = render({
    width: frameConfig.width,
    height: frameConfig.height,
    startY: data.startY,
    endY: data.endY,
    maxIter: frameConfig.maxIter,
    view: data.view,
    referenceOrbit: frameConfig.referenceOrbit,
    palette: data.palette || frameConfig.palette
  });
  self.postMessage({
    type: 'frame',
    version: frameConfig.version,
    frameId: data.frameId,
    width: frameConfig.width,
    height: frameConfig.height,
    startY: data.startY,
    endY: data.endY,
    log2Scale: data.view.log2Scale,
    computeMs: performance.now() - startedAt,
    buffer: pixels.buffer
  }, [pixels.buffer]);
};
