import { ANCHORS } from './config.js';

export function createViewportState(anchorKey = 'endpoint', now = performance.now()) {
  return {
    anchorKey,
    offsetX: 0,
    offsetY: 0,
    zoomStartMs: now,
    baseLog2Scale: 0
  };
}

export function resetViewport(viewport, now = performance.now()) {
  viewport.offsetX = 0;
  viewport.offsetY = 0;
  viewport.zoomStartMs = now;
  viewport.baseLog2Scale = 0;
}

export function setViewportAnchor(viewport, anchorKey, now = performance.now()) {
  if (!ANCHORS[anchorKey]) throw new Error(`Unknown anchor: ${anchorKey}`);
  viewport.anchorKey = anchorKey;
  resetViewport(viewport, now);
}

export function viewportAt(viewport, now, zoomOctavesPerSecond) {
  const anchor = ANCHORS[viewport.anchorKey];
  const elapsedSeconds = Math.max(0, now - viewport.zoomStartMs) / 1000;
  const log2Scale = viewport.baseLog2Scale - elapsedSeconds * zoomOctavesPerSecond;
  const scaleExponent = Math.floor(log2Scale);
  return {
    anchorKey: viewport.anchorKey,
    centerX: anchor.x,
    centerY: anchor.y,
    offsetX: viewport.offsetX,
    offsetY: viewport.offsetY,
    decimalCenterX: anchor.decimalX,
    decimalCenterY: anchor.decimalY,
    log2Scale,
    scale: Math.pow(2, log2Scale),
    scaleMantissa: Math.pow(2, log2Scale - scaleExponent),
    scaleExponent
  };
}

export function freezeViewport(viewport, now, zoomOctavesPerSecond) {
  const frozen = viewportAt(viewport, now, zoomOctavesPerSecond);
  viewport.baseLog2Scale = frozen.log2Scale;
  viewport.zoomStartMs = now;
  return frozen;
}

export function resumeViewport(viewport, now = performance.now()) {
  viewport.zoomStartMs = now;
}

// WebGPU fragment coordinates use a top-left framebuffer origin. We map
// positive imaginary values upward, so both CPU and GPU invert screen Y.
export function pixelToComplex(x, y, width, height, view) {
  const aspect = width / height;
  const nx = (x + 0.5) / width - 0.5;
  const ny = 0.5 - (y + 0.5) / height;
  return {
    real: view.centerX + (nx * 4 * aspect + (view.offsetX || 0)) * view.scale,
    imag: view.centerY + (ny * 4 + (view.offsetY || 0)) * view.scale
  };
}

export function pixelToComplexF32(x, y, width, height, view) {
  const f = Math.fround;
  const aspect = f(width / height);
  const normalizedX = f(f((x + 0.5) / width) - f(0.5));
  const normalizedY = f(f(0.5) - f((y + 0.5) / height));
  const scale = f(view.scale);
  const normalizedOffsetX = f(f(f(normalizedX * f(4)) * aspect) + f(view.offsetX || 0));
  const normalizedOffsetY = f(f(normalizedY * f(4)) + f(view.offsetY || 0));
  const xOffset = f(normalizedOffsetX * scale);
  const yOffset = f(normalizedOffsetY * scale);
  return {
    real: f(f(view.centerX) + xOffset),
    imag: f(f(view.centerY) + yOffset)
  };
}

export function float32Ulp(value) {
  const magnitude = Math.abs(value);
  if (magnitude === 0) return 2 ** -149;
  return 2 ** (Math.floor(Math.log2(magnitude)) - 23);
}

export function precisionForView(requested, view, width, height) {
  if (requested !== 'auto') return requested;
  const pixelStep = 4 * Math.pow(2, view.log2Scale) / height;
  const centerUlp = Math.max(float32Ulp(view.centerX), float32Ulp(view.centerY));
  return pixelStep <= centerUlp * 4 ? 'deep' : 'fp32';
}
