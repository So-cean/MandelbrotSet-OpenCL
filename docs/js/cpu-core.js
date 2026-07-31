import { colorForEscape } from './color.js?v=palette-lut-1';
import { pixelToComplexF32 } from './viewport.js';

function escapeValueF32(crValue, ciValue, maxIter, smooth) {
  const cr = Math.fround(crValue);
  const ci = Math.fround(ciValue);
  const xMinusQuarter = Math.fround(cr - Math.fround(0.25));
  const ciSquared = Math.fround(ci * ci);
  const q = Math.fround(Math.fround(xMinusQuarter * xMinusQuarter) + ciSquared);
  const cardioidLeft = Math.fround(q * Math.fround(q + xMinusQuarter));
  const cardioidRight = Math.fround(Math.fround(0.25) * ciSquared);
  if (cardioidLeft <= cardioidRight) return maxIter;
  const xPlusOne = Math.fround(cr + 1);
  const bulbDistance = Math.fround(Math.fround(xPlusOne * xPlusOne) + ciSquared);
  if (bulbDistance <= Math.fround(0.0625)) return maxIter;
  let zr = Math.fround(0);
  let zi = Math.fround(0);
  let iteration = 0;
  while (iteration < maxIter) {
    const zrSquared = Math.fround(zr * zr);
    const ziSquared = Math.fround(zi * zi);
    const magnitudeSquared = Math.fround(zrSquared + ziSquared);
    if (magnitudeSquared > 4) {
      return smooth
        ? iteration + 1 - Math.log2(Math.log2(Math.sqrt(magnitudeSquared)))
        : iteration;
    }
    const nextReal = Math.fround(Math.fround(zrSquared - ziSquared) + cr);
    const nextImag = Math.fround(Math.fround(Math.fround(2 * zr) * zi) + ci);
    zr = nextReal;
    zi = nextImag;
    iteration++;
  }
  return iteration;
}

export function escapeIterationsF32(crValue, ciValue, maxIter) {
  return escapeValueF32(crValue, ciValue, maxIter, false);
}

export function smoothEscapeF32(crValue, ciValue, maxIter) {
  return escapeValueF32(crValue, ciValue, maxIter, true);
}

export function renderRowsF32({ width, height, startY = 0, endY = height, maxIter, view, palette = 'classic' }) {
  const pixels = new Uint8ClampedArray(width * (endY - startY) * 4);
  for (let y = startY; y < endY; y++) {
    for (let x = 0; x < width; x++) {
      const point = pixelToComplexF32(x, y, width, height, view);
      const escapeValue = smoothEscapeF32(point.real, point.imag, maxIter);
      colorForEscape(escapeValue, maxIter, palette, pixels, ((y - startY) * width + x) * 4);
    }
  }
  return pixels;
}

export function renderFrameF32(options) {
  return renderRowsF32(options);
}

export function compareRgba(actual, expected, channelTolerance = 2) {
  if (actual.length !== expected.length) throw new Error('RGBA buffers have different lengths');
  let mismatchedPixels = 0;
  let maxChannelError = 0;
  for (let i = 0; i < actual.length; i += 4) {
    let mismatch = false;
    for (let channel = 0; channel < 4; channel++) {
      const error = Math.abs(actual[i + channel] - expected[i + channel]);
      maxChannelError = Math.max(maxChannelError, error);
      if (error > channelTolerance) mismatch = true;
    }
    if (mismatch) mismatchedPixels++;
  }
  const pixelCount = actual.length / 4;
  return { mismatchedPixels, pixelCount, mismatchRatio: mismatchedPixels / pixelCount, maxChannelError };
}
