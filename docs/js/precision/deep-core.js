import { colorForEscape } from '../color.js?v=palette-lut-1';

const f = Math.fround;

function normalize(value) {
  let { x, y, exponent } = value;
  const magnitude = Math.max(Math.abs(x), Math.abs(y));
  if (magnitude === 0) return { x: 0, y: 0, exponent: 0 };
  const shift = Math.floor(Math.log2(magnitude));
  const factor = Math.pow(2, -shift);
  return { x: f(x * factor), y: f(y * factor), exponent: exponent + shift };
}

function add(a, b) {
  if (a.x === 0 && a.y === 0) return b;
  if (b.x === 0 && b.y === 0) return a;
  if (a.exponent >= b.exponent) {
    const factor = Math.pow(2, b.exponent - a.exponent);
    return normalize({ x: f(a.x + f(b.x * factor)), y: f(a.y + f(b.y * factor)), exponent: a.exponent });
  }
  const factor = Math.pow(2, a.exponent - b.exponent);
  return normalize({ x: f(f(a.x * factor) + b.x), y: f(f(a.y * factor) + b.y), exponent: b.exponent });
}

function multiply(a, b) {
  return normalize({
    x: f(f(a.x * b.x) - f(a.y * b.y)),
    y: f(f(a.x * b.y) + f(a.y * b.x)),
    exponent: a.exponent + b.exponent
  });
}

function multiplyByReference(a, zr, zi) {
  return normalize({
    x: f(f(a.x * zr) - f(a.y * zi)),
    y: f(f(a.x * zi) + f(a.y * zr)),
    exponent: a.exponent
  });
}

function doubleValue(a) {
  return normalize({ x: f(a.x * 2), y: f(a.y * 2), exponent: a.exponent });
}

function escapeValueDeep(dcX, dcY, scaleMantissa, scaleExponent, referenceOrbit, maxIter, referenceIntegers, smooth) {
  referenceIntegers ||= new Int32Array(referenceOrbit.buffer, referenceOrbit.byteOffset, referenceOrbit.length);
  const deltaC = normalize({ x: f(dcX * scaleMantissa), y: f(dcY * scaleMantissa), exponent: scaleExponent });
  let delta = { x: 0, y: 0, exponent: 0 };
  for (let iteration = 0; iteration < maxIter; iteration++) {
    const base = iteration * 8;
    const zr = f(referenceOrbit[base] + referenceOrbit[base + 1]);
    const zi = f(referenceOrbit[base + 2] + referenceOrbit[base + 3]);
    const referenceDifference = { x: referenceOrbit[base + 4], y: 0, exponent: referenceIntegers[base + 5] };
    const cross = normalize({
      x: f(2 * f(f(zr * delta.x) + f(zi * delta.y))),
      y: 0,
      exponent: delta.exponent
    });
    const deltaNorm = normalize({
      x: f(f(delta.x * delta.x) + f(delta.y * delta.y)),
      y: 0,
      exponent: delta.exponent * 2
    });
    const escapeDifference = add(add(referenceDifference, cross), deltaNorm);
    if (escapeDifference.x > 0) {
      if (!smooth) return iteration;
      const deltaScale = Math.pow(2, delta.exponent);
      const fullReal = f(zr + f(delta.x * deltaScale));
      const fullImag = f(zi + f(delta.y * deltaScale));
      const magnitudeSquared = Math.max(4.000001, f(f(fullReal * fullReal) + f(fullImag * fullImag)));
      return iteration + 1 - Math.log2(Math.log2(Math.sqrt(magnitudeSquared)));
    }
    const linear = doubleValue(multiplyByReference(delta, zr, zi));
    const quadratic = multiply(delta, delta);
    delta = add(add(linear, quadratic), deltaC);
  }
  return maxIter;
}

export function escapeIterationsDeep(dcX, dcY, scaleMantissa, scaleExponent, referenceOrbit, maxIter, referenceIntegers = null) {
  referenceIntegers ||= new Int32Array(referenceOrbit.buffer, referenceOrbit.byteOffset, referenceOrbit.length);
  return escapeValueDeep(dcX, dcY, scaleMantissa, scaleExponent, referenceOrbit, maxIter, referenceIntegers, false);
}

export function smoothEscapeDeep(dcX, dcY, scaleMantissa, scaleExponent, referenceOrbit, maxIter, referenceIntegers = null) {
  referenceIntegers ||= new Int32Array(referenceOrbit.buffer, referenceOrbit.byteOffset, referenceOrbit.length);
  return escapeValueDeep(dcX, dcY, scaleMantissa, scaleExponent, referenceOrbit, maxIter, referenceIntegers, true);
}

export function renderRowsDeep({ width, height, startY = 0, endY = height, maxIter, view, referenceOrbit, palette = 'classic' }) {
  const pixels = new Uint8ClampedArray(width * (endY - startY) * 4);
  const referenceIntegers = new Int32Array(referenceOrbit.buffer, referenceOrbit.byteOffset, referenceOrbit.length);
  const aspect = f(width / height);
  for (let y = startY; y < endY; y++) {
    for (let x = 0; x < width; x++) {
      const normalizedX = f(f((x + 0.5) / width) - 0.5);
      const normalizedY = f(0.5 - f((y + 0.5) / height));
      const dcX = f(f(f(normalizedX * 4) * aspect) + f(view.offsetX || 0));
      const dcY = f(f(normalizedY * 4) + f(view.offsetY || 0));
      const escapeValue = smoothEscapeDeep(dcX, dcY, view.scaleMantissa, view.scaleExponent, referenceOrbit, maxIter, referenceIntegers);
      colorForEscape(escapeValue, maxIter, palette, pixels, ((y - startY) * width + x) * 4);
    }
  }
  return pixels;
}

export function renderFrameDeep(options) {
  return renderRowsDeep(options);
}
