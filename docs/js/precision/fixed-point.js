function roundedDivide(numerator, denominator) {
  const negative = numerator < 0n;
  const magnitude = negative ? -numerator : numerator;
  const quotient = (magnitude + denominator / 2n) / denominator;
  return negative ? -quotient : quotient;
}

export function decimalToFixed(text, fractionalBits) {
  const match = String(text).trim().match(/^([+-]?)(\d+)(?:\.(\d*))?$/);
  if (!match) throw new Error(`Invalid decimal value: ${text}`);
  const negative = match[1] === '-';
  const fraction = match[3] || '';
  const digits = BigInt(`${match[2]}${fraction}` || '0');
  const numerator = digits << BigInt(fractionalBits);
  const denominator = 10n ** BigInt(fraction.length);
  const fixed = roundedDivide(numerator, denominator);
  return negative ? -fixed : fixed;
}

export function multiplyFixed(a, b, fractionalBits) {
  const product = a * b;
  const half = 1n << BigInt(fractionalBits - 1);
  if (product >= 0n) return (product + half) >> BigInt(fractionalBits);
  return -(((-product) + half) >> BigInt(fractionalBits));
}

export function fixedToNumber(value, fractionalBits) {
  if (value === 0n) return 0;
  const negative = value < 0n;
  const magnitude = negative ? -value : value;
  const bitLength = magnitude.toString(2).length;
  const shift = Math.max(0, bitLength - 53);
  const leading = Number(magnitude >> BigInt(shift));
  const result = leading * Math.pow(2, shift - fractionalBits);
  return negative ? -result : result;
}

export function fixedToScaledFloat(value, fractionalBits) {
  if (value === 0n) return { mantissa: 0, exponent: 0 };
  const negative = value < 0n;
  const magnitude = negative ? -value : value;
  const bitLength = magnitude.toString(2).length;
  const shift = Math.max(0, bitLength - 24);
  const leading = Number(magnitude >> BigInt(shift));
  const leadingExponent = bitLength - 1 - shift;
  const mantissa = Math.fround(leading / Math.pow(2, leadingExponent));
  return {
    mantissa: negative ? -mantissa : mantissa,
    exponent: bitLength - 1 - fractionalBits
  };
}

export function buildReferenceOrbitFixed({ centerReal, centerImag, maxIter, fractionalBits }) {
  const cr = decimalToFixed(centerReal, fractionalBits);
  const ci = decimalToFixed(centerImag, fractionalBits);
  let zr = 0n;
  let zi = 0n;
  const orbitBuffer = new ArrayBuffer((maxIter + 1) * 8 * 4);
  const orbit = new Float32Array(orbitBuffer);
  const orbitIntegers = new Int32Array(orbitBuffer);
  for (let iteration = 0; iteration <= maxIter; iteration++) {
    const real = fixedToNumber(zr, fractionalBits);
    const imag = fixedToNumber(zi, fractionalBits);
    const realHigh = Math.fround(real);
    const imagHigh = Math.fround(imag);
    const base = iteration * 8;
    orbit[base] = realHigh;
    orbit[base + 1] = Math.fround(real - realHigh);
    orbit[base + 2] = imagHigh;
    orbit[base + 3] = Math.fround(imag - imagHigh);
    const zrSquared = multiplyFixed(zr, zr, fractionalBits);
    const ziSquared = multiplyFixed(zi, zi, fractionalBits);
    const escapeDifference = fixedToScaledFloat(zrSquared + ziSquared - (4n << BigInt(fractionalBits)), fractionalBits);
    orbit[base + 4] = escapeDifference.mantissa;
    orbitIntegers[base + 5] = escapeDifference.exponent;
    orbit[base + 6] = 0;
    orbit[base + 7] = 0;
    const nextReal = zrSquared - ziSquared + cr;
    const nextImag = 2n * multiplyFixed(zr, zi, fractionalBits) + ci;
    zr = nextReal;
    zi = nextImag;
  }
  return orbit;
}

export function recommendedReferenceBits(scaleExponent, maxIter) {
  return Math.min(16384, Math.max(256, -scaleExponent + maxIter + 64));
}

export function float32ScaledToFixed(value, binaryScaleExponent, fractionalBits) {
  const rounded = Math.fround(value);
  if (rounded === 0) return 0n;
  const view = new DataView(new ArrayBuffer(4));
  view.setFloat32(0, rounded, false);
  const bits = view.getUint32(0, false);
  const negative = (bits >>> 31) !== 0;
  const exponentBits = (bits >>> 23) & 0xff;
  const fractionBits = bits & 0x7fffff;
  const mantissa = BigInt(exponentBits === 0 ? fractionBits : fractionBits | 0x800000);
  const valueExponent = exponentBits === 0 ? -149 : exponentBits - 127 - 23;
  const shift = valueExponent + binaryScaleExponent + fractionalBits;
  let fixed;
  if (shift >= 0) fixed = mantissa << BigInt(shift);
  else fixed = roundedDivide(mantissa, 1n << BigInt(-shift));
  return negative ? -fixed : fixed;
}

export function escapeIterationsFixedPoint({
  centerReal,
  centerImag,
  deltaReal,
  deltaImag,
  scaleMantissa,
  scaleExponent,
  maxIter,
  fractionalBits
}) {
  const cr = decimalToFixed(centerReal, fractionalBits)
    + float32ScaledToFixed(Math.fround(deltaReal * scaleMantissa), scaleExponent, fractionalBits);
  const ci = decimalToFixed(centerImag, fractionalBits)
    + float32ScaledToFixed(Math.fround(deltaImag * scaleMantissa), scaleExponent, fractionalBits);
  let zr = 0n, zi = 0n;
  const escapeRadiusSquared = 4n << BigInt(fractionalBits);
  for (let iteration = 0; iteration < maxIter; iteration++) {
    const zrSquared = multiplyFixed(zr, zr, fractionalBits);
    const ziSquared = multiplyFixed(zi, zi, fractionalBits);
    if (zrSquared + ziSquared > escapeRadiusSquared) return iteration;
    const nextReal = zrSquared - ziSquared + cr;
    const nextImag = 2n * multiplyFixed(zr, zi, fractionalBits) + ci;
    zr = nextReal;
    zi = nextImag;
  }
  return maxIter;
}
