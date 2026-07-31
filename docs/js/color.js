export const PALETTE_ORDER = Object.freeze([
  'classic',
  'aurora',
  'ocean',
  'sunset',
  'ember',
  'electric'
]);

export const PALETTES = Object.freeze(Object.fromEntries(
  PALETTE_ORDER.map((name, index) => [name, index])
));

export const PALETTE_TEXTURE_WIDTH = 1024;

const STOPS = Object.freeze({
  aurora: ['#070319', '#30105e', '#6f2dbd', '#00b4d8', '#72efdd', '#d8f3dc', '#ffb703', '#070319'],
  ocean: ['#020617', '#071b3f', '#0b4f6c', '#01baef', '#20e3b2', '#a7f3d0', '#f8f4e3', '#020617'],
  sunset: ['#10002b', '#3c096c', '#7b2cbf', '#c9184a', '#ff4d6d', '#ff9e00', '#ffe66d', '#10002b'],
  ember: ['#050505', '#250902', '#5a1807', '#a93210', '#e85d04', '#ffba08', '#fff3b0', '#050505'],
  electric: ['#090014', '#4a00e0', '#8e2de2', '#ff2e93', '#ffea00', '#00f5d4', '#00a8ff', '#090014']
});

function hexToRgb(hex) {
  return [1, 3, 5].map(index => Number.parseInt(hex.slice(index, index + 2), 16));
}

const RGB_STOPS = Object.freeze(Object.fromEntries(
  Object.entries(STOPS).map(([name, stops]) => [name, stops.map(hexToRgb)])
));

function fract(value) {
  return value - Math.floor(value);
}

function smoothstep(value) {
  return value * value * (3 - 2 * value);
}

function rawPaletteColor(palette, t) {
  if (palette === 'classic') {
    const t1 = 1 - t;
    return [
      9 * t1 * t * t * t * 255,
      15 * t1 * t1 * t * t * 255,
      8.5 * t1 * t1 * t1 * t * 255
    ];
  }
  const stops = RGB_STOPS[palette] || RGB_STOPS.aurora;
  const position = Math.min(0.999999, Math.max(0, t)) * (stops.length - 1);
  const index = Math.floor(position);
  const amount = smoothstep(position - index);
  const a = stops[index];
  const b = stops[Math.min(index + 1, stops.length - 1)];
  return [
    a[0] + (b[0] - a[0]) * amount,
    a[1] + (b[1] - a[1]) * amount,
    a[2] + (b[2] - a[2]) * amount
  ];
}

export function createPaletteTextureData(width = PALETTE_TEXTURE_WIDTH) {
  const data = new Uint8Array(width * PALETTE_ORDER.length * 4);
  for (let row = 0; row < PALETTE_ORDER.length; row++) {
    for (let x = 0; x < width; x++) {
      const color = rawPaletteColor(PALETTE_ORDER[row], (x + 0.5) / width);
      const offset = (row * width + x) * 4;
      data[offset] = color[0];
      data[offset + 1] = color[1];
      data[offset + 2] = color[2];
      data[offset + 3] = 255;
    }
  }
  return data;
}

const PALETTE_TEXTURE_DATA = createPaletteTextureData();

export function colorForEscape(escapeValue, maxIter, palette = 'classic', out, offset = 0) {
  if (escapeValue >= maxIter) {
    out[offset] = 0;
    out[offset + 1] = 0;
    out[offset + 2] = 0;
    out[offset + 3] = 255;
    return;
  }

  // Sample the same cyclic, linearly-filtered LUT used by the WebGPU shader.
  const t = fract(Math.max(0, escapeValue) * 0.025);
  const position = t * PALETTE_TEXTURE_WIDTH - 0.5;
  const leftUnwrapped = Math.floor(position);
  const amount = position - leftUnwrapped;
  const left = (leftUnwrapped + PALETTE_TEXTURE_WIDTH) % PALETTE_TEXTURE_WIDTH;
  const right = (left + 1) % PALETTE_TEXTURE_WIDTH;
  const row = PALETTES[palette] ?? PALETTES.classic;
  const rowOffset = row * PALETTE_TEXTURE_WIDTH * 4;
  const leftOffset = rowOffset + left * 4;
  const rightOffset = rowOffset + right * 4;
  out[offset] = PALETTE_TEXTURE_DATA[leftOffset] + (PALETTE_TEXTURE_DATA[rightOffset] - PALETTE_TEXTURE_DATA[leftOffset]) * amount;
  out[offset + 1] = PALETTE_TEXTURE_DATA[leftOffset + 1] + (PALETTE_TEXTURE_DATA[rightOffset + 1] - PALETTE_TEXTURE_DATA[leftOffset + 1]) * amount;
  out[offset + 2] = PALETTE_TEXTURE_DATA[leftOffset + 2] + (PALETTE_TEXTURE_DATA[rightOffset + 2] - PALETTE_TEXTURE_DATA[leftOffset + 2]) * amount;
  out[offset + 3] = 255;
}

export function colorForIteration(iteration, maxIter, out, offset = 0, palette = 'classic') {
  colorForEscape(iteration, maxIter, palette, out, offset);
}
