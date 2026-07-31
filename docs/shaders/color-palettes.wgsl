@group(1) @binding(0) var paletteTexture: texture_2d<f32>;
@group(1) @binding(1) var paletteSampler: sampler;

const PALETTE_COUNT: f32 = 6.0;

fn paletteColor(escapeValue: f32, maxIter: u32, palette: u32) -> vec3<f32> {
  if (escapeValue >= f32(maxIter)) { return vec3<f32>(0.0); }
  let t = fract(max(0.0, escapeValue) * 0.025);
  let row = (f32(min(palette, 5u)) + 0.5) / PALETTE_COUNT;
  return textureSampleLevel(paletteTexture, paletteSampler, vec2<f32>(t, row), 0.0).rgb;
}
