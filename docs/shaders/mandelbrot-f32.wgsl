struct Params {
  center: vec2<f32>,
  scale: f32,
  aspect: f32,
  resolution: vec2<f32>,
  offset: vec2<f32>,
  maxIter: u32,
  palette: u32,
  _padding1: u32,
  _padding2: u32,
};

// __COLOR_FUNCTIONS__

@group(0) @binding(0) var<uniform> params: Params;

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  return vec4<f32>(positions[index], 0.0, 1.0);
}

@fragment
fn fragmentMain(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let normalizedX = position.x / params.resolution.x - 0.5;
  let normalizedY = 0.5 - position.y / params.resolution.y;
  let real = params.center.x + (normalizedX * 4.0 * params.aspect + params.offset.x) * params.scale;
  let imag = params.center.y + (normalizedY * 4.0 + params.offset.y) * params.scale;

  let xMinusQuarter = real - 0.25;
  let imagSquared = imag * imag;
  let q = xMinusQuarter * xMinusQuarter + imagSquared;
  if (q * (q + xMinusQuarter) <= 0.25 * imagSquared) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  let xPlusOne = real + 1.0;
  if (xPlusOne * xPlusOne + imagSquared <= 0.0625) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  var zr = 0.0;
  var zi = 0.0;
  var iteration = 0u;
  var escapeValue = f32(params.maxIter);
  loop {
    if (iteration >= params.maxIter) { break; }
    let zrSquared = zr * zr;
    let ziSquared = zi * zi;
    let magnitudeSquared = zrSquared + ziSquared;
    if (magnitudeSquared > 4.0) {
      escapeValue = f32(iteration) + 1.0 - log2(log2(sqrt(magnitudeSquared)));
      break;
    }
    let nextReal = zrSquared - ziSquared + real;
    let nextImag = 2.0 * zr * zi + imag;
    zr = nextReal;
    zi = nextImag;
    iteration++;
  }
  return vec4<f32>(paletteColor(escapeValue, params.maxIter, params.palette), 1.0);
}
