struct Params {
  scaleMantissa: f32,
  scaleExponent: i32,
  aspect: f32,
  maxIter: u32,
  resolution: vec2<f32>,
  offset: vec2<f32>,
  palette: u32,
  _padding0: u32,
  _padding1: u32,
  _padding2: u32,
};

// __COLOR_FUNCTIONS__

struct ScaledComplex {
  mantissa: vec2<f32>,
  exponent: i32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> referenceOrbit: array<vec4<f32>>;

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  return vec4<f32>(positions[index], 0.0, 1.0);
}

fn normalize(value: ScaledComplex) -> ScaledComplex {
  let magnitude = max(abs(value.mantissa.x), abs(value.mantissa.y));
  if (magnitude == 0.0) { return ScaledComplex(vec2<f32>(0.0), 0); }
  let shift = i32(floor(log2(magnitude)));
  return ScaledComplex(value.mantissa * exp2(-f32(shift)), value.exponent + shift);
}

fn add(a: ScaledComplex, b: ScaledComplex) -> ScaledComplex {
  if (all(a.mantissa == vec2<f32>(0.0))) { return b; }
  if (all(b.mantissa == vec2<f32>(0.0))) { return a; }
  if (a.exponent >= b.exponent) {
    let factor = exp2(f32(b.exponent - a.exponent));
    return normalize(ScaledComplex(a.mantissa + b.mantissa * factor, a.exponent));
  }
  let factor = exp2(f32(a.exponent - b.exponent));
  return normalize(ScaledComplex(a.mantissa * factor + b.mantissa, b.exponent));
}

fn multiply(a: ScaledComplex, b: ScaledComplex) -> ScaledComplex {
  return normalize(ScaledComplex(vec2<f32>(
    a.mantissa.x * b.mantissa.x - a.mantissa.y * b.mantissa.y,
    a.mantissa.x * b.mantissa.y + a.mantissa.y * b.mantissa.x
  ), a.exponent + b.exponent));
}

fn multiplyByReference(a: ScaledComplex, z: vec2<f32>) -> ScaledComplex {
  return normalize(ScaledComplex(vec2<f32>(
    a.mantissa.x * z.x - a.mantissa.y * z.y,
    a.mantissa.x * z.y + a.mantissa.y * z.x
  ), a.exponent));
}

@fragment
fn fragmentMain(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let normalizedX = position.x / params.resolution.x - 0.5;
  let normalizedY = 0.5 - position.y / params.resolution.y;
  let dc = vec2<f32>(normalizedX * 4.0 * params.aspect, normalizedY * 4.0) + params.offset;
  let deltaC = normalize(ScaledComplex(dc * params.scaleMantissa, params.scaleExponent));
  var delta = ScaledComplex(vec2<f32>(0.0), 0);
  var iteration = 0u;
  var escapeValue = f32(params.maxIter);
  loop {
    if (iteration >= params.maxIter) { break; }
    let packedReference = referenceOrbit[iteration * 2u];
    let packedEscape = referenceOrbit[iteration * 2u + 1u];
    let z = vec2<f32>(
      packedReference.x + packedReference.y,
      packedReference.z + packedReference.w
    );
    let referenceDifference = ScaledComplex(vec2<f32>(packedEscape.x, 0.0), bitcast<i32>(packedEscape.y));
    let cross = normalize(ScaledComplex(vec2<f32>(
      2.0 * (z.x * delta.mantissa.x + z.y * delta.mantissa.y), 0.0
    ), delta.exponent));
    let deltaNorm = normalize(ScaledComplex(vec2<f32>(dot(delta.mantissa, delta.mantissa), 0.0), delta.exponent * 2));
    let escapeDifference = add(add(referenceDifference, cross), deltaNorm);
    if (escapeDifference.mantissa.x > 0.0) {
      let fullZ = z + delta.mantissa * exp2(f32(delta.exponent));
      let magnitudeSquared = max(4.000001, dot(fullZ, fullZ));
      escapeValue = f32(iteration) + 1.0 - log2(log2(sqrt(magnitudeSquared)));
      break;
    }
    let linearBase = multiplyByReference(delta, z);
    let linear = normalize(ScaledComplex(linearBase.mantissa * 2.0, linearBase.exponent));
    let quadratic = multiply(delta, delta);
    delta = add(add(linear, quadratic), deltaC);
    iteration++;
  }
  return vec4<f32>(paletteColor(escapeValue, params.maxIter, params.palette), 1.0);
}
