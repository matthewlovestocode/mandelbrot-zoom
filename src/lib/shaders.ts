// Perturbation: each pixel tracks only its small offset from a high-precision reference orbit.
// Offsets go far below the smallest float, so they carry a separate exponent (Scaled).
export const ITERATE = /* wgsl */ `
struct Params {
  size: vec2u,
  steps: u32,
  period: u32,
  // Pixel offset from the reference: (offset + rotated pixel * pixel) * 2^exp.
  offset: vec2f,
  rot: vec2f,
  pixel: f32,
  exp: i32,
  reset: u32,
  levels: u32,
  // Maps an offset to coordinates of the full set or its tiny copy; zero when neither is in view.
  origin: vec2f,
  toSet: vec2f,
  levelStart: array<vec4u, 6>,
  count: u32, // pixels in the active list
}
struct Scaled {
  m: vec2f,
  e: i32,
}
struct Pixel {
  dz: vec2f,
  der: vec2f, // dz/dc, in units of one pixel
  dzExp: i32,
  derExp: i32,
  ref_: u32,
  iter: u32,
}
struct Skip {
  a: vec2f,
  b: vec2f,
  aExp: i32,
  bExp: i32,
  maxZ: i32, // log2 limits on the offsets this shortcut is valid for
  maxC: i32,
}
const MIN_LEVEL = 3u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> orbit: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> pixels: array<Pixel>;
@group(0) @binding(3) var<storage, read_write> remaining: atomic<u32>;
@group(0) @binding(4) var image: texture_storage_2d<rg32float, write>;
@group(0) @binding(5) var<storage, read> skips: array<Skip>;
// Pixels still iterating, packed together so that no GPU lanes idle on finished ones.
@group(0) @binding(6) var<storage, read> active_: array<u32>;
@group(0) @binding(7) var<storage, read_write> survivors: array<u32>;

fn mul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
fn big(a: vec2f) -> f32 { return max(abs(a.x), abs(a.y)); }

// 2^e, flushing to zero below the float range.
fn pow2(e: i32) -> f32 {
  return bitcast<f32>(u32(clamp(e, -127, 127) + 127) << 23u);
}
fn exponent(v: f32) -> i32 {
  return i32((bitcast<u32>(v) >> 23u) & 255u) - 127;
}
// Brings the mantissa near 1. The exponent stops at that of the pixel offset, which is about to
// be added anyway, so that adding it never overflows.
fn normalize_(a: Scaled) -> Scaled {
  let e = max(a.e + exponent(big(a.m)), P.exp - 16);
  return Scaled(a.m * pow2(a.e - e), e);
}
fn add(a: Scaled, b: Scaled) -> Scaled {
  let e = max(a.e, b.e);
  return Scaled(a.m * pow2(a.e - e) + b.m * pow2(b.e - e), e);
}

// The two largest solid regions, which would otherwise run to the iteration limit.
fn solid(c: vec2f) -> bool {
  let x = c.x - 0.25;
  let q = x * x + c.y * c.y;
  let d = c + vec2f(1.0, 0.0);
  return q * (q + x) < 0.25 * c.y * c.y || dot(d, d) < 0.0625;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  var s: Pixel;
  var at: u32;
  var xy: vec2u;
  if (P.reset == 1u) {
    // First slice: walk the image in 8x8 tiles.
    let tile = id.x / 64u;
    let across = (P.size.x + 7u) / 8u;
    xy = vec2u(tile % across, tile / across) * 8u + vec2u(id.x % 8u, (id.x / 8u) % 8u);
    if (any(xy >= P.size)) { return; }
    at = xy.y * P.size.x + xy.x;
    s.dzExp = P.exp;
    s.derExp = P.exp;
  } else {
    if (id.x >= P.count) { return; }
    at = active_[id.x];
    xy = vec2u(at % P.size.x, at / P.size.x);
    s = pixels[at];
  }

  let px = (vec2f(xy) + 0.5 - 0.5 * vec2f(P.size)) * vec2f(1.0, -1.0);
  let dc = Scaled(P.offset + mul(px, P.rot) * P.pixel, P.exp);
  let pixel = Scaled(vec2f(P.pixel, 0.0), P.exp);
  if (P.reset == 1u && any(P.toSet != vec2f(0.0)) && solid(P.origin + mul(dc.m, P.toSet))) {
    textureStore(image, xy, vec4f(-1.0, 0.0, 0.0, 0.0));
    return;
  }

  let dcLog = P.exp + exponent(big(dc.m)) + 2;
  var dz = Scaled(s.dz, s.dzExp);
  var der = Scaled(s.der, s.derExp);
  var n = s.ref_;
  var iter = s.iter;
  var Z = orbit[n];
  // Factors that only change when an exponent does.
  var dzScale = pow2(dz.e);
  var dcIn = dc.m * pow2(dc.e - dz.e);
  var pixelIn = pixel.m * pow2(pixel.e - der.e);

  for (var i = 0u; i < P.steps; i++) {
    var rescaled = false;
    // Take the longest shortcut that starts here and is valid for this offset.
    var level = 0u;
    if (n > 0u && P.levels > 0u && ((n - 1u) & 7u) == 0u) {
      let dzLog = dz.e + exponent(big(dz.m)) + 2;
      var best: u32;
      for (var l = 0u; l < P.levels; l++) {
        let shift = l + MIN_LEVEL;
        let k = (n - 1u) >> shift;
        if ((k << shift) != n - 1u || 1u + ((k + 1u) << shift) > P.period) { break; }
        let j = P.levelStart[l / 4u][l % 4u] + k;
        if (dzLog > skips[j].maxZ || dcLog > skips[j].maxC) { break; }
        best = j;
        level = shift;
      }
      if (level > 0u) {
        let k = skips[best];
        dz = normalize_(add(Scaled(mul(k.a, dz.m), k.aExp + dz.e), Scaled(mul(k.b, dc.m), k.bExp + dc.e)));
        der = normalize_(add(Scaled(mul(k.a, der.m), k.aExp + der.e), Scaled(k.b * P.pixel, k.bExp + P.exp)));
        rescaled = true;
      }
    }
    if (level == 0u) {
      if (Z.z == 0.0) {
        let d = dz.m * dzScale;
        der.m = 2.0 * mul(Z.xy + d, der.m) + pixelIn;
        dz.m = mul(2.0 * Z.xy + d, dz.m) + dcIn;
        if (max(big(dz.m), big(der.m)) > 1e9) {
          dz = normalize_(dz);
          der = normalize_(der);
          rescaled = true;
        }
      } else {
        // The reference is passing very close to zero, so everything needs an exponent.
        let ref_ = Scaled(Z.xy, i32(Z.z));
        let z = add(ref_, dz);
        let t = add(Scaled(2.0 * ref_.m, ref_.e), dz);
        der = normalize_(add(Scaled(2.0 * mul(z.m, der.m), z.e + der.e), pixel));
        dz = normalize_(add(Scaled(mul(t.m, dz.m), t.e + dz.e), dc));
        rescaled = true;
      }
    }
    n += 1u << level;
    iter += 1u << level;
    if (n == P.period) { n = 0u; }
    Z = orbit[n];

    if (rescaled) {
      dzScale = pow2(dz.e);
      dcIn = dc.m * pow2(dc.e - dz.e);
      pixelIn = pixel.m * pow2(pixel.e - der.e);
    }

    // Rebase onto the start of the reference before precision is lost.
    var rebase = false;
    if (Z.z == 0.0) {
      let d = dz.m * dzScale;
      let z = Z.xy + d;
      let m = dot(z, z);
      if (m > 1e4) {
        let smooth_ = f32(iter) + 1.0 - log2(0.5 * log2(m));
        // Estimated distance to the set, in pixels.
        let slope = max(length(der.m), 1e-20) * pow2(clamp(der.e, -60, 60));
        textureStore(image, xy, vec4f(smooth_, sqrt(m) * log(m) / slope, 0.0, 0.0));
        return;
      }
      if (big(z) < big(d)) {
        dz = Scaled(z, 0);
        rebase = true;
      }
    } else if (n > 0u) {
      let e = max(i32(Z.z), dz.e);
      let d = dz.m * pow2(dz.e - e);
      let z = Z.xy * pow2(i32(Z.z) - e) + d;
      if (big(z) < big(d)) {
        dz = Scaled(z, e);
        rebase = true;
      }
    }
    if (rebase) {
      dz = normalize_(dz);
      n = 0u;
      Z = orbit[0];
      dzScale = pow2(dz.e);
      dcIn = dc.m * pow2(dc.e - dz.e);
    }
  }
  pixels[at] = Pixel(dz.m, der.m, dz.e, der.e, n, iter);
  if (P.reset == 1u) { textureStore(image, xy, vec4f(-1.0, 0.0, 0.0, 0.0)); }
  survivors[atomicAdd(&remaining, 1u)] = at;
}`;

const FULLSCREEN = /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}`;

export const COLOR = /* wgsl */ `
${FULLSCREEN}
struct Palette { stops: array<vec4f, 6> }
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<uniform> palette: Palette;

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let v = textureLoad(image, vec2i(pos.xy), 0).xy;
  if (v.x < 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  // Square root keeps bands visible at depth, where counts are large but vary little.
  let t = fract(0.22 * sqrt(max(v.x, 0.0)) + 0.1) * 6.0;
  let i = u32(t);
  let c = mix(palette.stops[i % 6u], palette.stops[(i + 1u) % 6u], smoothstep(0.0, 1.0, fract(t)));
  // Darken right next to the set so thin filaments stay crisp instead of noisy.
  let edge = smoothstep(0.0, 1.0, sqrt(clamp(v.y * 0.35, 0.0, 1.0)));
  return vec4f(c.rgb * mix(0.12, 1.0, edge), 1.0);
}`;

export const DOWNSAMPLE = /* wgsl */ `
${FULLSCREEN}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return textureSampleLevel(src, samp, pos.xy * 2.0 / vec2f(textureDimensions(src)), 0.0);
}`;

// Two groups of three nested keyframes: the current zoom, and the start of the next lap.
export const DISPLAY = /* wgsl */ `
${FULLSCREEN}
// Padded to 32 bytes: uniform array elements must be a multiple of 16. Recent Chrome accepts
// other sizes, but Safari rejects the whole shader.
struct Layer {
  rot: vec2f,
  scale: f32,
  lod: f32,
  @size(16) weight: f32,
}
struct View {
  canvas: vec2f,
  fade: f32,
  layers: array<Layer, 6>,
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var t0: texture_2d<f32>;
@group(0) @binding(3) var t1: texture_2d<f32>;
@group(0) @binding(4) var t2: texture_2d<f32>;
@group(0) @binding(5) var t3: texture_2d<f32>;
@group(0) @binding(6) var t4: texture_2d<f32>;
@group(0) @binding(7) var t5: texture_2d<f32>;

fn over(base: vec3f, tex: texture_2d<f32>, l: Layer, p: vec2f, feather: f32) -> vec3f {
  if (l.weight <= 0.0) { return base; }
  let q = vec2f(p.x * l.rot.x - p.y * l.rot.y, p.x * l.rot.y + p.y * l.rot.x) * l.scale;
  let n = q / view.canvas; // -0.5..0.5 across the keyframe
  let c = textureSampleLevel(tex, samp, n + 0.5, l.lod).rgb;
  let inside = 0.5 - max(abs(n.x), abs(n.y));
  return mix(base, c, l.weight * smoothstep(0.0, feather, inside));
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let p = pos.xy - 0.5 * view.canvas;
  var a = over(vec3f(0.0), t0, view.layers[0], p, 1e-6);
  a = over(a, t1, view.layers[1], p, 0.1);
  a = over(a, t2, view.layers[2], p, 0.1);
  if (view.fade > 0.0) {
    var b = over(vec3f(0.0), t3, view.layers[3], p, 1e-6);
    b = over(b, t4, view.layers[4], p, 0.1);
    b = over(b, t5, view.layers[5], p, 0.1);
    a = mix(a, b, view.fade);
  }
  let srgb = select(1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055, a * 12.92, a <= vec3f(0.0031308));
  return vec4f(srgb, 1.0);
}`;
