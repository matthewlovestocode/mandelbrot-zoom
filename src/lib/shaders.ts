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
        let smooth_ = max(0.0, f32(iter) + 1.0 - log2(0.5 * log2(m))); // negative means inside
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

const PAINT = /* wgsl */ `
struct Palette { stops: array<vec4f, 6> }
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<uniform> palette: Palette;

fn paint(v: vec2f) -> vec3f {
  if (v.x < 0.0) { return vec3f(0.0); }
  // Square root keeps bands visible at depth, where counts are large but vary little.
  let t = fract(0.22 * sqrt(v.x) + 0.1) * 6.0;
  let i = u32(t);
  let c = mix(palette.stops[i % 6u], palette.stops[(i + 1u) % 6u], smoothstep(0.0, 1.0, fract(t)));
  // Darken right next to the set so thin filaments stay crisp instead of noisy.
  let edge = smoothstep(0.0, 1.0, sqrt(clamp(v.y * 0.35, 0.0, 1.0)));
  return c.rgb * mix(0.12, 1.0, edge);
}`;

export const COLOR = /* wgsl */ `
${FULLSCREEN}
${PAINT}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return vec4f(paint(textureLoad(image, vec2i(pos.xy), 0).xy), 1.0);
}`;

// The 3D version of COLOR: sunlit color, with the height of the terrain in alpha.
// The set is the high ground, at height 0, and everything else falls away in proportion to its
// distance from the set. A distance scales with the zoom, so the slopes look alike at any depth.
export const TERRAIN_COLOR = /* wgsl */ `
${FULLSCREEN}
${PAINT}
struct Relief { floor_: f32 } // depth, in half view heights, that the far plain levels out at
@group(0) @binding(2) var<uniform> relief: Relief;
const STEEPNESS = 0.4;
const SUN = vec3f(-0.62, -0.42, 0.66);

fn height(at: vec2i, size: vec2i) -> f32 {
  let v = textureLoad(image, clamp(at, vec2i(0), size - 1), 0).xy;
  let d = min(v.y * 2.0 / f32(min(size.x, size.y)), 100.0);
  return -STEEPNESS * d * relief.floor_ / (d + relief.floor_);
}
// Interpolated by hand, since this texture format cannot be filtered.
fn smoothHeight(at: vec2f, size: vec2i) -> f32 {
  let p = at - 0.5;
  let i = vec2i(floor(p));
  let f = fract(p);
  return mix(
    mix(height(i, size), height(i + vec2i(1, 0), size), f.x),
    mix(height(i + vec2i(0, 1), size), height(i + 1, size), f.x),
    f.y,
  );
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let size = vec2i(textureDimensions(image));
  let at = vec2i(pos.xy);
  let texel = 2.0 / f32(min(size.x, size.y));
  let h = height(at, size);
  let slope = vec2f(
    height(at + vec2i(1, 0), size) - height(at - vec2i(1, 0), size),
    height(at + vec2i(0, 1), size) - height(at - vec2i(0, 1), size),
  ) / (2.0 * texel);
  let sun = normalize(SUN);
  let normal = normalize(vec3f(-slope, 1.0));

  // Look towards the sun for a ridge that blocks it, in growing steps.
  var lit = 1.0;
  var reach = 1.5 * texel;
  for (var i = 0; i < 12; i++) {
    let there = smoothHeight(pos.xy + sun.xy * reach / texel, size);
    lit = min(lit, 1.0 + 5.0 * (h + sun.z * reach - there) / reach);
    reach *= 1.6;
  }
  let direct = max(dot(normal, sun), 0.0) * clamp(lit, 0.0, 1.0);
  let light = vec3f(0.24, 0.28, 0.36) * (0.5 + 0.5 * normal.z) + vec3f(1.3, 1.2, 1.05) * direct;
  return vec4f(paint(textureLoad(image, at, 0).xy) * light, h);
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

// Flies a tilted camera over the keyframes, using their alpha as height. Lengths are in units of
// half the shorter side of the screen, and the zoom target is the origin.
export const TERRAIN = /* wgsl */ `
${FULLSCREEN}
struct Layer {
  rot: vec2f,
  scale: f32,
  texels: f32, // per unit of length
  @size(16) weight: f32,
}
struct View {
  canvas: vec2f,
  fade: f32,
  relief: f32, // 0 is flat, 1 is full height
  pitch: vec2f, // cosine and sine of the angle the camera looks down at
  lens: f32, // tangent of half the field of view across the shorter side
  layers: array<Layer, 10>, // two groups of five, widest first
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var t0: texture_2d<f32>;
@group(0) @binding(3) var t1: texture_2d<f32>;
@group(0) @binding(4) var t2: texture_2d<f32>;
@group(0) @binding(5) var t3: texture_2d<f32>;
@group(0) @binding(6) var t4: texture_2d<f32>;
@group(0) @binding(7) var t5: texture_2d<f32>;
@group(0) @binding(8) var t6: texture_2d<f32>;
@group(0) @binding(9) var t7: texture_2d<f32>;
@group(0) @binding(10) var t8: texture_2d<f32>;
@group(0) @binding(11) var t9: texture_2d<f32>;

const HAZE = vec3f(0.03, 0.04, 0.06);
// Steepest slope the ray marcher allows for.
const MAX_SLOPE = 1.3;

// Adds a keyframe below finer ones. Color and height are weighted by the coverage in w.
struct Ground {
  color: vec3f,
  height: f32,
  cover: f32,
}
fn under(s: Ground, tex: texture_2d<f32>, l: Layer, p: vec2f, footprint: f32) -> Ground {
  if (l.weight <= 0.0 || s.cover > 0.995) { return s; }
  let q = vec2f(p.x * l.rot.x - p.y * l.rot.y, p.x * l.rot.y + p.y * l.rot.x) * l.scale;
  let n = q * 0.5 * min(view.canvas.x, view.canvas.y) / view.canvas;
  let inside = 0.5 - max(abs(n.x), abs(n.y));
  if (inside <= 0.0) { return s; }
  let c = textureSampleLevel(tex, samp, n + 0.5, max(0.0, log2(footprint * l.texels)));
  let w = (1.0 - s.cover) * smoothstep(0.0, 0.1, inside);
  return Ground(s.color + w * c.rgb, s.height + w * c.a / l.scale, s.cover + w);
}
fn lap0(p: vec2f, footprint: f32) -> Ground {
  var s = Ground(vec3f(0.0), 0.0, 0.0);
  s = under(s, t4, view.layers[4], p, footprint);
  s = under(s, t3, view.layers[3], p, footprint);
  s = under(s, t2, view.layers[2], p, footprint);
  s = under(s, t1, view.layers[1], p, footprint);
  s = under(s, t0, view.layers[0], p, footprint);
  return s;
}
fn lap1(p: vec2f, footprint: f32) -> Ground {
  var s = Ground(vec3f(0.0), 0.0, 0.0);
  s = under(s, t9, view.layers[9], p, footprint);
  s = under(s, t8, view.layers[8], p, footprint);
  s = under(s, t7, view.layers[7], p, footprint);
  s = under(s, t6, view.layers[6], p, footprint);
  s = under(s, t5, view.layers[5], p, footprint);
  return s;
}
fn ground(p: vec2f, footprint: f32) -> Ground {
  var a = lap0(p, footprint);
  if (view.fade > 0.0) {
    let b = lap1(p, footprint);
    a = Ground(mix(a.color, b.color, view.fade), mix(a.height, b.height, view.fade), mix(a.cover, b.cover, view.fade));
  }
  // Only color fades out at the edge of the widest keyframe. Fading height would build a wall there.
  a.height *= view.relief / max(a.cover, 1e-4);
  return a;
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let half_ = 0.5 * min(view.canvas.x, view.canvas.y);
  let s = (pos.xy - 0.5 * view.canvas) / half_ * view.lens;
  let c = view.pitch.x;
  let d = view.pitch.y;
  let eye = vec3f(0.0, c, d) / view.lens;
  let ray = normalize(vec3f(s.x, -c + s.y * d, -d - s.y * c));
  let spread = view.lens / half_; // width of a pixel per unit of distance

  // Nothing rises above height 0, so start there.
  let start = eye.z / max(-ray.z, 0.02);
  var t = start;
  var lastT = t;
  var lastGap = 0.0;
  let approach = 1.0 / (max(-ray.z, 0.02) + MAX_SLOPE * view.relief * length(ray.xy));
  for (var i = 0; i < 56; i++) {
    let at = eye + ray * t;
    let g = ground(at.xy, t * spread);
    if (g.cover < 1e-3) { break; } // past the last keyframe
    let gap = at.z - g.height;
    if (gap < 0.4 * t * spread) {
      // Close the rest by extrapolating; stopping short here shows up as faint stripes.
      let closing = (lastGap - gap) / max(t - lastT, 1e-6);
      if (i > 0 && gap > 0.0) { t += min(gap / max(closing, 1e-3), 4.0 * t * spread); }
      break;
    }
    lastT = t;
    lastGap = gap;
    t += gap * approach;
  }
  let g = ground((eye + ray * t).xy, t * spread);
  let far = smoothstep(1.3, 3.6, t * view.lens) * view.relief;
  var color = mix(HAZE, g.color + HAZE * (1.0 - g.cover), 1.0 - 0.75 * far);
  color = min(color, vec3f(1.0));
  let srgb = select(1.055 * pow(color, vec3f(1.0 / 2.4)) - 0.055, color * 12.92, color <= vec3f(0.0031308));
  return vec4f(srgb, 1.0);
}`;
