// Perturbation: each pixel tracks only its small offset dz from a high-precision reference
// orbit Z, which 32-bit floats can hold down to about 1e-30.
export const ITERATE = /* wgsl */ `
struct Params {
  size: vec2u,
  steps: u32,
  period: u32,
  offset: vec2f,
  rot: vec2f,
  pixel: f32,
  reset: u32,
  // Maps an offset to coordinates of the full set or its tiny copy; zero when neither is in view.
  origin: vec2f,
  toSet: vec2f,
}
struct Pixel {
  dz: vec2f,
  der: vec2f, // dz/dc, in units of one pixel
  ref_: u32,
  iter: u32,
}
const DONE = 0xffffffffu;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> orbit: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> pixels: array<Pixel>;
@group(0) @binding(3) var<storage, read_write> remaining: atomic<u32>;
@group(0) @binding(4) var image: texture_storage_2d<rg32float, write>;

fn mul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
fn big(a: vec2f) -> f32 { return max(abs(a.x), abs(a.y)); }

// The two largest solid regions, which would otherwise run to the iteration limit.
fn solid(c: vec2f) -> bool {
  let x = c.x - 0.25;
  let q = x * x + c.y * c.y;
  let d = c + vec2f(1.0, 0.0);
  return q * (q + x) < 0.25 * c.y * c.y || dot(d, d) < 0.0625;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= P.size)) { return; }
  let at = id.y * P.size.x + id.x;
  var s: Pixel;
  if (P.reset == 0u) { s = pixels[at]; }
  if (s.ref_ == DONE) { return; }

  let px = (vec2f(id.xy) + 0.5 - 0.5 * vec2f(P.size)) * vec2f(1.0, -1.0);
  let dc = P.offset + mul(px, P.rot) * P.pixel;
  if (P.reset == 1u && any(P.toSet != vec2f(0.0)) && solid(P.origin + mul(dc, P.toSet))) {
    textureStore(image, id.xy, vec4f(-1.0, 0.0, 0.0, 0.0));
    s.ref_ = DONE;
    pixels[at] = s;
    return;
  }
  var Z = orbit[s.ref_];
  for (var i = 0u; i < P.steps; i++) {
    let der = 2.0 * mul(Z + s.dz, s.der) + vec2f(P.pixel, 0.0);
    if (big(der) < 1e18) { s.der = der; }
    s.dz = mul(2.0 * Z + s.dz, s.dz) + dc;
    s.ref_ += 1u;
    if (s.ref_ == P.period) { s.ref_ = 0u; }
    s.iter += 1u;
    Z = orbit[s.ref_];
    let z = Z + s.dz;
    let m = dot(z, z);
    if (m > 1e4) {
      let smooth_ = f32(s.iter) + 1.0 - log2(0.5 * log2(m));
      // Estimated distance to the set, in pixels.
      let dist = sqrt(m) * log(m) / max(length(s.der), 1e-20);
      textureStore(image, id.xy, vec4f(smooth_, dist, 0.0, 0.0));
      pixels[at].ref_ = DONE;
      return;
    }
    // Rebase onto the start of the reference before precision is lost.
    if (big(z) < big(s.dz)) {
      s.dz = z;
      s.ref_ = 0u;
      Z = vec2f(0.0);
    }
  }
  pixels[at] = s;
  if (P.reset == 1u) { textureStore(image, id.xy, vec4f(-1.0, 0.0, 0.0, 0.0)); }
  atomicAdd(&remaining, 1u);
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
