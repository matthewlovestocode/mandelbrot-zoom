import data from "./targets.json";

export type Target = {
  name: string;
  re: string;
  im: string;
  period: number;
  sizeLog2: number;
  sizeAngle: number;
};

export const TARGETS: Target[] = data;

/** Offsets from the reference are stored as mantissa * 2^exponent, since 1e-100 underflows a float. */
export type Scaled = { x: number; y: number; exp: number };

function parseFixed(s: string, bits: bigint): bigint {
  const neg = s.startsWith("-");
  const [int, frac = ""] = s.replace("-", "").split(".");
  const v = (BigInt(int + frac) << bits) / 10n ** BigInt(frac.length);
  return neg ? -v : v;
}

const exponentOf = (x: number, y: number) => {
  const m = Math.max(Math.abs(x), Math.abs(y));
  return m === 0 ? -1e6 : Math.floor(Math.log2(m));
};

/** Reference values smaller than this are stored scaled, and take the shader's slow path. */
const SMALL = -20;
/** Smallest skip stored, as a power of two; shorter ones save too little to be worth a lookup. */
export const MIN_SKIP_LEVEL = 3;
const SKIP_BYTES = 32;
/** A skip is allowed while dropping the squared term costs less than this relative error. */
const TOLERANCE = 2 ** -21;

export type Reference = {
  /** Per iteration: re, im, exponent (0 when stored unscaled), unused. */
  orbit: Float32Array<ArrayBuffer>;
  /** Skip entries for every level, one level after another. */
  skips: ArrayBuffer;
  /** Where each level starts in `skips`. */
  levelStart: number[];
};

/**
 * One period of the high-precision orbit at the minibrot's nucleus, plus a table of shortcuts.
 * The orbit returns to 0 after `period` steps, so the shader can loop over it forever.
 *
 * While a pixel's offset z is tiny, z -> 2Zz + z^2 + c is effectively linear, so a run of 2^k
 * steps collapses into z -> Az + Bc ("bilinear approximation"). Each entry holds A, B and how
 * small z and c must be for it to hold.
 */
export function buildReference(t: Target): Reference {
  const bits = BigInt(Math.ceil(-2.1 * t.sizeLog2) + 80);
  const unit = 2 ** -Number(bits);
  const cx = parseFixed(t.re, bits);
  const cy = parseFixed(t.im, bits);
  const n = t.period;
  const orbit = new Float32Array(n * 4);
  // Level 0: entry i covers the single step out of orbit position i + 1.
  let count = n - 1;
  let A = new Float64Array(count * 2);
  let B = new Float64Array(count * 2);
  let rz = new Float64Array(count); // log2 of the largest allowed |z|
  let rc = new Float64Array(count); // log2 of the largest allowed |c|
  let x = 0n;
  let y = 0n;
  for (let i = 0; i < n; i++) {
    const a = Number(x) * unit;
    const b = Number(y) * unit;
    const e = exponentOf(a, b);
    const scale = e < SMALL ? e : 0;
    orbit.set([a * 2 ** -Math.max(scale, -1000), b * 2 ** -Math.max(scale, -1000), scale, 0], i * 4);
    if (i > 0) {
      const k = i - 1;
      A[2 * k] = 2 * a;
      A[2 * k + 1] = 2 * b;
      B[2 * k] = 1;
      rz[k] = Math.log2(TOLERANCE * Math.hypot(a, b));
      rc[k] = 1e6;
    }
    [x, y] = [((x * x - y * y) >> bits) + cx, ((x * y) >> (bits - 1n)) + cy];
  }

  const levels: ArrayBuffer[] = [];
  const levelStart: number[] = [];
  let total = 0;
  for (let level = 1; count >= 2; level++) {
    const half = count >> 1;
    const A2 = new Float64Array(half * 2);
    const B2 = new Float64Array(half * 2);
    const rz2 = new Float64Array(half);
    const rc2 = new Float64Array(half);
    for (let k = 0; k < half; k++) {
      const p = 4 * k; // first of the pair
      const q = p + 2; // second
      const [ax, ay, bx, by] = [A[p], A[p + 1], B[p], B[p + 1]];
      const [cx2, cy2] = [A[q], A[q + 1]];
      A2[2 * k] = cx2 * ax - cy2 * ay;
      A2[2 * k + 1] = cx2 * ay + cy2 * ax;
      B2[2 * k] = cx2 * bx - cy2 * by + B[q];
      B2[2 * k + 1] = cx2 * by + cy2 * bx + B[q + 1];
      // The second half must stay valid for Az + Bc, so give each term half of its allowance.
      const room = rz[2 * k + 1] - 1;
      rz2[k] = Math.min(rz[2 * k], room - Math.log2(Math.hypot(ax, ay)));
      rc2[k] = Math.min(rc[2 * k], rc[2 * k + 1], room - Math.log2(Math.hypot(bx, by)));
    }
    [A, B, rz, rc, count] = [A2, B2, rz2, rc2, half];
    if (level < MIN_SKIP_LEVEL) continue;
    const buffer = new ArrayBuffer(count * SKIP_BYTES);
    const f = new Float32Array(buffer);
    const i32 = new Int32Array(buffer);
    for (let k = 0; k < count; k++) {
      const ea = exponentOf(A[2 * k], A[2 * k + 1]);
      const eb = exponentOf(B[2 * k], B[2 * k + 1]);
      f.set([A[2 * k] * 2 ** -ea, A[2 * k + 1] * 2 ** -ea, B[2 * k] * 2 ** -eb, B[2 * k + 1] * 2 ** -eb], k * 8);
      i32.set([ea, eb, Math.floor(rz[k]), Math.floor(rc[k])], k * 8 + 4);
    }
    levels.push(buffer);
    levelStart.push(total);
    total += count;
  }

  const skips = new Uint8Array(Math.max(1, total) * SKIP_BYTES);
  levels.forEach((l, i) => skips.set(new Uint8Array(l), levelStart[i] * SKIP_BYTES));
  return { orbit, skips: skips.buffer, levelStart };
}

/**
 * Offset from the nucleus to the point inside the minibrot that corresponds to the
 * target in the full set. Aiming there makes the last view match the first one.
 */
export function selfSimilarOffset(t: Target): Scaled {
  const exp = Math.ceil(t.sizeLog2);
  const s = 2 ** (t.sizeLog2 - exp);
  const a = s * Math.cos(t.sizeAngle);
  const b = s * Math.sin(t.sizeAngle);
  const x = Number(t.re);
  const y = Number(t.im);
  return { x: a * x - b * y, y: a * y + b * x, exp };
}
