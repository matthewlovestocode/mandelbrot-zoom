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

// 1e-30 needs about 110 bits once pixel spacing is included; the rest is headroom.
const BITS = 192n;

function parseFixed(s: string): bigint {
  const neg = s.startsWith("-");
  const [int, frac = ""] = s.replace("-", "").split(".");
  const v = (BigInt(int + frac) << BITS) / 10n ** BigInt(frac.length);
  return neg ? -v : v;
}

function toNumber(b: bigint): number {
  const neg = b < 0n;
  if (neg) b = -b;
  const drop = Math.max(0, b.toString(2).length - 60);
  const v = Number(b >> BigInt(drop)) * 2 ** (drop - Number(BITS));
  return neg ? -v : v;
}

/**
 * One period of the orbit at the minibrot's nucleus, as interleaved re/im floats.
 * The orbit returns to 0 after `period` steps, so the shader can loop over it forever.
 */
export function referenceOrbit(t: Target): Float32Array<ArrayBuffer> {
  const cx = parseFixed(t.re);
  const cy = parseFixed(t.im);
  const out = new Float32Array(t.period * 2);
  let x = 0n;
  let y = 0n;
  for (let i = 0; i < t.period; i++) {
    out[2 * i] = toNumber(x);
    out[2 * i + 1] = toNumber(y);
    [x, y] = [((x * x - y * y) >> BITS) + cx, ((x * y) >> (BITS - 1n)) + cy];
  }
  return out;
}

/**
 * Offset from the nucleus to the point inside the minibrot that corresponds to the
 * target in the full set. Aiming there makes the last view match the first one.
 */
export function selfSimilarOffset(t: Target): [number, number] {
  const s = 2 ** t.sizeLog2;
  const a = s * Math.cos(t.sizeAngle);
  const b = s * Math.sin(t.sizeAngle);
  const x = Number(t.re);
  const y = Number(t.im);
  return [a * x - b * y, a * y + b * x];
}
