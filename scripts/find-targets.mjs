// Finds zoom targets: centres of tiny Mandelbrot copies ("minibrots") near 1e-DIGITS.
// From a seed, repeatedly step off-centre and solve for the simplest minibrot nearby,
// so the path passes through several different kinds of pattern on the way down.
// Prints candidates; the best-looking ones were copied by hand into src/lib/targets.json.
// Usage: node scripts/find-targets.mjs [digits=30] [candidates per seed=3] [seed name]
const DIGITS = Number(process.argv[2] ?? 30);
// Solving a nucleus of size s needs roughly s squared in absolute precision.
const BITS = BigInt(Math.ceil((2 * DIGITS + 25) * Math.log2(10)));
const MAX_PERIOD = 400 * DIGITS;
const ONE = 1n << BITS;

const fromNum = (x) => {
  if (x === 0) return 0n;
  const e = Math.floor(Math.log2(Math.abs(x)));
  const m = BigInt(Math.round((x / 2 ** e) * 2 ** 52));
  const shift = BITS - 52n + BigInt(e);
  return shift >= 0n ? m << shift : m >> -shift;
};
const toNum = (b) => {
  const neg = b < 0n;
  if (neg) b = -b;
  const v = Number(b) * 2 ** -Number(BITS); // fine while BITS < 1020
  return neg ? -v : v;
};
const step = (x, y, cx, cy) => [((x * x - y * y) >> BITS) + cx, ((x * y) >> (BITS - 1n)) + cy];

function period(cx, cy, r, max) {
  let x = 0n, y = 0n, dx = 0, dy = 0;
  for (let n = 1; n <= max; n++) {
    const a = toNum(x), b = toNum(y);
    [dx, dy] = [2 * (a * dx - b * dy) + 1, 2 * (a * dy + b * dx)];
    [x, y] = step(x, y, cx, cy);
    const m = Math.hypot(toNum(x), toNum(y));
    if (m < r * Math.hypot(dx, dy)) return n;
    if (m > 4) return 0;
  }
  return 0;
}

function newton(cx, cy, p) {
  for (let i = 0; i < 40; i++) {
    let x = 0n, y = 0n, dx = 0, dy = 0;
    for (let n = 0; n < p; n++) {
      const a = toNum(x), b = toNum(y);
      [dx, dy] = [2 * (a * dx - b * dy) + 1, 2 * (a * dy + b * dx)];
      [x, y] = step(x, y, cx, cy);
      if (x > 8n * ONE || x < -8n * ONE) return null;
    }
    const a = toNum(x), b = toNum(y), q = dx * dx + dy * dy;
    const ux = (a * dx + b * dy) / q, uy = (b * dx - a * dy) / q;
    cx -= fromNum(ux);
    cy -= fromNum(uy);
    if (Math.hypot(ux, uy) < 10 ** -(2 * DIGITS + 5)) return [cx, cy];
  }
  return null;
}

// The minibrot is approximately nucleus + size * (whole set), with size complex.
function size(cx, cy, p) {
  let x = cx, y = cy, lx = 1, ly = 0, bx = 1, by = 0;
  for (let i = 1; i < p; i++) {
    const a = 2 * toNum(x), b = 2 * toNum(y);
    [lx, ly] = [lx * a - ly * b, lx * b + ly * a];
    const q = lx * lx + ly * ly;
    bx += lx / q;
    by -= ly / q;
    [x, y] = step(x, y, cx, cy);
  }
  return {
    log2: -(Math.log2(Math.hypot(bx, by)) + 2 * Math.log2(Math.hypot(lx, ly))),
    angle: -(Math.atan2(by, bx) + 2 * Math.atan2(ly, lx)),
  };
}

const decimal = (b) => {
  const neg = b < 0n;
  if (neg) b = -b;
  const n = 2 * DIGITS + 10;
  const frac = (((b & (ONE - 1n)) * 10n ** BigInt(n)) >> BITS).toString().padStart(n, "0");
  return `${neg ? "-" : ""}${b >> BITS}.${frac}`;
};

let state = 12345;
const rand = () => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32);

const seeds = {
  "Seahorse Valley": [-0.7436438870, 0.1318259042],
  "Elephant Valley": [0.2925755, 0.0149977],
  "Triple Spiral": [-0.0880, 0.6540],
  "Lightning": [-0.1011, 0.9563],
  "Satellite Spiral": [-1.2559, 0.3815],
};
const want = Number(process.argv[3] ?? 3);
const out = [];
for (const [name, [sx, sy]] of Object.entries(seeds)) {
  if (process.argv[4] && process.argv[4] !== name) continue;
  let found = 0;
  for (let t = 0; t < 400 && found < want; t++) {
    let cx = fromNum(sx), cy = fromNum(sy), r = 10 ** (-2.5 - 2 * rand()), s, p;
    for (let stage = 0; stage < 20; stage++) {
      p = period(cx, cy, r, MAX_PERIOD);
      const c = p && newton(cx, cy, p);
      if (!c) { s = null; break; }
      [cx, cy] = c;
      s = size(cx, cy, p);
      const l10 = s.log2 * Math.LOG10E * Math.LN2;
      // Not finite or not tiny: Newton slid to a shorter-period nucleus elsewhere.
      if (!Number.isFinite(l10) || l10 > -2) break;
      if (l10 < 1.5 - DIGITS) {
        if (l10 > -1.04 * DIGITS && stage >= 2) {
          found++;
          const angle = Math.atan2(Math.sin(s.angle), Math.cos(s.angle));
          out.push({ name, re: decimal(cx), im: decimal(cy), period: p, sizeLog2: s.log2, sizeAngle: angle, stages: stage + 1 });
        }
        break;
      }
      const d = 10 ** (l10 * (0.55 + 0.35 * rand())), th = 2 * Math.PI * rand();
      cx += fromNum(d * Math.cos(th));
      cy += fromNum(d * Math.sin(th));
      r = 0.2 * d;
    }
  }
}
console.log(JSON.stringify(out, null, 2));
